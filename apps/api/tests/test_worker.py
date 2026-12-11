"""Upload worker tests.

handle_message tests need only the database (photos go to a temp folder).
The Worker tests also need SQS (LocalStack) and use their own throwaway
queue, so the real photoblog-uploads queue is never touched:

    pytest tests/test_worker.py -v
"""

import json
import os
import uuid
from urllib.parse import quote_plus

import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import SQLAlchemyError

from app.db import SessionLocal, engine
from app.models import Photo
from app.services.ingest import new_original_key
from app.workers.upload_worker import Worker, handle_message
from tests.fakes import FakeS3Storage
from tests.images import make_image, sample_exif


def _database_ready() -> bool:
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1 FROM photos LIMIT 1"))
        return True
    except SQLAlchemyError:
        return False


pytestmark = pytest.mark.skipif(not _database_ready(), reason="needs Postgres with migrations applied")


def s3_event(key: str, event_name: str = "ObjectCreated:Put") -> str:
    """The message body S3 puts in SQS, trimmed to the fields that matter."""
    return json.dumps({
        "Records": [{
            "eventName": event_name,
            "s3": {"bucket": {"name": "photoblog-originals"}, "object": {"key": quote_plus(key), "size": 1}},
        }]
    })


@pytest.fixture
def storage(tmp_path):
    return FakeS3Storage(tmp_path)


@pytest.fixture(autouse=True)
def handoffs(monkeypatch):
    """Records what the upload worker passes to the analyze stage, instead of
    putting messages on the real analyze queue."""
    sent = []
    monkeypatch.setattr("app.workers.upload_worker.queues.enqueue", lambda queue, photo_id: sent.append((queue, photo_id)) or True)
    return sent


@pytest.fixture
def session():
    with SessionLocal() as s:
        yield s


@pytest.fixture
def cleanup(session):
    keys = []
    yield keys
    for photo in session.scalars(select(Photo).where(Photo.storage_key.in_(keys))):
        session.delete(photo)
    session.commit()


def photo_for(session, key):
    return session.scalar(select(Photo).where(Photo.storage_key == key))


# ---- handle_message: what happens to one message ----

def test_creates_photo_from_event(session, storage, cleanup):
    key = new_original_key(".jpg")
    cleanup.append(key)
    storage.save(key, make_image(exif=sample_exif()))

    handle_message(s3_event(key), session, storage)

    photo = photo_for(session, key)
    assert photo is not None
    assert photo.camera_model == "X-T5"
    assert str(photo.id) in key
    assert photo.original_filename == key.rsplit("/", 1)[-1]  # until /uploads/complete names it


def test_same_message_twice_makes_one_photo(session, storage, cleanup):
    key = new_original_key(".jpg")
    cleanup.append(key)
    storage.save(key, make_image())

    handle_message(s3_event(key), session, storage)
    handle_message(s3_event(key), session, storage)

    assert len(session.scalars(select(Photo).where(Photo.storage_key == key)).all()) == 1


def test_test_event_is_skipped(session, storage):
    handle_message(json.dumps({"Event": "s3:TestEvent", "Bucket": "photoblog-originals"}), session, storage)


def test_unknown_keys_are_skipped(session, storage):
    for key in ["variants/x/thumb.jpg", "tests/hello.txt", "originals/not-a-uuid.jpg"]:
        handle_message(s3_event(key), session, storage)  # no error, nothing made


def test_other_events_are_skipped(session, storage):
    key = new_original_key(".jpg")
    storage.save(key, make_image())
    handle_message(s3_event(key, event_name="ObjectRemoved:Delete"), session, storage)
    assert photo_for(session, key) is None


def test_junk_is_rejected_and_removed(session, storage):
    key = new_original_key(".jpg")
    storage.save(key, b"not an image")
    handle_message(s3_event(key), session, storage)  # done, retrying won't help
    assert photo_for(session, key) is None
    assert not storage.exists(key)


def test_file_already_gone_is_done(session, storage):
    handle_message(s3_event(new_original_key(".jpg")), session, storage)


# ---- Worker: the SQS side (needs LocalStack) ----

def _sqs_client():
    os.environ.setdefault("AWS_ACCESS_KEY_ID", "test")
    os.environ.setdefault("AWS_SECRET_ACCESS_KEY", "test")
    import boto3
    from botocore.config import Config

    endpoint = os.environ.get("SQS_ENDPOINT_URL") or "http://localhost:4566"
    client = boto3.client(
        "sqs", endpoint_url=endpoint, region_name="ap-northeast-2",
        config=Config(connect_timeout=1, read_timeout=5, retries={"max_attempts": 1}),
    )
    try:
        client.list_queues()
    except Exception as e:
        pytest.skip(f"SQS not reachable at {endpoint}: {e}")
    return client


@pytest.fixture
def queue(monkeypatch):
    sqs = _sqs_client()
    name = f"photoblog-uploads-test-{uuid.uuid4().hex[:8]}"
    url = sqs.create_queue(QueueName=name, Attributes={"VisibilityTimeout": "1"})["QueueUrl"]
    monkeypatch.setattr("app.workers.upload_worker.settings.sqs_queue_name", name)
    yield sqs, url
    sqs.delete_queue(QueueUrl=url)


def messages_left(sqs, url) -> int:
    attrs = sqs.get_queue_attributes(
        QueueUrl=url, AttributeNames=["ApproximateNumberOfMessages", "ApproximateNumberOfMessagesNotVisible"]
    )["Attributes"]
    return int(attrs["ApproximateNumberOfMessages"]) + int(attrs["ApproximateNumberOfMessagesNotVisible"])


def test_worker_handles_and_deletes_message(queue, storage, session, cleanup, handoffs):
    sqs, url = queue
    key = new_original_key(".jpg")
    cleanup.append(key)
    storage.save(key, make_image())
    sqs.send_message(QueueUrl=url, MessageBody=s3_event(key))

    worker = Worker(sqs=sqs, storage=storage)
    assert worker.run_once(wait_seconds=1) == 1

    photo = photo_for(session, key)
    assert photo is not None
    assert messages_left(sqs, url) == 0
    assert handoffs == [("photoblog-analyze", photo.id)]  # passed on to the next stage


def test_worker_keeps_message_when_something_breaks(queue, storage, monkeypatch):
    sqs, url = queue
    key = new_original_key(".jpg")
    storage.save(key, make_image())
    sqs.send_message(QueueUrl=url, MessageBody=s3_event(key))

    def broken(*_args, **_kwargs):
        raise RuntimeError("database is down")

    monkeypatch.setattr("app.workers.upload_worker.ingest", broken)
    worker = Worker(sqs=sqs, storage=storage)
    assert worker.run_once(wait_seconds=1) == 0
    assert messages_left(sqs, url) == 1  # comes back for a retry, then the DLQ


def test_stop_ends_the_loop(queue, storage):
    sqs, _ = queue
    worker = Worker(sqs=sqs, storage=storage)
    worker.stop()
    worker.run()  # returns right away instead of polling forever

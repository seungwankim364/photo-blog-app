"""The crop stage: straightened photo and crops saved for a photo."""

import contextlib
import io
import json
import os
import uuid

import pytest
from PIL import Image

from app.services.editing import crop_key, edit_photo, edited_keys, straight_key
from app.services.ingest import new_original_key
from tests.dbtools import make_photo, needs_db, rolled_back_session
from tests.fakes import FakeS3Storage
from tests.synthetic import facade, tilted

pytestmark = needs_db(column="edited_at", migration="(0004)")


@pytest.fixture
def storage(tmp_path):
    return FakeS3Storage(tmp_path)


@pytest.fixture
def session():
    with rolled_back_session() as s:
        yield s


def photo_with_facade(session, storage, category="architecture"):
    key = new_original_key(".jpg")
    buf = io.BytesIO()
    Image.fromarray(tilted(facade(1200, 1500), 3)).save(buf, "JPEG", quality=95)
    storage.save(key, buf.getvalue())
    return make_photo(session, storage_key=key, category=category, focal_35mm=26)


def test_edit_saves_straightened_photo_and_crops(session, storage):
    photo = photo_with_facade(session, storage)
    edit_photo(session, storage, photo)

    assert float(photo.roll_deg) == pytest.approx(-3, abs=0.3)
    assert photo.edited_at is not None
    assert storage.exists(straight_key(photo.id))
    assert [c.rank for c in photo.crops] == [1, 2, 3]
    for c in photo.crops:
        assert storage.exists(c.storage_key)
        with Image.open(storage.path(c.storage_key)) as img:
            assert img.size == (c.w, c.h)


def test_edit_twice_is_skipped(session, storage):
    photo = photo_with_facade(session, storage)
    edit_photo(session, storage, photo)
    first = photo.edited_at
    edit_photo(session, storage, photo)
    assert photo.edited_at == first


def test_force_replaces_the_old_edits(session, storage):
    photo = photo_with_facade(session, storage)
    edit_photo(session, storage, photo)
    old_ids = {c.id for c in photo.crops}
    storage.save(f"variants/{photo.id}/crop-{next(iter(old_ids))}/thumb.jpg", b"old")

    edit_photo(session, storage, photo, force=True)
    assert {c.id for c in photo.crops}.isdisjoint(old_ids)
    assert [c.rank for c in photo.crops] == [1, 2, 3]
    assert not storage.exists(f"variants/{photo.id}/crop-{next(iter(old_ids))}/thumb.jpg")


def test_edited_keys_cover_every_file(session, storage):
    photo = photo_with_facade(session, storage)
    edit_photo(session, storage, photo)
    keys = edited_keys(photo)
    assert straight_key(photo.id) in keys and crop_key(photo.id, 1) in keys


# ---- the crop worker on SQS (needs LocalStack) ----

def _sqs_client():
    os.environ.setdefault("AWS_ACCESS_KEY_ID", "test")
    os.environ.setdefault("AWS_SECRET_ACCESS_KEY", "test")
    import boto3
    from botocore.config import Config

    endpoint = os.environ.get("SQS_ENDPOINT_URL") or "http://localhost:4566"
    client = boto3.client("sqs", endpoint_url=endpoint, region_name="ap-northeast-2",
                          config=Config(connect_timeout=1, read_timeout=5, retries={"max_attempts": 1}))
    try:
        client.list_queues()
    except Exception as e:
        pytest.skip(f"SQS not reachable at {endpoint}: {e}")
    return client


def test_crop_worker_from_queue(session, storage, monkeypatch):
    from app.workers.crop_worker import Worker

    sqs = _sqs_client()
    name = f"photoblog-crop-test-{uuid.uuid4().hex[:8]}"
    url = sqs.create_queue(QueueName=name, Attributes={"VisibilityTimeout": "1"})["QueueUrl"]
    monkeypatch.setattr("app.workers.crop_worker.settings.crop_queue_name", name)
    try:
        photo = photo_with_facade(session, storage)
        sqs.send_message(QueueUrl=url, MessageBody=json.dumps({"photo_id": str(photo.id)}))
        worker = Worker(sqs=sqs, storage=storage, session_factory=lambda: contextlib.nullcontext(session))
        assert worker.run_once(wait_seconds=1) == 1
        assert len(photo.crops) == 3
    finally:
        sqs.delete_queue(QueueUrl=url)

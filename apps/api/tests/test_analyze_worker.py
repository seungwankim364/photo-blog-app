"""The analyze stage: embedding and category for a photo."""

import contextlib
import json
import os
import uuid

import pytest
from PIL import Image

from app.models import Photo
from app.services import classify as classify_module
from app.services.ingest import new_original_key
from app.workers.analyze_worker import Worker, analyze
from tests.dbtools import make_photo, needs_db, rolled_back_session
from tests.fakes import FakeEmbedder, FakeS3Storage

pytestmark = needs_db(column="category", migration="(0003)")


@pytest.fixture
def storage(tmp_path):
    return FakeS3Storage(tmp_path)


@pytest.fixture(autouse=True)
def handoffs(monkeypatch):
    """Records what goes to the crop stage instead of using the real crop queue."""
    sent = []
    monkeypatch.setattr("app.workers.analyze_worker.queues.enqueue", lambda q, pid, **kw: sent.append((q, pid)) or True)
    return sent


@pytest.fixture
def embedder():
    classify_module._category_text_vectors.cache_clear()
    return FakeEmbedder()


@pytest.fixture
def session():
    with rolled_back_session(hide_my_labels=True) as s:
        yield s


def photo_with_file(session, storage, color) -> Photo:
    import io

    key = new_original_key(".jpg")
    buf = io.BytesIO()
    Image.new("RGB", (600, 400), color).save(buf, "JPEG")
    storage.save(key, buf.getvalue())
    return make_photo(session, storage_key=key)


def test_analyze_sets_embedding_and_category(session, storage, embedder):
    photo = photo_with_file(session, storage, (30, 200, 40))  # green
    analyze(session, storage, embedder, photo)

    session.refresh(photo)
    assert len(photo.embedding) == 512
    assert photo.category == "nature"
    assert photo.category_source == "model"
    assert photo.category_method == "zero_shot"
    assert float(photo.category_confidence) > 0.9
    assert photo.model_category == "nature"  # kept even if I change the category later


def test_analyze_twice_embeds_once(session, storage, embedder):
    photo = photo_with_file(session, storage, (200, 30, 30))
    analyze(session, storage, embedder, photo)
    analyze(session, storage, embedder, photo)
    assert embedder.image_calls == 1


def test_my_label_is_never_overwritten(session, storage, embedder):
    photo = photo_with_file(session, storage, (200, 30, 30))  # looks like architecture
    photo.category, photo.category_source = "daily", "me"
    session.commit()

    analyze(session, storage, embedder, photo)
    session.refresh(photo)
    assert (photo.category, photo.category_source) == ("daily", "me")
    assert photo.embedding is not None  # still embedded, so it can serve as a k-NN example


# ---- the SQS side (needs LocalStack) ----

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


@pytest.fixture
def queue(monkeypatch):
    sqs = _sqs_client()
    name = f"photoblog-analyze-test-{uuid.uuid4().hex[:8]}"
    url = sqs.create_queue(QueueName=name, Attributes={"VisibilityTimeout": "1"})["QueueUrl"]
    monkeypatch.setattr("app.workers.analyze_worker.settings.analyze_queue_name", name)
    yield sqs, url
    sqs.delete_queue(QueueUrl=url)


def test_worker_analyzes_from_queue(queue, session, storage, embedder, handoffs):
    sqs, url = queue
    photo = photo_with_file(session, storage, (40, 40, 220))  # blue
    sqs.send_message(QueueUrl=url, MessageBody=json.dumps({"photo_id": str(photo.id)}))

    # The worker uses the test's session, so its work is rolled back too.
    worker = Worker(sqs=sqs, storage=storage, embedder=embedder,
                    session_factory=lambda: contextlib.nullcontext(session))
    assert worker.run_once(wait_seconds=1) == 1
    session.refresh(photo)
    assert photo.category == "art"
    assert handoffs == [("photoblog-straighten", photo.id)]  # passed on to the straighten stage


def test_worker_skips_deleted_photo(queue, session, storage, embedder):
    sqs, url = queue
    sqs.send_message(QueueUrl=url, MessageBody=json.dumps({"photo_id": str(uuid.uuid4())}))
    worker = Worker(sqs=sqs, storage=storage, embedder=embedder,
                    session_factory=lambda: contextlib.nullcontext(session))
    assert worker.run_once(wait_seconds=1) == 1  # handled: nothing to do


def test_unsure_clip_asks_the_classify_agent(session, storage, embedder, monkeypatch):
    from app.agents.classify_agent import ClassifyAgent
    from app.workers.analyze_worker import analyze
    from tests.fake_model import ScriptedModel, tool_use

    monkeypatch.setattr("app.workers.analyze_worker.settings.classify_llm_below", 1.01)  # always unsure
    photo = photo_with_file(session, storage, (200, 30, 30))
    model = ScriptedModel([tool_use("set_category", category="art", confidence=0.8, reason="A painted mural.")])
    analyze(session, storage, embedder, photo, agent=ClassifyAgent(model, "fast"))

    assert (photo.category, photo.category_method, float(photo.category_confidence)) == ("art", "llm", 0.8)
    assert photo.model_category == "art"
    assert photo.agent_log["classify"]["reason"] == "A painted mural."


def test_sure_clip_skips_the_agent(session, storage, embedder, monkeypatch):
    from app.agents.classify_agent import ClassifyAgent
    from app.workers.analyze_worker import analyze
    from tests.fake_model import ScriptedModel

    monkeypatch.setattr("app.workers.analyze_worker.settings.classify_llm_below", 0.0)
    model = ScriptedModel()  # would fail if called
    analyze(session, storage, embedder, photo_with_file(session, storage, (200, 30, 30)), agent=ClassifyAgent(model, "fast"))
    assert model.requests == []

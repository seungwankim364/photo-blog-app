"""The crop stage: straightened photo and crops saved for a photo."""

import contextlib
import io
import json
import os
import uuid

import numpy as np
import pytest
from PIL import Image

from app.services.editing import canvas_key, canvas_mask_key, crop_key, edit_photo, edited_keys, straight_key
from app.services.ingest import new_original_key
from tests.dbtools import make_photo, needs_db, rolled_back_session
from tests.fakes import FakeS3Storage
from tests.synthetic import facade, tilted
from app.config import settings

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
    assert [c.rank for c in photo.crops] == list(range(1, settings.compose_max_crops + 1))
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
    assert [c.rank for c in photo.crops] == list(range(1, settings.compose_max_crops + 1))
    assert not storage.exists(f"variants/{photo.id}/crop-{next(iter(old_ids))}/thumb.jpg")


def test_edited_keys_cover_every_file(session, storage):
    photo = photo_with_facade(session, storage)
    edit_photo(session, storage, photo)
    keys = edited_keys(photo)
    assert straight_key(photo.id) in keys and crop_key(photo.id, 1) in keys
    assert {canvas_key(photo.id), canvas_mask_key(photo.id)} <= set(keys)
    assert all(storage.exists(k) for k in keys if not k.startswith("variants/"))


def test_crops_come_from_the_whole_canvas(session, storage):
    """The canvas keeps what the safe rectangle cuts off, and its mask says which
    pixels are photo. Every crop is cut from inside the photo part."""
    photo = photo_with_facade(session, storage)
    edit_photo(session, storage, photo)
    with Image.open(storage.path(canvas_key(photo.id))) as canvas, \
         Image.open(storage.path(straight_key(photo.id))) as straight, \
         Image.open(storage.path(canvas_mask_key(photo.id))) as mask:
        assert canvas.size == mask.size and canvas.width > straight.width
        m = np.asarray(mask) > 0
    for c in photo.crops:
        assert m[c.y:c.y + c.h, c.x:c.x + c.w].mean() > 0.99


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


def test_straighten_then_compose_workers_from_queues(session, storage, monkeypatch):
    from app.workers import compose_worker, straighten_worker

    sqs = _sqs_client()
    names = {k: f"photoblog-{k}-test-{uuid.uuid4().hex[:8]}" for k in ("straighten", "compose")}
    urls = {k: sqs.create_queue(QueueName=n, Attributes={"VisibilityTimeout": "1"})["QueueUrl"] for k, n in names.items()}
    monkeypatch.setattr("app.config.settings.straighten_queue_name", names["straighten"])
    monkeypatch.setattr("app.config.settings.compose_queue_name", names["compose"])
    monkeypatch.setattr("app.services.queues._sqs", lambda: sqs)
    try:
        photo = photo_with_facade(session, storage)
        sqs.send_message(QueueUrl=urls["straighten"], MessageBody=json.dumps({"photo_id": str(photo.id)}))
        sessions = dict(sqs=sqs, storage=storage, session_factory=lambda: contextlib.nullcontext(session), agent=None)

        assert straighten_worker.Worker(**sessions).run_once(wait_seconds=1) == 1
        assert photo.straight_key and photo.straighten_method == "rules" and not photo.crops
        assert compose_worker.Worker(**sessions).run_once(wait_seconds=1) == 1  # handed over by the straighten worker
        assert len(photo.crops) == settings.compose_max_crops and photo.status == "review"
    finally:
        for url in urls.values():
            sqs.delete_queue(QueueUrl=url)


# ---- with agents (scripted models) ----

def test_agents_decide_the_edit(session, storage):
    from app.agents.compose_agent import ComposeAgent
    from app.agents.straighten_agent import StraightenAgent
    from tests.fake_model import ScriptedModel, tool_use

    photo = photo_with_facade(session, storage)
    straighten = StraightenAgent(ScriptedModel([tool_use("finish", roll_deg=-3, pitch_deg=0, yaw_deg=0, reason="Columns upright.")]), "m")
    edges = {"top": "cornice", "right": "column", "bottom": "plinth", "left": "column"}
    crops = [{"x": 15, "y": 15, "w": 60, "h": 60, "ratio": "1:1", "reason": "reason 0", "edges": edges}]
    compose = ComposeAgent(ScriptedModel([tool_use("finish", crops=crops)]), "m")

    edit_photo(session, storage, photo, straighten_agent=straighten, compose_agent=compose)

    assert photo.straighten_method == "agent" and float(photo.roll_deg) == -3
    assert photo.agent_log["straighten"]["reason"] == "Columns upright."
    assert [(c.method, c.reason) for c in photo.crops] == [("agent", "reason 0")]
    assert photo.crops[0].scores  # scored by the rules too, for comparison
    assert photo.crops[0].w == photo.crops[0].h  # the ratio it chose
    assert photo.agent_log["compose"]["crops"][0]["edges"] == edges
    assert photo.status == "review"


def test_failed_agents_fall_back_to_the_rules(session, storage):
    from app.agents.compose_agent import ComposeAgent
    from app.agents.straighten_agent import StraightenAgent
    from tests.fake_model import ScriptedModel

    photo = photo_with_facade(session, storage)
    down = RuntimeError("ThrottlingException")
    edit_photo(session, storage, photo, straighten_agent=StraightenAgent(ScriptedModel(down), "m"),
               compose_agent=ComposeAgent(ScriptedModel(down), "m"))

    assert photo.straighten_method == "rules" and float(photo.roll_deg) == pytest.approx(-3, abs=0.3)
    assert "ThrottlingException" in photo.agent_log["straighten"]["error"]
    assert len(photo.crops) == settings.compose_max_crops and {c.method for c in photo.crops} == {"rules"}


class _CropsAt:
    """A compose agent that returns fixed crops, in canvas pixels relative to the
    canvas size, so the test controls exactly what needs filling."""

    def __init__(self, make):
        self.make = make

    def decide(self, canvas, *, category, mask=None):
        from app.agents.compose_agent import ComposeDecision

        return ComposeDecision(self.make(canvas.shape[1], canvas.shape[0]), "agent", {})


def _corner_crop(w, h):
    from app.agents.compose_agent import CropChoice

    # The top-left corner of the canvas: part of it is empty after the tilt.
    return [CropChoice(0, 0, w // 2, w // 2, reason="Corner.", ratio="1:1", fill_prompt="pale sky",
                       erase=[(w // 4, w // 4, 20, 20, "a sign")])]


def test_crops_that_need_pixels_are_filled_and_the_mask_kept(session, storage):
    from app.services.editing import crop_fill_key
    from tests.test_fill import GREEN, FakeStability, filler

    photo = photo_with_facade(session, storage)
    fake = FakeStability()
    edit_photo(session, storage, photo, compose_agent=_CropsAt(_corner_crop), filler=filler(fake))

    crop = photo.crops[0]
    assert crop.fill_key == crop_fill_key(photo.id, 1) and storage.exists(crop.fill_key)
    assert 0 < float(crop.fill_share) < 0.5
    with Image.open(storage.path(crop.storage_key)) as img:
        assert img.size == (crop.w, crop.h)
        corner = np.asarray(img)[:10, :10]
    assert np.abs(corner.astype(int) - GREEN).max() < 40  # the empty corner was filled (JPEG, so roughly)
    assert photo.agent_log["compose"]["fill"][0]["erased"] == 1
    assert crop.fill_key in edited_keys(photo)


def test_without_a_filler_such_a_crop_is_shrunk_to_photo_only(session, storage):
    from app.services.fill import fill_share
    from app.services.editing import _read_gray

    photo = photo_with_facade(session, storage)
    edit_photo(session, storage, photo, compose_agent=_CropsAt(_corner_crop))
    crop = photo.crops[0]
    mask = _read_gray(storage, canvas_mask_key(photo.id))
    assert crop.fill_key is None and float(crop.fill_share) == 0
    assert fill_share(mask, (crop.x, crop.y, crop.w, crop.h)) <= 0.002


def test_a_failed_fill_falls_back_to_shrinking(session, storage):
    from tests.test_fill import FakeStability, filler

    photo = photo_with_facade(session, storage)
    edit_photo(session, storage, photo, compose_agent=_CropsAt(_corner_crop), filler=filler(FakeStability(fail=True)))
    assert photo.crops[0].fill_key is None
    assert "CONTENT_FILTERED" in photo.agent_log["compose"]["fill"][0]["error"]

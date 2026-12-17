"""Review: approve or reject, what the blog then shows, and the saved decisions."""

import io
import uuid

import pytest
from PIL import Image
from sqlalchemy import select
from app.config import settings

from app.db import SessionLocal
from app.models import Photo, Review
from app.services.editing import edit_photo
from tests.dbtools import needs_db
from tests.synthetic import facade, tilted
from tests.test_photos import client, make_image, storage, upload  # noqa: F401  fixtures

pytestmark = needs_db(column="reviewed_at", migration="(0005)")


def edited_photo(client, storage, category="architecture") -> dict:
    """An uploaded photo after the analyze and crop workers (run in-process)."""
    buf = io.BytesIO()
    Image.fromarray(tilted(facade(900, 1100), 3)).save(buf, "JPEG")
    photo_id = upload(client, buf.getvalue()).json()["id"]
    with SessionLocal() as session:
        photo = session.get(Photo, photo_id)
        photo.category, photo.category_source, photo.category_method = category, "model", "zero_shot"
        photo.model_category = category
        photo.category_confidence = 0.8
        edit_photo(session, storage, photo)
    return client.get(f"/photos/{photo_id}").json()


def reviews_of(photo_id) -> list[Review]:
    with SessionLocal() as session:
        return list(session.scalars(select(Review).where(Review.photo_id == photo_id).order_by(Review.created_at)))


def ids(res) -> list[str]:
    return [p["id"] for p in res.json()]


def test_new_upload_waits_for_review(client):
    photo = upload(client, make_image()).json()
    assert photo["status"] == "processing"
    assert photo["id"] in ids(client.get("/photos/review"))
    assert photo["id"] not in ids(client.get("/photos", params={"limit": 200}))


def test_compose_stage_moves_it_to_review(client, storage):
    assert edited_photo(client, storage)["status"] == "review"


def test_approve_with_a_crop(client, storage):
    photo = edited_photo(client, storage)
    second = photo["crops"][1]

    res = client.post(f"/photos/{photo['id']}/approve", json={"crop_id": second["id"]})
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "published"
    assert body["chosen_crop"]["id"] == second["id"]
    # Approving confirms the model's category, so it becomes one of my labels.
    assert body["category"] == "architecture" and body["category_source"] == "me"

    assert photo["id"] in ids(client.get("/photos", params={"limit": 200}))
    assert photo["id"] not in ids(client.get("/photos/review"))

    [review] = reviews_of(photo["id"])
    assert review.decision == "approved" and review.crop_rank == 2
    assert review.suggested_category == "architecture" and review.suggested_method == "zero_shot"
    assert review.crop_box == {k: second[k] for k in ("x", "y", "w", "h")}
    assert [s["rank"] for s in review.suggestions] == list(range(1, settings.compose_max_crops + 1))


def test_published_display_is_the_chosen_crop(client, storage):
    photo = edited_photo(client, storage)
    crop = photo["crops"][0]
    client.post(f"/photos/{photo['id']}/approve", json={"crop_id": crop["id"]})

    res = client.get(f"/photos/{photo['id']}/file", params={"size": "display"})
    assert Image.open(io.BytesIO(res.content)).size == (crop["w"], crop["h"])
    # The original is still the file as uploaded.
    res = client.get(f"/photos/{photo['id']}/file")
    assert Image.open(io.BytesIO(res.content)).size == (900, 1100)


def test_approve_without_crop_shows_the_straightened_photo(client, storage):
    photo = edited_photo(client, storage)
    body = client.post(f"/photos/{photo['id']}/approve", json={"crop_id": None}).json()
    assert body["chosen_crop"] is None

    straight = client.get(f"/photos/{photo['id']}/straight/file", params={"size": "thumb"}).content
    shown = client.get(f"/photos/{photo['id']}/file", params={"size": "thumb"}).content
    assert shown == straight


def test_approve_with_my_own_category(client, storage):
    photo = edited_photo(client, storage)
    body = client.post(f"/photos/{photo['id']}/approve", json={"category": "art"}).json()
    assert body["category"] == "art" and body["category_source"] == "me"
    [review] = reviews_of(photo["id"])
    assert (review.suggested_category, review.category) == ("architecture", "art")


def test_approve_needs_a_category(client):
    photo = upload(client, make_image()).json()  # never classified
    assert client.post(f"/photos/{photo['id']}/approve", json={}).status_code == 422
    assert client.post(f"/photos/{photo['id']}/approve", json={"category": "daily"}).status_code == 200


def test_crop_of_another_photo_is_422(client, storage):
    a, b = edited_photo(client, storage), edited_photo(client, storage)
    res = client.post(f"/photos/{a['id']}/approve", json={"crop_id": b["crops"][0]["id"]})
    assert res.status_code == 422
    assert client.post(f"/photos/{a['id']}/approve", json={"crop_id": str(uuid.uuid4())}).status_code == 422


def test_reject(client, storage):
    photo = edited_photo(client, storage)
    body = client.post(f"/photos/{photo['id']}/reject", json={"note": "blurry"}).json()
    assert body["status"] == "rejected"
    assert photo["id"] not in ids(client.get("/photos", params={"limit": 200}))
    assert photo["id"] not in ids(client.get("/photos/review"))
    assert photo["id"] in ids(client.get("/photos", params={"status": "rejected", "limit": 200}))
    [review] = reviews_of(photo["id"])
    assert review.decision == "rejected" and review.note == "blurry"


def test_editing_again_sends_it_back_to_review(client, storage):
    photo = edited_photo(client, storage)
    client.post(f"/photos/{photo['id']}/approve", json={"crop_id": photo["crops"][0]["id"]})
    with SessionLocal() as session:
        edit_photo(session, storage, session.get(Photo, photo["id"]), force=True)

    body = client.get(f"/photos/{photo['id']}").json()
    assert body["status"] == "review" and body["chosen_crop"] is None
    # The decision made before the new edit is still there.
    assert len(reviews_of(photo["id"])) == 1


def test_every_decision_is_kept(client, storage):
    photo = edited_photo(client, storage)
    client.post(f"/photos/{photo['id']}/approve", json={"crop_id": photo["crops"][0]["id"]})
    client.post(f"/photos/{photo['id']}/approve", json={"crop_id": photo["crops"][2]["id"]})
    assert [r.crop_rank for r in reviews_of(photo["id"])] == [1, 3]


def test_deleting_the_photo_deletes_its_reviews(client, storage):
    photo = edited_photo(client, storage)
    client.post(f"/photos/{photo['id']}/approve", json={})
    client.created.remove(photo["id"])
    assert client.delete(f"/photos/{photo['id']}").status_code == 204
    assert reviews_of(photo["id"]) == []


def test_status_values_are_checked(client):
    assert client.get("/photos", params={"status": "pending"}).status_code == 422


def test_moving_into_architecture_straightens_again(client, storage, monkeypatch):
    sent = []
    monkeypatch.setattr("app.routers.photos.queues.enqueue", lambda q, pid, **kw: sent.append((q, str(pid), kw)) or True)
    photo = edited_photo(client, storage, category="daily")

    client.put(f"/photos/{photo['id']}/category", json={"category": "nature"})  # keystone still off
    assert sent == []
    client.put(f"/photos/{photo['id']}/category", json={"category": "architecture"})
    assert sent == [("photoblog-straighten", photo["id"], {"force": True})]


def test_category_on_an_unedited_photo_sends_nothing(client, monkeypatch):
    sent = []
    monkeypatch.setattr("app.routers.photos.queues.enqueue", lambda q, pid, **kw: sent.append(q) or True)
    photo = upload(client, make_image()).json()
    client.put(f"/photos/{photo['id']}/category", json={"category": "architecture"})
    assert sent == []



def test_changing_the_category_first_keeps_the_models_guess(client, storage, monkeypatch):
    monkeypatch.setattr("app.routers.photos.queues.enqueue", lambda q, pid, **kw: True)
    photo = edited_photo(client, storage, category="daily")
    client.put(f"/photos/{photo['id']}/category", json={"category": "architecture"})
    client.post(f"/photos/{photo['id']}/approve", json={})
    [review] = reviews_of(photo["id"])
    assert (review.suggested_category, review.suggested_method, review.category) == ("daily", "zero_shot", "architecture")

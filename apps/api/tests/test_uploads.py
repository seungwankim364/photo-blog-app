"""Direct-to-S3 upload endpoints. Uses FakeS3Storage, so no LocalStack is needed,
but the database is (skipped when it isn't running, like test_photos.py)."""

import re

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.db import engine
from app.main import app
from app.services.storage import LocalStorage, get_storage
from tests.fakes import FakeS3Storage
from tests.images import make_image, sample_exif


def _database_ready() -> bool:
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1 FROM photos LIMIT 1"))
        return True
    except SQLAlchemyError:
        return False


needs_db = pytest.mark.skipif(not _database_ready(), reason="needs Postgres with migrations applied")

KEY = re.compile(r"^originals/[0-9a-f-]{36}\.(jpg|png|heic)$")


@pytest.fixture
def storage(tmp_path):
    fake = FakeS3Storage(tmp_path)
    app.dependency_overrides[get_storage] = lambda: fake
    yield fake
    app.dependency_overrides.clear()


@pytest.fixture
def client(storage):
    created = []
    with TestClient(app) as c:
        c.created = created
        yield c
        for photo_id in created:
            c.delete(f"/photos/{photo_id}")


def ticket(client, **overrides):
    body = {"filename": "IMG_0001.HEIC", "content_type": "image/jpeg", "size_bytes": 1000, **overrides}
    return client.post("/uploads", json=body)


def complete(client, key, filename="IMG_0001.jpg"):
    res = client.post("/uploads/complete", json={"key": key, "filename": filename})
    if res.status_code in (200, 201):
        client.created.append(res.json()["id"])
    return res


# ---- POST /uploads (no database needed) ----

def test_ticket_has_key_url_and_headers(client):
    res = ticket(client, content_type="image/heic")
    assert res.status_code == 201
    body = res.json()
    assert KEY.match(body["key"]) and body["key"].endswith(".heic")
    assert body["method"] == "PUT"
    assert body["headers"] == {"Content-Type": "image/heic"}
    assert body["upload_url"].startswith("http://s3.test/originals/")
    assert body["expires_in"] == 300


def test_every_ticket_gets_a_new_key(client):
    assert ticket(client).json()["key"] != ticket(client).json()["key"]


def test_ticket_rejects_other_types(client):
    assert ticket(client, content_type="image/gif").status_code == 422


def test_ticket_rejects_too_large(client):
    assert ticket(client, size_bytes=31 * 1024 * 1024).status_code == 413


def test_ticket_needs_s3(tmp_path):
    app.dependency_overrides[get_storage] = lambda: LocalStorage(tmp_path)
    try:
        with TestClient(app) as c:
            assert ticket(c).status_code == 501
    finally:
        app.dependency_overrides.clear()


# ---- POST /uploads/complete ----

@needs_db
def test_complete_creates_photo_with_exif(client, storage):
    key = ticket(client).json()["key"]
    storage.save(key, make_image(exif=sample_exif()))  # what the browser's PUT does

    res = complete(client, key, filename="DSCF0001.JPG")
    assert res.status_code == 201
    photo = res.json()
    assert photo["original_filename"] == "DSCF0001.JPG"
    assert photo["camera_model"] == "X-T5"
    assert key.split("/")[1].startswith(photo["id"])  # the photo id is in the key


@needs_db
def test_complete_twice_returns_the_same_photo(client, storage):
    key = ticket(client).json()["key"]
    storage.save(key, make_image())

    first = complete(client, key)
    second = client.post("/uploads/complete", json={"key": key, "filename": "x.jpg"})
    assert first.status_code == 201 and second.status_code == 200
    assert first.json()["id"] == second.json()["id"]


@needs_db
def test_complete_names_a_photo_the_worker_made(client, storage):
    from app.db import SessionLocal
    from app.services.ingest import ingest

    key = ticket(client).json()["key"]
    storage.save(key, make_image())
    with SessionLocal() as session:  # the worker gets there first
        ingest(session, storage, key, original_filename=key.rsplit("/", 1)[-1])

    res = complete(client, key, filename="DSCF0042.JPG")
    assert res.status_code == 200
    assert res.json()["original_filename"] == "DSCF0042.JPG"


@needs_db
def test_complete_before_upload_is_404(client):
    key = ticket(client).json()["key"]
    assert complete(client, key).status_code == 404


@needs_db
def test_complete_with_junk_is_415_and_removes_it(client, storage):
    key = ticket(client).json()["key"]
    storage.save(key, b"not an image")
    assert complete(client, key).status_code == 415
    assert not storage.exists(key)


@needs_db
def test_complete_with_too_large_file_is_413_and_removes_it(client, storage, monkeypatch):
    key = ticket(client).json()["key"]
    storage.save(key, make_image())
    monkeypatch.setattr("app.services.ingest.settings.max_upload_mb", 0)
    assert complete(client, key).status_code == 413
    assert not storage.exists(key)


@needs_db
def test_complete_only_accepts_keys_from_tickets(client):
    for key in ["variants/x/thumb.jpg", "originals/../secret.jpg", "originals/not-a-uuid.jpg"]:
        assert complete(client, key).status_code == 422


# ---- reading files back when storage is S3 ----

@needs_db
def test_files_redirect_to_presigned_urls(client, storage):
    key = ticket(client).json()["key"]
    storage.save(key, make_image(size=(1200, 900)))
    photo_id = complete(client, key).json()["id"]

    original = client.get(f"/photos/{photo_id}/file", follow_redirects=False)
    assert original.status_code == 307
    assert original.headers["location"].startswith(f"http://s3.test/{key}")
    assert original.headers["cache-control"] == "no-store"

    thumb = client.get(f"/photos/{photo_id}/file", params={"size": "thumb"}, follow_redirects=False)
    assert thumb.status_code == 307
    assert f"variants/{photo_id}/thumb.jpg" in thumb.headers["location"]
    assert storage.exists(f"variants/{photo_id}/thumb.jpg")  # made on the way

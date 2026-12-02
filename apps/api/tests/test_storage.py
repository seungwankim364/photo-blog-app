"""The same rules, checked against every storage backend.

`local` always runs. `s3` runs against LocalStack (or any S3) when it's reachable
and the bucket exists, and is skipped otherwise:

    S3_ENDPOINT_URL=http://localhost:4566 pytest tests/test_storage.py -v
"""

import os
import uuid

import pytest

from app.config import settings
from app.services.storage import LocalStorage


def _s3_storage():
    os.environ.setdefault("AWS_ACCESS_KEY_ID", "test")
    os.environ.setdefault("AWS_SECRET_ACCESS_KEY", "test")
    endpoint = os.environ.get("S3_ENDPOINT_URL", settings.s3_endpoint_url) or "http://localhost:4566"
    try:
        import boto3
        from botocore.config import Config

        client = boto3.client(
            "s3",
            endpoint_url=endpoint,
            region_name=settings.aws_region,
            config=Config(connect_timeout=1, read_timeout=2, retries={"max_attempts": 1}),
        )
        client.head_bucket(Bucket=settings.s3_bucket)
    except Exception as e:  # LocalStack not running, or the bucket not created yet
        pytest.skip(f"S3 not reachable at {endpoint} with bucket {settings.s3_bucket}: {e}")

    from app.services.s3_storage import S3Storage

    return S3Storage(bucket=settings.s3_bucket, endpoint_url=endpoint)


@pytest.fixture(params=["local", "s3"])
def storage(request, tmp_path):
    if request.param == "local":
        yield LocalStorage(tmp_path)
        return
    s3 = _s3_storage()
    created = []
    original_save = s3.save

    def tracked_save(key, data, content_type=None):
        created.append(key)
        original_save(key, data, content_type)

    s3.save = tracked_save
    yield s3
    for key in created:  # clean up the bucket
        s3.s3.delete_object(Bucket=s3.bucket, Key=key)


@pytest.fixture
def key():
    # Unique per test, with folders like the API uses.
    return f"tests/{uuid.uuid4()}/photo.jpg"


def test_save_then_read(storage, key):
    storage.save(key, b"photo bytes")
    assert storage.read(key) == b"photo bytes"


def test_save_replaces(storage, key):
    storage.save(key, b"first")
    storage.save(key, b"second")
    assert storage.read(key) == b"second"


def test_exists(storage, key):
    assert storage.exists(key) is False
    storage.save(key, b"x")
    assert storage.exists(key) is True


def test_read_missing_raises_file_not_found(storage, key):
    with pytest.raises(FileNotFoundError):
        storage.read(key)


def test_delete(storage, key):
    storage.save(key, b"x")
    storage.delete(key)
    assert storage.exists(key) is False


def test_delete_missing_is_fine(storage, key):
    storage.delete(key)  # no error


def test_binary_data_round_trips(storage, key):
    data = bytes(range(256)) * 100
    storage.save(key, data)
    assert storage.read(key) == data


# ---- presigned URLs: S3 only, the local folder has none ----

@pytest.fixture
def s3(storage):
    if isinstance(storage, LocalStorage):
        pytest.skip("presigned URLs are S3 only")
    return storage


def test_presigned_put_then_read(s3, key):
    import httpx

    url = s3.presigned_put_url(key, "image/jpeg", 60)
    res = httpx.put(url, content=b"from the browser", headers={"Content-Type": "image/jpeg"})
    assert res.status_code == 200
    assert s3.read(key) == b"from the browser"
    s3.delete(key)


def test_presigned_get(s3, key):
    import httpx

    s3.save(key, b"photo bytes")
    res = httpx.get(s3.presigned_get_url(key, 60))
    assert res.status_code == 200 and res.content == b"photo bytes"


def test_saved_content_type_comes_back(s3, key):
    import httpx

    s3.save(key, b"jpeg bytes", "image/jpeg")
    res = httpx.get(s3.presigned_get_url(key, 60))
    assert res.headers["content-type"] == "image/jpeg"

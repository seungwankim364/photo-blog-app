"""Turns a file that is already in storage into a photo row.

Used by POST /photos (file sent to the API), POST /uploads/complete (file sent
straight to S3 by the browser) and, in the next step, by the worker that reads
S3 events from SQS. They can race for the same file: whoever comes second gets
the row the first one made, so the same upload never becomes two photos.
"""

import re
import uuid

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.config import settings
from app.models import Photo
from app.services.exif import SUPPORTED_FORMATS, UnsupportedImage, read_image
from app.services.storage import Storage

EXTENSIONS = sorted({ext.lstrip(".") for _, ext in SUPPORTED_FORMATS.values()})
# originals/<uuid>.<ext>: the only keys the API ever hands out.
ORIGINAL_KEY = re.compile(
    r"^originals/(?P<id>[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})\.(%s)$"
    % "|".join(EXTENSIONS)
)


class IngestError(Exception):
    status_code = 400


class NotUploaded(IngestError):
    status_code = 404


class TooLarge(IngestError):
    status_code = 413


class NotAnImage(IngestError):
    status_code = 415


def new_original_key(extension: str) -> str:
    return f"originals/{uuid.uuid4()}{extension}"


def photo_id_from_key(key: str) -> uuid.UUID:
    match = ORIGINAL_KEY.match(key)
    if not match:
        raise ValueError(f"not an original key: {key}")
    return uuid.UUID(match["id"])


def ingest(session: Session, storage: Storage, key: str, original_filename: str) -> Photo:
    """Reads the file at `key`, checks it, and creates its photo row (or returns the
    existing one). A file that is too big or not an image is deleted from storage."""
    photo_id = photo_id_from_key(key)

    existing = session.scalar(select(Photo).where(Photo.storage_key == key))
    if existing is not None:
        return existing

    try:
        data = storage.read(key)
    except FileNotFoundError as e:
        raise NotUploaded(f"nothing uploaded at {key}") from e

    # A presigned PUT can't limit the size, so it's checked here, after the fact.
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        storage.delete(key)
        raise TooLarge(f"file is larger than {settings.max_upload_mb} MB")
    if not data:
        storage.delete(key)
        raise NotAnImage("empty file")

    try:
        info = read_image(data)
    except UnsupportedImage as e:
        storage.delete(key)
        raise NotAnImage(f"{e}. Use JPEG, HEIC or PNG") from e

    photo = Photo(
        id=photo_id,
        storage_key=key,
        original_filename=original_filename,
        content_type=info.content_type,
        size_bytes=len(data),
        width=info.width,
        height=info.height,
        taken_at=info.taken_at,
        camera_make=info.camera_make,
        camera_model=info.camera_model,
        lens_model=info.lens_model,
        focal_length_mm=info.focal_length_mm,
        focal_35mm=info.focal_35mm,
        aperture=info.aperture,
        shutter=info.shutter,
        iso=info.iso,
        exif_raw=info.exif_raw,
    )
    session.add(photo)
    try:
        session.commit()
    except IntegrityError:
        # Someone else (the worker, a retry) made the row a moment ago.
        session.rollback()
        return session.scalar(select(Photo).where(Photo.storage_key == key))

    session.refresh(photo)
    return photo

"""Uploads that go straight from the browser to S3.

1. POST /uploads: the browser says what it wants to upload and gets a presigned
   URL that works once, for one file, for a few minutes.
2. The browser PUTs the file to that URL. The bytes never pass through the API.
3. POST /uploads/complete: the browser says it's done and gets the photo back.
   The upload worker also makes the photo from the S3 event in SQS. Whichever
   comes first creates it, the other one gets the same photo. This call also
   saves the browser's file name, which the worker can't know.
"""

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy.orm import Session

from app.config import settings
from app.db import get_session
from app.models import Photo
from app.schemas.photo import PhotoDetail
from app.schemas.upload import UploadComplete, UploadRequest, UploadTicket
from app.services.ingest import IngestError, ingest, new_original_key, photo_id_from_key
from app.services.storage import Storage, can_presign, get_storage

router = APIRouter(prefix="/uploads", tags=["uploads"])

EXTENSION = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/heic": ".heic",
    "image/heif": ".heic",
}


@router.post("", response_model=UploadTicket, status_code=status.HTTP_201_CREATED)
def create_upload(data: UploadRequest, storage: Storage = Depends(get_storage)) -> UploadTicket:
    if not can_presign(storage):
        raise HTTPException(
            status.HTTP_501_NOT_IMPLEMENTED,
            "direct uploads need STORAGE_BACKEND=s3. Use POST /photos with the local folder",
        )
    if data.size_bytes > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"file is larger than {settings.max_upload_mb} MB")

    key = new_original_key(EXTENSION[data.content_type])
    ttl = settings.upload_url_ttl_seconds
    return UploadTicket(
        key=key,
        upload_url=storage.presigned_put_url(key, data.content_type, ttl),
        headers={"Content-Type": data.content_type},
        expires_in=ttl,
    )


@router.post("/complete", response_model=PhotoDetail)
def complete_upload(
    data: UploadComplete,
    response: Response,
    session: Session = Depends(get_session),
    storage: Storage = Depends(get_storage),
) -> Photo:
    """201 when this call made the photo, 200 when it already existed."""
    try:
        photo_id_from_key(data.key)
    except ValueError:
        raise HTTPException(422, "not an upload key from POST /uploads")

    filename = Path(data.filename).name
    existed = session.get(Photo, photo_id_from_key(data.key)) is not None
    try:
        photo = ingest(session, storage, data.key, filename)
    except IngestError as e:
        raise HTTPException(e.status_code, str(e))

    # The worker got there first and only knew the key, so add the real name.
    if photo.original_filename != filename:
        photo.original_filename = filename
        session.commit()
        session.refresh(photo)

    response.status_code = status.HTTP_200_OK if existed else status.HTTP_201_CREATED
    return photo

import uuid
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, File, HTTPException, Query, Response, UploadFile, status
from fastapi.responses import FileResponse, RedirectResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.db import get_session
from app.models import Photo, PhotoCrop
from app.schemas.photo import Approve, Category, CategoryUpdate, PhotoDetail, PhotoOut, Reject, Status
from app.services.exif import UnsupportedImage, read_image
from app.services import queues, review
from app.services.ingest import IngestError, ingest, new_original_key
from app.services.storage import LocalStorage, Storage, can_presign, get_storage
from app.services.editing import edited_keys, needs_new_edit
from app.services.variants import all_variant_keys, edited_variant_key, make_variant, variant_key

router = APIRouter(prefix="/photos", tags=["photos"])

CHUNK = 1024 * 1024
# The original and each crop never change (a new upload or a new edit gets a new
# id), so browsers and later CloudFront can keep them for a year.
IMMUTABLE = {"Cache-Control": "public, max-age=31536000, immutable"}
# The photo's display and thumb change when I pick a crop, and the straightened
# photo changes on a new edit: check with the server (cheap, a 304) every time.
REVALIDATE = {"Cache-Control": "no-cache"}


@router.post("", response_model=PhotoDetail, status_code=status.HTTP_201_CREATED)
def upload_photo(
    file: UploadFile = File(...),
    session: Session = Depends(get_session),
    storage: Storage = Depends(get_storage),
) -> Photo:
    """Upload through the API: the file goes in the request. Works with either
    storage. The web app uses POST /uploads instead when storage is S3."""
    data = _read_limited(file, settings.max_upload_mb * 1024 * 1024)

    # Check the type before storing anything, so junk never reaches storage.
    try:
        info = read_image(data)
    except UnsupportedImage as e:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, f"{e}. Use JPEG, HEIC or PNG")

    key = new_original_key(info.extension)
    storage.save(key, data, info.content_type)
    try:
        return ingest(session, storage, key, Path(file.filename or "upload").name)
    except IngestError as e:
        raise HTTPException(e.status_code, str(e))
    except Exception:
        # No row means nothing points at the file, so don't leave it behind.
        session.rollback()
        storage.delete(key)
        raise


@router.get("", response_model=list[PhotoOut])
def list_photos(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    category: Category | None = None,
    status_: Status | Literal["all"] = Query("published", alias="status"),
    session: Session = Depends(get_session),
) -> list[Photo]:
    """Newest first by when the photo was taken. Photos without a date come last.
    Published only, unless `status` says otherwise."""
    stmt = (
        select(Photo)
        .order_by(Photo.taken_at.desc().nulls_last(), Photo.created_at.desc())
        .limit(limit)
        .offset(offset)
    )
    if category:
        stmt = stmt.where(Photo.category == category)
    if status_ != "all":
        stmt = stmt.where(Photo.status == status_)
    return list(session.scalars(stmt))


@router.get("/review", response_model=list[PhotoDetail])
def review_queue(limit: int = Query(50, ge=1, le=200), session: Session = Depends(get_session)) -> list[Photo]:
    """Photos waiting for me, oldest upload first. Includes ones the workers haven't
    finished, so a photo is never stuck out of sight (and with the local folder,
    where no worker runs, they can still be approved)."""
    stmt = (
        select(Photo)
        .where(Photo.status.in_(("processing", "review")))
        .order_by(Photo.created_at)
        .limit(limit)
    )
    return list(session.scalars(stmt))


@router.get("/{photo_id}", response_model=PhotoDetail)
def get_photo(photo_id: uuid.UUID, session: Session = Depends(get_session)) -> Photo:
    return _get_or_404(session, photo_id)


@router.put("/{photo_id}/category", response_model=PhotoDetail)
def set_category(
    photo_id: uuid.UUID, data: CategoryUpdate, session: Session = Depends(get_session)
) -> Photo:
    """My own label. It becomes a k-NN example, and the analyze worker never changes it.

    Keystone correction is for architecture only, so moving a photo into or out of
    architecture sends it to the crop worker again (the old crops are replaced)."""
    photo = _get_or_404(session, photo_id)
    restraighten = photo.edited_at is not None and needs_new_edit(photo.category, data.category)
    photo.category = data.category
    photo.category_source = "me"
    session.commit()
    if restraighten:
        # Best effort: if the queue is down, "Edit again" on the photo page does the same.
        queues.enqueue(settings.straighten_queue_name, photo.id, force=True)
    session.refresh(photo)
    return photo


@router.post("/{photo_id}/approve", response_model=PhotoDetail)
def approve(photo_id: uuid.UUID, data: Approve, session: Session = Depends(get_session)) -> Photo:
    """Publishes the photo with this category and crop. Can be done again later to
    change the crop; every decision is kept."""
    photo = _get_or_404(session, photo_id)
    try:
        review.approve(session, photo, data.category, data.crop_id)
    except review.ReviewError as e:
        raise HTTPException(422, str(e))
    session.refresh(photo)
    return photo


@router.post("/{photo_id}/reject", response_model=PhotoDetail)
def reject(photo_id: uuid.UUID, data: Reject, session: Session = Depends(get_session)) -> Photo:
    """Keeps it off the blog. The photo stays, so the decision can still be learned from."""
    photo = _get_or_404(session, photo_id)
    review.reject(session, photo, data.note)
    session.refresh(photo)
    return photo


@router.post("/{photo_id}/analyze", status_code=status.HTTP_202_ACCEPTED)
def reanalyze(photo_id: uuid.UUID, session: Session = Depends(get_session)) -> dict:
    """Sends the photo to the analyze worker again, e.g. after uploading through the
    local folder (no S3 events) or when the worker was down."""
    _get_or_404(session, photo_id)
    if not queues.enqueue(settings.analyze_queue_name, photo_id):
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "analyze queue is not reachable")
    return {"queued": True}


@router.get("/{photo_id}/file")
def get_photo_file(
    photo_id: uuid.UUID,
    size: Literal["original", "display", "thumb"] = "original",
    session: Session = Depends(get_session),
    storage: Storage = Depends(get_storage),
) -> Response:
    """The image itself. `thumb` (640px) for grids, `display` (2048px) for the photo page,
    `original` for the uploaded file.

    Once published, `display` and `thumb` show what I approved: the chosen crop, or
    the straightened photo. `original` is always the file as uploaded.

    Local folder: the API sends the file. S3: a redirect to a short-lived presigned
    URL, so the bytes come from S3, not through the API. Later CloudFront."""
    photo = _get_or_404(session, photo_id)
    if size == "original":
        return _serve(storage, photo.storage_key, photo.content_type, None, size, IMMUTABLE)
    if photo.status == "published" and photo.chosen_crop is not None:
        crop = photo.chosen_crop
        variant = edited_variant_key(photo.id, f"crop-{crop.id}", size)
        return _serve(storage, crop.storage_key, "image/jpeg", variant, size, REVALIDATE)
    if photo.status == "published" and photo.straight_key:
        variant = edited_variant_key(photo.id, "straight", size)
        return _serve(storage, photo.straight_key, "image/jpeg", variant, size, REVALIDATE)
    return _serve(storage, photo.storage_key, photo.content_type, variant_key(photo.id, size), size, REVALIDATE)


@router.get("/{photo_id}/straight/file")
def get_straight_file(
    photo_id: uuid.UUID,
    size: Literal["original", "display", "thumb"] = "display",
    session: Session = Depends(get_session),
    storage: Storage = Depends(get_storage),
) -> Response:
    """The straightened photo from the crop worker."""
    photo = _get_or_404(session, photo_id)
    if not photo.straight_key:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "not edited yet")
    variant = None if size == "original" else edited_variant_key(photo.id, "straight", size)
    return _serve(storage, photo.straight_key, "image/jpeg", variant, size, REVALIDATE)


@router.get("/{photo_id}/crops/{crop_id}/file")
def get_crop_file(
    photo_id: uuid.UUID,
    crop_id: uuid.UUID,
    size: Literal["original", "display", "thumb"] = "display",
    session: Session = Depends(get_session),
    storage: Storage = Depends(get_storage),
) -> Response:
    crop = session.get(PhotoCrop, crop_id)
    if crop is None or crop.photo_id != photo_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "crop not found")
    variant = None if size == "original" else edited_variant_key(photo_id, f"crop-{crop.id}", size)
    return _serve(storage, crop.storage_key, "image/jpeg", variant, size, IMMUTABLE)


@router.post("/{photo_id}/edit", status_code=status.HTTP_202_ACCEPTED)
def reedit(photo_id: uuid.UUID, session: Session = Depends(get_session)) -> dict:
    """Straighten and crop again, replacing the earlier suggestions."""
    _get_or_404(session, photo_id)
    if not queues.enqueue(settings.straighten_queue_name, photo_id, force=True):
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "straighten queue is not reachable")
    return {"queued": True}


def _serve(
    storage: Storage, key: str, media_type: str, variant: str | None, size: str, cache: dict[str, str]
) -> Response:
    """Sends a stored image, or a resized JPEG copy of it made on first request."""
    if not storage.exists(key):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "file missing from storage")
    if variant is not None:
        if not storage.exists(variant):
            storage.save(variant, make_variant(storage.read(key), size), "image/jpeg")
        key, media_type = variant, "image/jpeg"

    if can_presign(storage):
        url = storage.presigned_get_url(key, settings.download_url_ttl_seconds)
        # Not cached: the presigned URL behind it expires.
        return RedirectResponse(url, status_code=307, headers={"Cache-Control": "no-store"})
    assert isinstance(storage, LocalStorage)
    return FileResponse(storage.path(key), media_type=media_type, headers=cache)


@router.delete("/{photo_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_photo(
    photo_id: uuid.UUID,
    session: Session = Depends(get_session),
    storage: Storage = Depends(get_storage),
) -> Response:
    photo = _get_or_404(session, photo_id)
    keys = [photo.storage_key, *all_variant_keys(photo_id), *edited_keys(photo)]
    session.delete(photo)
    session.commit()
    # After the commit, so a failed delete never loses a file that is still listed.
    for k in keys:
        storage.delete(k)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


def _get_or_404(session: Session, photo_id: uuid.UUID) -> Photo:
    photo = session.get(Photo, photo_id)
    if photo is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "photo not found")
    return photo


def _read_limited(file: UploadFile, max_bytes: int) -> bytes:
    """Reads the upload in chunks and stops as soon as it is too big."""
    chunks, total = [], 0
    while chunk := file.file.read(CHUNK):
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                413,
                f"file is larger than {settings.max_upload_mb} MB",
            )
        chunks.append(chunk)
    if total == 0:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "empty file")
    return b"".join(chunks)

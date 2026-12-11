"""Straightens a photo and saves its suggested crops. Used by the crop worker.

Files it writes, next to the original:
  edited/<photo id>/straight.jpg   the straightened photo (the original if nothing to fix)
  edited/<photo id>/crop-1.jpg ... the suggested 4:5 crops of it, best first
"""

import io
from datetime import UTC, datetime

import numpy as np
from PIL import Image, ImageOps
from sqlalchemy.orm import Session, object_session

from app.models import Photo, PhotoCrop
from app.services import exif  # noqa: F401  registers the HEIC opener for Pillow
from app.services.storage import Storage
from app.services.variants import edited_variant_keys

JPEG_QUALITY = 95  # these are the photos people will see, so keep detail


def straight_key(photo_id) -> str:
    return f"edited/{photo_id}/straight.jpg"


def crop_key(photo_id, rank: int) -> str:
    return f"edited/{photo_id}/crop-{rank}.jpg"


def edit_photo(session: Session, storage: Storage, photo: Photo, force: bool = False) -> Photo:
    """Straightens the photo and suggests crops, unless that's already done.
    force: do it again, replacing the earlier result."""
    # OpenCV is loaded here, not at import, so the API (which imports this module
    # to delete edited files) never needs it.
    from app.services.crop import suggest_crops
    from app.services.straighten import straighten

    if photo.edited_at is not None and not force:
        return photo

    with Image.open(io.BytesIO(storage.read(photo.storage_key))) as img:
        rgb = np.asarray(ImageOps.exif_transpose(img).convert("RGB"))

    # Keystone correction only for buildings: on a landscape or a person, converging
    # lines are part of the picture, not a mistake.
    straight, how = straighten(rgb, keystone=photo.category == "architecture", focal_35mm=photo.focal_35mm)
    candidates = suggest_crops(straight, photo.category)

    _remove_old_edits(storage, photo)
    storage.save(straight_key(photo.id), _jpeg(straight), "image/jpeg")
    for rank, c in enumerate(candidates, start=1):
        key = crop_key(photo.id, rank)
        storage.save(key, _jpeg(straight[c.y:c.y + c.h, c.x:c.x + c.w]), "image/jpeg")
        photo.crops.append(PhotoCrop(rank=rank, storage_key=key, x=c.x, y=c.y, w=c.w, h=c.h,
                                     score=c.score, scores=c.scores))

    photo.straight_key = straight_key(photo.id)
    photo.roll_deg, photo.pitch_deg = how.roll_deg, how.pitch_deg
    photo.edited_at = datetime.now(UTC)
    # Ready for me to look at. A new edit of a photo I already reviewed (force)
    # replaced the crop I chose, so it needs another look.
    if force or photo.status == "processing":
        photo.status = "review"
    session.commit()
    return photo


def needs_new_edit(old_category: str | None, new_category: str | None) -> bool:
    """Keystone correction depends on the category, so moving into or out of
    architecture changes the straightened photo."""
    return (old_category == "architecture") != (new_category == "architecture")


def edited_keys(photo: Photo) -> list[str]:
    """Every file the edits made, for deleting the photo."""
    keys = [straight_key(photo.id), *(c.storage_key for c in photo.crops)]
    return keys + edited_variant_keys(photo.id, [c.id for c in photo.crops])


def _remove_old_edits(storage: Storage, photo: Photo) -> None:
    for key in edited_keys(photo):
        storage.delete(key)
    photo.chosen_crop = None
    photo.crops.clear()
    photo.straight_key = None
    # Write the row removal now, so the new crops can reuse ranks 1, 2, 3.
    object_session(photo).flush()


def _jpeg(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=JPEG_QUALITY, optimize=True, progressive=True)
    return buf.getvalue()

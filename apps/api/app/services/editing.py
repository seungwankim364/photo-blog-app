"""Straightens a photo and saves its suggested crops. Two stages, two workers:

  straighten_photo  straighten worker  roll and keystone, by the straighten agent
                                       (or line detection when agents are off)
  compose_photo     compose worker     three 4:5 crops, by the compose agent
                                       (or the rule-based crop search)

Files they write, next to the original:
  edited/<photo id>/straight.jpg   the straightened photo (the original if nothing to fix)
  edited/<photo id>/crop-1.jpg ... the suggested 4:5 crops of it, best first

Whatever an agent decides, the pixels come from our own code working on the
original, so colors are never changed.
"""

import io
import logging
from datetime import UTC, datetime

import numpy as np
from PIL import Image, ImageOps
from sqlalchemy.orm import Session, object_session

from app.models import Photo, PhotoCrop
from app.services import exif  # noqa: F401  registers the HEIC opener for Pillow
from app.services.storage import Storage
from app.services.variants import edited_variant_keys

log = logging.getLogger("editing")

JPEG_QUALITY = 95  # these are the photos people will see, so keep detail


def straight_key(photo_id) -> str:
    return f"edited/{photo_id}/straight.jpg"


def crop_key(photo_id, rank: int) -> str:
    return f"edited/{photo_id}/crop-{rank}.jpg"


def straighten_photo(session: Session, storage: Storage, photo: Photo, force: bool = False, agent=None) -> bool:
    """Saves the straightened photo. Returns False when it was already done.
    force: do it again, which also removes the crops made from the old version."""
    # OpenCV is loaded here, not at import, so the API (which imports this module
    # to delete edited files) never needs it.
    from app.services.straighten import apply, estimate

    if photo.straight_key is not None and not force:
        return False

    rgb = _read(storage, photo.storage_key)
    # Keystone correction only for buildings: on a landscape or a person, converging
    # lines are part of the picture, not a mistake.
    keystone = photo.category == "architecture"
    guess = estimate(rgb, keystone=keystone, focal_35mm=photo.focal_35mm)
    roll, pitch, method, entry = guess.roll_deg, guess.pitch_deg, "rules", {"estimate": [guess.roll_deg, guess.pitch_deg]}
    if agent is not None:
        try:
            d = agent.decide(rgb, category=photo.category, keystone=keystone, focal_35mm=photo.focal_35mm, estimate=guess)
            roll, pitch, method = d.roll_deg, d.pitch_deg, d.method
            entry = {**d.log, "reason": d.reason}
        except Exception as e:  # Bedrock down or throttled: the photo still gets edited
            log.warning("photo %s: straighten agent failed, using line detection: %s", photo.id, e)
            entry["error"] = f"{type(e).__name__}: {e}"[:300]

    straight = apply(rgb, roll, pitch, photo.focal_35mm)
    _remove_old_edits(storage, photo)
    storage.save(straight_key(photo.id), _jpeg(straight), "image/jpeg")
    photo.straight_key = straight_key(photo.id)
    photo.roll_deg, photo.pitch_deg = roll, pitch
    photo.straighten_method = method
    photo.agent_log = {**(photo.agent_log or {}), "straighten": entry}
    photo.edited_at = None  # crops come next, from the compose stage
    session.commit()
    return True


def compose_photo(session: Session, storage: Storage, photo: Photo, force: bool = False, agent=None) -> bool:
    """Saves up to three 4:5 crops of the straightened photo and sends the photo to
    review. Returns False when it was already done."""
    from app.services.crop import score_boxes, suggest_crops

    if photo.edited_at is not None and not force:
        return False
    if photo.straight_key is None:
        straighten_photo(session, storage, photo)

    straight = _read(storage, photo.straight_key)
    entry: dict = {}
    picked: list[tuple[object, str | None, str]] = []  # (candidate, reason, method)
    if agent is not None:
        try:
            d = agent.decide(straight, category=photo.category)
            entry = d.log
            if d.crops:
                scored = score_boxes(straight, photo.category, [(c.x, c.y, c.w, c.h) for c in d.crops])
                picked = [(s, c.reason, "agent") for s, c in zip(scored, d.crops)]
        except Exception as e:
            log.warning("photo %s: compose agent failed, using the crop rules: %s", photo.id, e)
            entry = {"error": f"{type(e).__name__}: {e}"[:300]}
    if not picked:
        picked = [(c, None, "rules") for c in suggest_crops(straight, photo.category)]

    _remove_old_crops(storage, photo)
    for rank, (c, reason, method) in enumerate(picked, start=1):
        key = crop_key(photo.id, rank)
        storage.save(key, _jpeg(straight[c.y:c.y + c.h, c.x:c.x + c.w]), "image/jpeg")
        photo.crops.append(PhotoCrop(rank=rank, storage_key=key, x=c.x, y=c.y, w=c.w, h=c.h,
                                     score=c.score, scores=c.scores, reason=reason, method=method))

    if entry:
        photo.agent_log = {**(photo.agent_log or {}), "compose": entry}
    photo.edited_at = datetime.now(UTC)
    # Ready for me to look at. A new edit of a photo I already reviewed (force)
    # replaced the crop I chose, so it needs another look.
    if force or photo.status == "processing":
        photo.status = "review"
    session.commit()
    return True


def edit_photo(session: Session, storage: Storage, photo: Photo, force: bool = False,
               straighten_agent=None, compose_agent=None) -> Photo:
    """Both stages in one go (tests, and running by hand)."""
    straighten_photo(session, storage, photo, force=force, agent=straighten_agent)
    compose_photo(session, storage, photo, force=force, agent=compose_agent)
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
    _clear_crops(photo)
    photo.straight_key = None


def _remove_old_crops(storage: Storage, photo: Photo) -> None:
    for key in [c.storage_key for c in photo.crops] + edited_variant_keys(photo.id, [c.id for c in photo.crops]):
        storage.delete(key)
    _clear_crops(photo)


def _clear_crops(photo: Photo) -> None:
    photo.chosen_crop = None
    photo.crops.clear()
    # Write the row removal now, so the new crops can reuse ranks 1, 2, 3.
    object_session(photo).flush()


def _read(storage: Storage, key: str) -> np.ndarray:
    with Image.open(io.BytesIO(storage.read(key))) as img:
        return np.asarray(ImageOps.exif_transpose(img).convert("RGB"))


def _jpeg(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=JPEG_QUALITY, optimize=True, progressive=True)
    return buf.getvalue()

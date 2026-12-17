"""Straightens a photo and saves its suggested crops. Two stages, two workers:

  straighten_photo  straighten worker  roll and keystone, by the straighten agent
                                       (or line detection when agents are off)
  compose_photo     compose worker     three 4:5 crops, by the compose agent
                                       (or the rule-based crop search)

Files they write, next to the original:
  edited/<photo id>/straight.jpg   the straightened photo cut to a rectangle with no
                                   empty corners (shown for "no crop")
  edited/<photo id>/canvas.jpg     the whole warped photo, gray where empty
  edited/<photo id>/canvas-mask.png  white where the photo is on the canvas
  edited/<photo id>/crop-1.jpg ... the suggested crops of the canvas, best first

Crop boxes in photo_crops are in canvas pixels.

Whatever an agent decides, the pixels come from our own code working on the
original, so colors are never changed.
"""

import io
import logging
from datetime import UTC, datetime
from app.config import settings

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


def canvas_key(photo_id) -> str:
    return f"edited/{photo_id}/canvas.jpg"


def canvas_mask_key(photo_id) -> str:
    return f"edited/{photo_id}/canvas-mask.png"


def crop_key(photo_id, rank: int) -> str:
    return f"edited/{photo_id}/crop-{rank}.jpg"


def crop_fill_key(photo_id, rank: int) -> str:
    return f"edited/{photo_id}/crop-{rank}-fill.png"


def straighten_photo(session: Session, storage: Storage, photo: Photo, force: bool = False, agent=None) -> bool:
    """Saves the straightened photo. Returns False when it was already done.
    force: do it again, which also removes the crops made from the old version."""
    # OpenCV is loaded here, not at import, so the API (which imports this module
    # to delete edited files) never needs it.
    from app.services.straighten import estimate, inner_rect, warp_full

    if photo.straight_key is not None and not force:
        return False

    rgb = _read(storage, photo.storage_key)
    # Keystone correction only for buildings: on a landscape or a person, converging
    # lines are part of the picture, not a mistake.
    keystone = True  # pitch and yaw for anything that stands upright: trees and train aisles too
    guess = estimate(rgb, keystone=keystone, focal_35mm=photo.focal_35mm)
    roll, pitch, yaw, method = guess.roll_deg, guess.pitch_deg, guess.yaw_deg, "rules"
    entry = {"estimate": [guess.roll_deg, guess.pitch_deg, guess.yaw_deg], "fit_lines": list(guess.fit_lines)}
    if agent is not None:
        try:
            d = agent.decide(rgb, category=photo.category, keystone=keystone, focal_35mm=photo.focal_35mm, estimate=guess)
            roll, pitch, yaw, method = d.roll_deg, d.pitch_deg, d.yaw_deg, d.method
            entry = {**d.log, "reason": d.reason}
        except Exception as e:  # Bedrock down or throttled: the photo still gets edited
            log.warning("photo %s: straighten agent failed, using line detection: %s", photo.id, e)
            entry["error"] = f"{type(e).__name__}: {e}"[:300]

    canvas, mask = warp_full(rgb, roll, pitch, photo.focal_35mm, yaw)
    x0, y0, x1, y1 = inner_rect(mask)
    _remove_old_edits(storage, photo)
    storage.save(canvas_key(photo.id), _jpeg(canvas), "image/jpeg")
    storage.save(canvas_mask_key(photo.id), _png(mask), "image/png")
    storage.save(straight_key(photo.id), _jpeg(canvas[y0:y1, x0:x1]), "image/jpeg")
    photo.straight_key = straight_key(photo.id)
    photo.roll_deg, photo.pitch_deg, photo.yaw_deg = roll, pitch, yaw
    photo.straighten_method = method
    photo.agent_log = {**(photo.agent_log or {}), "straighten": entry}
    photo.edited_at = None  # crops come next, from the compose stage
    session.commit()
    return True


def compose_photo(session: Session, storage: Storage, photo: Photo, force: bool = False, agent=None,
                  filler=None) -> bool:
    """Saves up to three crops of the straightened canvas and sends the photo to
    review. Returns False when it was already done. filler: Stability AI fill for
    crops the agent let run into empty canvas or marked to erase."""
    from app.services.crop import score_boxes, suggest_crops
    from app.services.straighten import inner_rect

    if photo.edited_at is not None and not force:
        return False
    if photo.straight_key is None:
        straighten_photo(session, storage, photo)

    if storage.exists(canvas_key(photo.id)):
        canvas = _read(storage, canvas_key(photo.id))
        mask = _read_gray(storage, canvas_mask_key(photo.id))
    else:  # straightened before canvases existed: the straight photo is the whole canvas
        canvas = _read(storage, photo.straight_key)
        mask = np.full(canvas.shape[:2], 255, np.uint8)
    entry: dict = {}
    picked: list[tuple[object, str | None, str, object]] = []  # (candidate, reason, method, agent's choice)
    if agent is not None:
        try:
            d = agent.decide(canvas, category=photo.category, mask=mask)
            entry = {**d.log, "crops": [{"ratio": c.ratio, "edges": c.edges, "reason": c.reason} for c in d.crops]}
            if d.crops:
                scored = score_boxes(canvas, photo.category, [_on_canvas(canvas, c) for c in d.crops])
                for s, c in zip(scored, d.crops):
                    s.x, s.y, s.w, s.h = c.x, c.y, c.w, c.h  # the score is for the part on the canvas
                    picked.append((s, c.reason, "agent", c))
        except Exception as e:
            log.warning("photo %s: compose agent failed, using the crop rules: %s", photo.id, e)
            entry = {"error": f"{type(e).__name__}: {e}"[:300]}
    if not picked:
        # The rules crop inside the rectangle with no empty corners, then the boxes
        # are moved to canvas pixels like the agent's.
        x0, y0, x1, y1 = inner_rect(mask)
        for c in suggest_crops(canvas[y0:y1, x0:x1], photo.category, keep=settings.compose_max_crops):
            c.x, c.y = c.x + x0, c.y + y0
            picked.append((c, None, "rules", None))

    _remove_old_crops(storage, photo)
    fills = []
    rank = 0
    for c, reason, method, choice in picked:
        cut = _cut(canvas, mask, c, choice, filler, photo.id, fills)
        if cut is None:
            continue
        rgb, box, made = cut
        rank += 1
        key = crop_key(photo.id, rank)
        storage.save(key, _jpeg(rgb), "image/jpeg")
        fill_key = None
        if made is not None:
            fill_key = crop_fill_key(photo.id, rank)
            storage.save(fill_key, _png(made), "image/png")
        x, y, w, h = box
        photo.crops.append(PhotoCrop(rank=rank, storage_key=key, x=x, y=y, w=w, h=h, score=c.score, scores=c.scores,
                                     reason=reason, method=method, fill_key=fill_key,
                                     fill_share=round(float((made > 0).mean()), 4) if made is not None else 0))
    if fills:
        entry["fill"] = fills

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
               straighten_agent=None, compose_agent=None, filler=None) -> Photo:
    """Both stages in one go (tests, and running by hand)."""
    straighten_photo(session, storage, photo, force=force, agent=straighten_agent)
    compose_photo(session, storage, photo, force=force, agent=compose_agent, filler=filler)
    return photo


def needs_new_edit(old_category: str | None, new_category: str | None) -> bool:
    """The agents see the category and the style differs most between architecture
    and the rest, so moving into or out of architecture edits the photo again."""
    return (old_category == "architecture") != (new_category == "architecture")


def edited_keys(photo: Photo) -> list[str]:
    """Every file the edits made, for deleting the photo."""
    keys = [straight_key(photo.id), canvas_key(photo.id), canvas_mask_key(photo.id), *(c.storage_key for c in photo.crops),
            *(c.fill_key for c in photo.crops if c.fill_key)]
    return keys + edited_variant_keys(photo.id, [c.id for c in photo.crops])


def _remove_old_edits(storage: Storage, photo: Photo) -> None:
    for key in edited_keys(photo):
        storage.delete(key)
    _clear_crops(photo)
    photo.straight_key = None


def _cut(canvas, mask, c, choice, filler, photo_id, fills: list):
    """A crop's pixels: (rgb, box, fill mask or None), or None to drop it. A crop
    that needs generated pixels goes through the filler. Without one, or when the
    fill fails, it is shrunk about its center until it is all photo."""
    from app.agents.compose_agent import MIN_VALID, _pull_inside
    from app.services.fill import FillError, fill_share

    box = (c.x, c.y, c.w, c.h)
    needs = choice is not None and (fill_share(mask, box) > 1 - MIN_VALID or choice.erase)
    if needs and filler is not None:
        try:
            filled = filler.fill(canvas, mask, box, prompt=choice.fill_prompt,
                                 erase=[e[:4] for e in choice.erase])
            fills.append({"crop": len(fills) + 1, "share": round(filled.fraction, 4), "erased": filled.erased,
                          "outpainted": filled.outpainted, "prompt": choice.fill_prompt})
            return filled.rgb, box, filled.mask
        except FillError as e:
            log.warning("photo %s: fill failed, shrinking the crop instead: %s", photo_id, e)
            fills.append({"error": str(e)[:1000]})
    if fill_share(mask, box) > 1 - MIN_VALID:
        box = _pull_inside(mask, box, 1 - MIN_VALID, most=0.6)
        if box is None:
            return None
    x, y, w, h = box
    return canvas[y:y + h, x:x + w], box, None


def _on_canvas(canvas, c) -> tuple[int, int, int, int]:
    """The part of a crop that is on the canvas, for scoring."""
    h, w = canvas.shape[:2]
    x0, y0 = max(c.x, 0), max(c.y, 0)
    return x0, y0, max(1, min(c.x + c.w, w) - x0), max(1, min(c.y + c.h, h) - y0)


def _remove_old_crops(storage: Storage, photo: Photo) -> None:
    fill_keys = [c.fill_key for c in photo.crops if c.fill_key]
    for key in [c.storage_key for c in photo.crops] + fill_keys + edited_variant_keys(photo.id, [c.id for c in photo.crops]):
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


def _read_gray(storage: Storage, key: str) -> np.ndarray:
    with Image.open(io.BytesIO(storage.read(key))) as img:
        return np.asarray(img.convert("L"))


def _png(gray: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(gray).save(buf, "PNG")
    return buf.getvalue()


def _jpeg(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=JPEG_QUALITY, optimize=True, progressive=True)
    return buf.getvalue()

"""My review of a photo: approve it (with a category and a crop) or reject it.

Each decision is saved as a Review row with what the workers had suggested, so it
can be learned from later. Approving also makes the category one of my labels,
which the analyze worker's k-NN uses right away.
"""

import uuid
from datetime import UTC, datetime

from sqlalchemy.orm import Session

from app.models import Photo, Review


class ReviewError(ValueError):
    """A request that can't be applied to this photo (422)."""


def approve(session: Session, photo: Photo, category: str | None, crop_id: uuid.UUID | None) -> Review:
    category = category or photo.category
    if category is None:
        raise ReviewError("pick a category first: this photo hasn't been classified yet")
    crop = None
    if crop_id is not None:
        crop = next((c for c in photo.crops if c.id == crop_id), None)
        if crop is None:
            raise ReviewError("that crop isn't one of this photo's suggestions")

    review = _record(photo, "approved", category=category, crop=crop)
    # Approving confirms the category, so it counts as mine, the same as setting it by hand.
    photo.category = category
    photo.category_source = "me"
    photo.chosen_crop = crop
    photo.status = "published"
    photo.reviewed_at = review.created_at
    session.add(review)
    session.commit()
    return review


def reject(session: Session, photo: Photo, note: str | None = None) -> Review:
    review = _record(photo, "rejected", category=photo.category, crop=None, note=note)
    photo.chosen_crop = None
    photo.status = "rejected"
    photo.reviewed_at = review.created_at
    session.add(review)
    session.commit()
    return review


def _record(photo: Photo, decision: str, category, crop, note: str | None = None) -> Review:
    # The model's last guess, even if I changed the category before approving.
    guessed = photo.model_category is not None
    return Review(
        photo_id=photo.id,
        decision=decision,
        suggested_category=photo.model_category,
        suggested_method=photo.category_method if guessed else None,
        suggested_confidence=photo.category_confidence if guessed else None,
        category=category,
        roll_deg=photo.roll_deg,
        pitch_deg=photo.pitch_deg,
        yaw_deg=photo.yaw_deg,
        crop_rank=crop.rank if crop else None,
        crop_box={"x": crop.x, "y": crop.y, "w": crop.w, "h": crop.h} if crop else None,
        suggestions=[
            {"rank": c.rank, "x": c.x, "y": c.y, "w": c.w, "h": c.h, "score": float(c.score), "scores": c.scores,
             "method": c.method, "reason": c.reason}
            for c in photo.crops
        ],
        note=note,
        created_at=datetime.now(UTC),
    )

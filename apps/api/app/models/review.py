import uuid
from datetime import datetime
from decimal import Decimal

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, Integer, Numeric, Text, func, text
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base


class Review(Base):
    """One approve or reject of mine, with what the workers had suggested at that
    moment. This is the training data: later edits or deletes of crops don't change
    it, so it still says which suggestion I took and why it scored the way it did."""

    __tablename__ = "reviews"
    __table_args__ = (
        CheckConstraint("decision IN ('approved', 'rejected')", name="ck_reviews_decision"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )
    photo_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("photos.id", ondelete="CASCADE"), index=True)
    decision: Mapped[str] = mapped_column(Text)

    # What the analyze worker said, and what I said.
    suggested_category: Mapped[str | None] = mapped_column(Text)
    suggested_method: Mapped[str | None] = mapped_column(Text)
    suggested_confidence: Mapped[Decimal | None] = mapped_column(Numeric(4, 3))
    category: Mapped[str | None] = mapped_column(Text)

    # What the crop worker did, and which crop I took (rank 1 to 3, none = uncropped).
    roll_deg: Mapped[Decimal | None] = mapped_column(Numeric(5, 2))
    pitch_deg: Mapped[Decimal | None] = mapped_column(Numeric(5, 2))
    yaw_deg: Mapped[Decimal | None] = mapped_column(Numeric(5, 2))
    crop_rank: Mapped[int | None] = mapped_column(Integer)
    crop_box: Mapped[dict | None] = mapped_column(JSONB)  # {"x", "y", "w", "h"} in the straightened photo
    # Every suggestion with its scores, so "picked #2 over #1" can be learned from.
    suggestions: Mapped[list] = mapped_column(JSONB, server_default=text("'[]'::jsonb"))

    note: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

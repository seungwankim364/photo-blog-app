import uuid
from datetime import datetime
from decimal import Decimal

from pgvector.sqlalchemy import Vector
from sqlalchemy import BigInteger, CheckConstraint, DateTime, ForeignKey, Index, Integer, Numeric, Text, UniqueConstraint, func, text
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base

# CLIP ViT-B/32 produces 512-dimensional embeddings.
# Changing the model later means a migration that changes this size.
EMBEDDING_DIM = 512

CATEGORIES = ("architecture", "nature", "art", "daily")

# processing: uploaded, the workers aren't done yet
# review:     straightened and cropped, waiting for me
# published:  approved, shown in the gallery and the post editor
# rejected:   not for the blog. Kept, because a "no" is training data too
STATUSES = ("processing", "review", "published", "rejected")


class Photo(Base):
    __tablename__ = "photos"
    __table_args__ = (
        CheckConstraint(
            "category IS NULL OR category IN ('architecture', 'nature', 'art', 'daily')",
            name="ck_photos_category",
        ),
        CheckConstraint(
            "category_source IS NULL OR category_source IN ('model', 'me')",
            name="ck_photos_category_source",
        ),
        CheckConstraint(
            "status IN ('processing', 'review', 'published', 'rejected')",
            name="ck_photos_status",
        ),
        # Nearest-neighbour search by cosine distance (k-NN on my labels).
        Index(
            "ix_photos_embedding",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )

    # Where the original file lives: a local path now, an S3 key later.
    storage_key: Mapped[str] = mapped_column(Text, unique=True)
    original_filename: Mapped[str] = mapped_column(Text)
    content_type: Mapped[str] = mapped_column(Text)
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    width: Mapped[int | None] = mapped_column(Integer)
    height: Mapped[int | None] = mapped_column(Integer)

    # EXIF fields shown on the blog. Read once from the original at upload.
    taken_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)
    camera_make: Mapped[str | None] = mapped_column(Text)
    camera_model: Mapped[str | None] = mapped_column(Text)
    lens_model: Mapped[str | None] = mapped_column(Text)
    focal_length_mm: Mapped[Decimal | None] = mapped_column(Numeric(6, 2))
    focal_35mm: Mapped[int | None] = mapped_column(Integer)
    aperture: Mapped[Decimal | None] = mapped_column(Numeric(4, 2))
    shutter: Mapped[str | None] = mapped_column(Text)  # stored as shown, e.g. "1/125"
    iso: Mapped[int | None] = mapped_column(Integer)

    # Every EXIF tag, so new fields can be shown later without re-reading files.
    exif_raw: Mapped[dict] = mapped_column(JSONB, server_default=text("'{}'::jsonb"))

    # CLIP embedding, filled in by the analyze worker.
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBEDDING_DIM))

    # architecture, nature, art or daily. "model" when the analyze worker guessed it,
    # "me" when I set it by hand. My own labels are the examples k-NN learns from,
    # and the worker never overwrites them.
    category: Mapped[str | None] = mapped_column(Text, index=True)
    category_source: Mapped[str | None] = mapped_column(Text)
    category_confidence: Mapped[Decimal | None] = mapped_column(Numeric(4, 3))
    category_method: Mapped[str | None] = mapped_column(Text)  # "knn", "zero_shot" or "llm"
    # The analyze worker's last guess, kept when I change the category, so a review
    # can record "the model said X, I said Y". Confidence and method above belong to it.
    model_category: Mapped[str | None] = mapped_column(Text)

    # Filled in by the crop worker: the straightened photo and how it was corrected.
    straight_key: Mapped[str | None] = mapped_column(Text)
    roll_deg: Mapped[Decimal | None] = mapped_column(Numeric(5, 2))
    pitch_deg: Mapped[Decimal | None] = mapped_column(Numeric(5, 2))
    yaw_deg: Mapped[Decimal | None] = mapped_column(Numeric(5, 2))  # turned towards a facade shot from the side
    edited_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    crops: Mapped[list["PhotoCrop"]] = relationship(
        back_populates="photo",
        foreign_keys="PhotoCrop.photo_id",
        order_by="PhotoCrop.rank",
        cascade="all, delete-orphan",
        lazy="selectin",
    )

    # Set by my review. The chosen crop is what the blog shows; none means the
    # straightened photo uncropped. A new edit removes the crops, so this goes back
    # to empty and the photo back to review.
    status: Mapped[str] = mapped_column(Text, default="processing", server_default=text("'processing'"), index=True)
    chosen_crop_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("photo_crops.id", ondelete="SET NULL", use_alter=True, name="fk_photos_chosen_crop_id")
    )
    chosen_crop: Mapped["PhotoCrop | None"] = relationship(
        foreign_keys=[chosen_crop_id], post_update=True, lazy="selectin"
    )
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    # Who decided the straightening: "agent" (Bedrock) or "rules" (line detection).
    straighten_method: Mapped[str | None] = mapped_column(Text)
    # What each agent did for this photo: model, tool calls, tokens, reasons.
    # {"classify": {...}, "straighten": {...}, "compose": {...}}
    agent_log: Mapped[dict] = mapped_column(JSONB, default=dict, server_default=text("'{}'::jsonb"))

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class PhotoCrop(Base):
    """A suggested crop of the straightened canvas, best first (rank 1), in the ratio
    the compose step chose."""

    __tablename__ = "photo_crops"
    __table_args__ = (UniqueConstraint("photo_id", "rank", name="uq_photo_crops_rank"),)

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )
    photo_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("photos.id", ondelete="CASCADE"), index=True)
    rank: Mapped[int] = mapped_column(Integer)
    storage_key: Mapped[str] = mapped_column(Text)
    # Position in the straightened photo, in pixels.
    x: Mapped[int] = mapped_column(Integer)
    y: Mapped[int] = mapped_column(Integer)
    w: Mapped[int] = mapped_column(Integer)
    h: Mapped[int] = mapped_column(Integer)
    score: Mapped[Decimal] = mapped_column(Numeric(6, 4))
    # Each rule's score (symmetry, center, fill, framing, size), to see why it was picked.
    scores: Mapped[dict] = mapped_column(JSONB, server_default=text("'{}'::jsonb"))
    # Why this crop, in one sentence (from the compose agent), and who picked it.
    reason: Mapped[str | None] = mapped_column(Text)
    method: Mapped[str] = mapped_column(Text, default="rules", server_default=text("'rules'"))
    # Share of the crop that was generated (empty canvas filled, margin outpainted,
    # distractions erased), and the mask of those pixels (white = generated).
    fill_share: Mapped[Decimal] = mapped_column(Numeric(5, 4), default=0, server_default=text("0"))
    fill_key: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    photo: Mapped[Photo] = relationship(back_populates="crops", foreign_keys=[photo_id])

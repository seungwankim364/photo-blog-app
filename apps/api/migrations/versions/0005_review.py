"""Review: photo status, chosen crop, and my decisions as training data

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-03
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Photos uploaded before review existed are already on the blog: published.
    # New photos start in processing.
    op.add_column("photos", sa.Column("status", sa.Text(), nullable=False, server_default="published"))
    op.alter_column("photos", "status", server_default=sa.text("'processing'"))
    op.create_check_constraint(
        "ck_photos_status", "photos", "status IN ('processing', 'review', 'published', 'rejected')"
    )
    op.create_index("ix_photos_status", "photos", ["status"])

    op.add_column("photos", sa.Column("chosen_crop_id", postgresql.UUID(as_uuid=True)))
    op.create_foreign_key(
        "fk_photos_chosen_crop_id", "photos", "photo_crops", ["chosen_crop_id"], ["id"], ondelete="SET NULL"
    )
    op.add_column("photos", sa.Column("reviewed_at", sa.DateTime(timezone=True)))

    # The model's guess, kept apart from the category I may change.
    op.add_column("photos", sa.Column("model_category", sa.Text()))
    op.execute("UPDATE photos SET model_category = category WHERE category_source = 'model'")

    op.create_table(
        "reviews",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("photo_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("photos.id", ondelete="CASCADE"), nullable=False),
        sa.Column("decision", sa.Text(), nullable=False),
        sa.Column("suggested_category", sa.Text()),
        sa.Column("suggested_method", sa.Text()),
        sa.Column("suggested_confidence", sa.Numeric(4, 3)),
        sa.Column("category", sa.Text()),
        sa.Column("roll_deg", sa.Numeric(5, 2)),
        sa.Column("pitch_deg", sa.Numeric(5, 2)),
        sa.Column("crop_rank", sa.Integer()),
        sa.Column("crop_box", postgresql.JSONB()),
        sa.Column("suggestions", postgresql.JSONB(), nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("note", sa.Text()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint("decision IN ('approved', 'rejected')", name="ck_reviews_decision"),
    )
    op.create_index("ix_reviews_photo_id", "reviews", ["photo_id"])


def downgrade() -> None:
    op.drop_index("ix_reviews_photo_id", table_name="reviews")
    op.drop_table("reviews")
    op.drop_column("photos", "model_category")
    op.drop_column("photos", "reviewed_at")
    op.drop_constraint("fk_photos_chosen_crop_id", "photos", type_="foreignkey")
    op.drop_column("photos", "chosen_crop_id")
    op.drop_index("ix_photos_status", table_name="photos")
    op.drop_constraint("ck_photos_status", "photos", type_="check")
    op.drop_column("photos", "status")

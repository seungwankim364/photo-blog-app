"""Straightened photo and suggested crops from the crop worker

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-03
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("photos", sa.Column("straight_key", sa.Text()))
    op.add_column("photos", sa.Column("roll_deg", sa.Numeric(5, 2)))
    op.add_column("photos", sa.Column("pitch_deg", sa.Numeric(5, 2)))
    op.add_column("photos", sa.Column("edited_at", sa.DateTime(timezone=True)))

    op.create_table(
        "photo_crops",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("photo_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("photos.id", ondelete="CASCADE"), nullable=False),
        sa.Column("rank", sa.Integer(), nullable=False),
        sa.Column("storage_key", sa.Text(), nullable=False),
        sa.Column("x", sa.Integer(), nullable=False),
        sa.Column("y", sa.Integer(), nullable=False),
        sa.Column("w", sa.Integer(), nullable=False),
        sa.Column("h", sa.Integer(), nullable=False),
        sa.Column("score", sa.Numeric(6, 4), nullable=False),
        sa.Column("scores", postgresql.JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("photo_id", "rank", name="uq_photo_crops_rank"),
    )
    op.create_index("ix_photo_crops_photo_id", "photo_crops", ["photo_id"])


def downgrade() -> None:
    op.drop_index("ix_photo_crops_photo_id", table_name="photo_crops")
    op.drop_table("photo_crops")
    op.drop_column("photos", "edited_at")
    op.drop_column("photos", "pitch_deg")
    op.drop_column("photos", "roll_deg")
    op.drop_column("photos", "straight_key")

"""Generated parts of crops: how much of each crop was filled or erased, and its mask

Revision ID: 0008
Revises: 0007
Create Date: 2026-12-16
"""
import sqlalchemy as sa
from alembic import op

revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("photo_crops", sa.Column("fill_share", sa.Numeric(5, 4), server_default=sa.text("0"), nullable=False))
    op.add_column("photo_crops", sa.Column("fill_key", sa.Text()))


def downgrade() -> None:
    op.drop_column("photo_crops", "fill_key")
    op.drop_column("photo_crops", "fill_share")

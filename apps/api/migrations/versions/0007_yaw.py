"""Yaw: the third straightening angle, for facades shot from the side

Revision ID: 0007
Revises: 0006
Create Date: 2026-12-16
"""
import sqlalchemy as sa
from alembic import op

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("photos", sa.Column("yaw_deg", sa.Numeric(5, 2)))
    op.add_column("reviews", sa.Column("yaw_deg", sa.Numeric(5, 2)))


def downgrade() -> None:
    op.drop_column("reviews", "yaw_deg")
    op.drop_column("photos", "yaw_deg")

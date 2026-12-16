"""Agents: crop reasons, who decided each edit, and what the agents did

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-11
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("photos", sa.Column("straighten_method", sa.Text()))
    op.add_column("photos", sa.Column("agent_log", postgresql.JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")))
    op.add_column("photo_crops", sa.Column("reason", sa.Text()))
    # Crops made before this migration came from the rules.
    op.add_column("photo_crops", sa.Column("method", sa.Text(), nullable=False, server_default=sa.text("'rules'")))
    op.execute("UPDATE photos SET straighten_method = 'rules' WHERE straight_key IS NOT NULL")


def downgrade() -> None:
    op.drop_column("photo_crops", "method")
    op.drop_column("photo_crops", "reason")
    op.drop_column("photos", "agent_log")
    op.drop_column("photos", "straighten_method")

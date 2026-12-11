"""Photo category from the analyze worker or from me

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-03
"""
import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("photos", sa.Column("category", sa.Text()))
    op.add_column("photos", sa.Column("category_source", sa.Text()))
    op.add_column("photos", sa.Column("category_confidence", sa.Numeric(4, 3)))
    op.add_column("photos", sa.Column("category_method", sa.Text()))
    op.create_check_constraint(
        "ck_photos_category",
        "photos",
        "category IS NULL OR category IN ('architecture', 'nature', 'art', 'daily')",
    )
    op.create_check_constraint(
        "ck_photos_category_source", "photos", "category_source IS NULL OR category_source IN ('model', 'me')"
    )
    op.create_index("ix_photos_category", "photos", ["category"])
    # Nearest-neighbour search on embeddings by cosine distance. HNSW works well
    # from the first row, unlike IVFFlat, which needs data before it's built.
    op.execute(
        "CREATE INDEX ix_photos_embedding ON photos USING hnsw (embedding vector_cosine_ops)"
    )


def downgrade() -> None:
    op.drop_index("ix_photos_embedding", table_name="photos")
    op.drop_index("ix_photos_category", table_name="photos")
    op.drop_constraint("ck_photos_category_source", "photos")
    op.drop_constraint("ck_photos_category", "photos")
    op.drop_column("photos", "category_method")
    op.drop_column("photos", "category_confidence")
    op.drop_column("photos", "category_source")
    op.drop_column("photos", "category")

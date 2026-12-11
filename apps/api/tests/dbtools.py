"""Shared helpers for tests that need the database."""

import contextlib
from collections.abc import Iterator

import pytest
from sqlalchemy import text, update
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.db import engine
from app.models import Photo
from app.services.ingest import new_original_key


def database_ready(table: str = "photos", column: str | None = None) -> bool:
    try:
        with engine.connect() as conn:
            conn.execute(text(f"SELECT {column or 1} FROM {table} LIMIT 1"))
        return True
    except SQLAlchemyError:
        return False


def needs_db(column: str | None = None, migration: str = ""):
    return pytest.mark.skipif(
        not database_ready(column=column),
        reason=f"needs Postgres with migrations applied {migration}".strip(),
    )


def make_photo(session, **fields) -> Photo:
    """A photo row without a file, for tests that only need the database."""
    defaults = dict(
        storage_key=new_original_key(".jpg"), original_filename="t.jpg", content_type="image/jpeg", size_bytes=1
    )
    photo = Photo(**{**defaults, **fields})
    session.add(photo)
    session.commit()
    return photo


@contextlib.contextmanager
def rolled_back_session(hide_my_labels: bool = False) -> Iterator[Session]:
    """A session whose changes, commits included, are all undone at the end.
    Tests use the dev database, so this keeps my real photos and labels untouched.
    hide_my_labels: act as if I had labeled nothing yet (k-NN counts all labels)."""
    conn = engine.connect()
    outer = conn.begin()
    # commit() inside the test only closes a savepoint; the outer transaction is rolled back.
    session = Session(bind=conn, join_transaction_mode="create_savepoint", expire_on_commit=False)
    if hide_my_labels:
        session.execute(update(Photo).where(Photo.category_source == "me").values(category_source=None))
    try:
        yield session
    finally:
        session.close()
        outer.rollback()
        conn.close()

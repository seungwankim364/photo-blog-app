"""Zero-shot before there are labels, k-NN on my labels after."""

import pytest

from app.services import classify as classify_module
from app.services.classify import classify
from tests.dbtools import make_photo, needs_db, rolled_back_session
from tests.fakes import FakeEmbedder

pytestmark = needs_db(column="category", migration="(0003)")


@pytest.fixture
def session():
    # k-NN counts every labeled photo, so each test starts as if I had labeled none.
    # Everything is rolled back afterwards, my real labels included.
    with rolled_back_session(hide_my_labels=True) as s:
        yield s


@pytest.fixture
def embedder():
    classify_module._category_text_vectors.cache_clear()
    return FakeEmbedder()


def labeled(session, category, axis, n, seed):
    for i in range(n):
        make_photo(session, category=category, category_source="me",
                   embedding=FakeEmbedder.axis(axis, 0.2, seed + i).tolist())


def test_zero_shot_without_labels(session, embedder):
    photo = make_photo(session)
    category, confidence, method = classify(session, photo, FakeEmbedder.axis(1), embedder)
    assert (category, method) == ("nature", "zero_shot")
    assert confidence > 0.9


def test_knn_takes_over_with_enough_labels(session, embedder, monkeypatch):
    monkeypatch.setattr("app.services.classify.settings.knn_min_examples", 8)
    # My taste: photos along axis 5 are "art", along axis 6 are "daily".
    labeled(session, "art", 5, 5, 10)
    labeled(session, "daily", 6, 5, 20)
    photo = make_photo(session)

    category, confidence, method = classify(session, photo, FakeEmbedder.axis(5, 0.2, 99), embedder)
    assert (category, method) == ("art", "knn")
    assert confidence > 0.5


def test_too_few_labels_stays_zero_shot(session, embedder, monkeypatch):
    monkeypatch.setattr("app.services.classify.settings.knn_min_examples", 8)
    labeled(session, "art", 5, 3, 30)
    labeled(session, "daily", 6, 3, 40)
    photo = make_photo(session)
    assert classify(session, photo, FakeEmbedder.axis(0), embedder)[2] == "zero_shot"


def test_one_category_of_labels_stays_zero_shot(session, embedder, monkeypatch):
    monkeypatch.setattr("app.services.classify.settings.knn_min_examples", 4)
    labeled(session, "art", 5, 6, 50)  # nothing to choose between yet
    photo = make_photo(session)
    assert classify(session, photo, FakeEmbedder.axis(0), embedder)[2] == "zero_shot"

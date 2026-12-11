"""Picks a category for a photo: architecture, nature, art or daily.

Two ways, chosen automatically:
- k-NN on my labels: find the photos I labeled myself whose embeddings are
  closest to this one, and let them vote (closer photos count more). This is how
  the classifier learns my taste. Used once there are enough labels
  (KNN_MIN_EXAMPLES, from at least two categories)
- zero-shot: before that, compare the photo with a few sentences per category
  ("architecture photography", "a landscape" ...). Works from the first photo
"""

from functools import lru_cache

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.models import Photo
from app.models.photo import CATEGORIES
from app.services.embedder import Embedder

PROMPTS: dict[str, list[str]] = {
    "architecture": [
        "architecture photography",
        "a photo of a building facade",
        "a photo of a modern building",
        "a photo of an interior space with strong lines",
        "a photo of a staircase",
    ],
    "nature": [
        "a landscape photo",
        "a photo of mountains",
        "a photo of the sea",
        "a photo of trees and plants",
        "a photo of the sky and clouds",
    ],
    "art": [
        "a photo of an artwork in a gallery",
        "a photo of a painting",
        "a photo of a sculpture",
        "a photo of street art",
        "an abstract art photo",
    ],
    "daily": [
        "a casual everyday snapshot",
        "a photo of food",
        "a photo of friends",
        "a street scene with people",
        "a photo of a cafe",
    ],
}


def classify(session: Session, photo: Photo, vector: np.ndarray, embedder: Embedder) -> tuple[str, float, str]:
    """Returns (category, confidence 0..1, method)."""
    votes = _knn_votes(session, photo, vector)
    if votes is not None:
        return _pick(votes) + ("knn",)
    return _pick(_zero_shot_scores(vector, embedder)) + ("zero_shot",)


def _knn_votes(session: Session, photo: Photo, vector: np.ndarray) -> dict[str, float] | None:
    distance = Photo.embedding.cosine_distance(vector.tolist())
    labeled = select(Photo.category).where(
        Photo.category_source == "me", Photo.embedding.isnot(None), Photo.id != photo.id
    )
    labels = session.scalars(labeled).all()
    if len(labels) < settings.knn_min_examples or len(set(labels)) < 2:
        return None

    rows = session.execute(
        select(Photo.category, distance).where(
            Photo.category_source == "me", Photo.embedding.isnot(None), Photo.id != photo.id
        ).order_by(distance).limit(settings.knn_k)
    ).all()
    votes: dict[str, float] = {}
    for category, dist in rows:
        # cosine distance is 0 (same) to 2 (opposite): closer neighbours weigh more
        votes[category] = votes.get(category, 0.0) + max(0.0, 1.0 - float(dist))
    return votes


def _zero_shot_scores(vector: np.ndarray, embedder: Embedder) -> dict[str, float]:
    sims = _category_text_vectors(embedder) @ vector  # one similarity per category
    probs = np.exp(100.0 * (sims - sims.max()))  # CLIP's usual temperature, as a softmax
    probs /= probs.sum()
    return dict(zip(CATEGORIES, probs.tolist()))


@lru_cache
def _category_text_vectors(embedder: Embedder) -> np.ndarray:
    """One vector per category: the mean of its prompts, normalized. Cached per process."""
    rows = []
    for category in CATEGORIES:
        mean = embedder.embed_texts(PROMPTS[category]).mean(axis=0)
        rows.append(mean / np.linalg.norm(mean))
    return np.stack(rows)


def _pick(scores: dict[str, float]) -> tuple[str, float]:
    total = sum(scores.values()) or 1.0
    category = max(scores, key=scores.get)
    return category, round(scores[category] / total, 3)

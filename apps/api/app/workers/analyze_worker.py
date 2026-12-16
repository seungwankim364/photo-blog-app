"""The analyze worker: CLIP embedding and category for each new photo.

    pip install -e '.[ml]'          # torch and open_clip, once
    python -m app.workers.analyze_worker

Reads {"photo_id": ...} messages from the analyze queue. The first run downloads
the CLIP weights (~600 MB) and every start loads them (a few seconds, ~1 GB of
memory), which is why this stage runs as its own worker.

When CLIP is unsure (confidence below CLASSIFY_LLM_BELOW) and Bedrock is set up,
the classify agent (a small, fast model) looks at the photo and decides.

Idempotent: a photo that already has an embedding is not embedded again. A
category I set myself is never overwritten.
"""

import io
import logging
import time

from PIL import Image, ImageOps
from sqlalchemy.orm import Session

from app.agents import factory
from app.config import settings
from app.models import Photo
from app.services import queues
from app.services.classify import classify
from app.services.embedder import Embedder, get_embedder
from app.services import exif  # noqa: F401  registers the HEIC opener for Pillow
from app.services.storage import Storage
from app.workers.base import QueueWorker, run_worker

log = logging.getLogger("analyze_worker")


def analyze(session: Session, storage: Storage, embedder: Embedder, photo: Photo, agent=None) -> Photo:
    """Embeds and classifies one photo, unless that's already done."""
    import numpy as np

    started = time.monotonic()
    img = None
    if photo.embedding is None:
        img = _small(storage, photo)
        vector = embedder.embed_image(img)
        photo.embedding = vector.tolist()
    else:
        vector = np.asarray(photo.embedding, dtype=np.float32)

    if photo.category_source != "me":
        photo.category, photo.category_confidence, photo.category_method = classify(session, photo, vector, embedder)
        photo.category_source = "model"
        if agent is not None and float(photo.category_confidence or 0) < settings.classify_llm_below:
            _ask_agent(agent, img or _small(storage, photo), photo)
        photo.model_category = photo.category
    session.commit()
    log.info(
        "photo %s: %s (%s, %.0f%%) in %.0f ms",
        photo.id, photo.category, photo.category_method, float(photo.category_confidence or 0) * 100,
        (time.monotonic() - started) * 1000,
    )
    return photo


def _small(storage: Storage, photo: Photo) -> Image.Image:
    with Image.open(io.BytesIO(storage.read(photo.storage_key))) as img:
        img = ImageOps.exif_transpose(img)  # upright, as people see it
        img.thumbnail((1024, 1024))  # CLIP looks at 224 px anyway, so decode less
        return img.convert("RGB")


def _ask_agent(agent, img: Image.Image, photo: Photo) -> None:
    """CLIP wasn't sure: a small LLM looks at the photo. If it fails, CLIP's guess stays."""
    try:
        d = agent.decide(img, photo.category, float(photo.category_confidence or 0))
    except Exception as e:
        log.warning("photo %s: classify agent failed, keeping CLIP's guess: %s", photo.id, e)
        photo.agent_log = {**(photo.agent_log or {}), "classify": {"error": f"{type(e).__name__}: {e}"[:300]}}
        return
    if d is None:
        return
    photo.agent_log = {**(photo.agent_log or {}), "classify": {
        **d.log, "reason": d.reason, "clip": [photo.category, float(photo.category_confidence or 0)]}}
    photo.category, photo.category_confidence, photo.category_method = d.category, d.confidence, "llm"


class Worker(QueueWorker):
    name = "analyze_worker"

    def __init__(self, *args, embedder: Embedder | None = None, agent="default", **kwargs):
        super().__init__(*args, **kwargs)
        self.embedder = embedder or get_embedder()
        self.agent = factory.classify_agent() if agent == "default" else agent

    def queue_name(self) -> str:
        return settings.analyze_queue_name

    def handle(self, body: str, session: Session) -> None:
        photo = session.get(Photo, queues.read_photo_id(body))
        if photo is None:
            log.info("photo is gone, nothing to do")
            return
        analyze(session, self.storage, self.embedder, photo, agent=self.agent)
        queues.enqueue(settings.straighten_queue_name, photo.id)


if __name__ == "__main__":
    run_worker(Worker)

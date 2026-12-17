"""The compose worker: up to three crops of each straightened photo, then review.

    pip install -e '.[ml]'          # OpenCV, once
    python -m app.workers.compose_worker

Reads {"photo_id": ...} from the compose queue (filled by the straighten worker).
With BEDROCK_MODEL_ID set, the compose agent picks the crops around the subject
and says why. Without it, or when Bedrock fails, the rule-based crop search does.
With FILL_ENABLED=true, crops may have a little empty canvas filled or small
distractions erased by Stability AI (US regions); see app/services/fill.py.

Idempotent: a photo that already has crops is skipped unless {"force": true}.
"""

import json
import logging
import time

from sqlalchemy.orm import Session

from app.agents import factory
from app.config import settings
from app.models import Photo
from app.services import queues
from app.services.editing import compose_photo
from app.workers.base import QueueWorker, run_worker

log = logging.getLogger("compose_worker")


class Worker(QueueWorker):
    name = "compose_worker"

    def __init__(self, *args, agent="default", filler="default", **kwargs):
        super().__init__(*args, **kwargs)
        self.agent = factory.compose_agent() if agent == "default" else agent
        self.filler = factory.filler() if filler == "default" else filler

    def queue_name(self) -> str:
        return settings.compose_queue_name

    def handle(self, body: str, session: Session) -> None:
        photo = session.get(Photo, queues.read_photo_id(body))
        if photo is None:
            log.info("photo is gone, nothing to do")
            return
        force = bool(json.loads(body).get("force"))
        started = time.monotonic()
        if compose_photo(session, self.storage, photo, force=force, agent=self.agent, filler=self.filler):
            log.info("photo %s: %d crops by %s in %.0f ms", photo.id, len(photo.crops),
                     photo.crops[0].method if photo.crops else "-", (time.monotonic() - started) * 1000)


if __name__ == "__main__":
    run_worker(Worker)

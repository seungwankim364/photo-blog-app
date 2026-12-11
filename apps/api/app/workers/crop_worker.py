"""The crop worker: straightens each photo and suggests 4:5 crops.

    pip install -e '.[ml]'          # OpenCV (and the CLIP packages), once
    python -m app.workers.crop_worker

Reads {"photo_id": ...} messages from the crop queue, which the analyze worker
fills after picking a category (keystone correction is for architecture only).

Idempotent: a photo that already has edits is skipped. POST /photos/{id}/edit
sends it through again and replaces the earlier result.
"""

import json
import logging
import time

from sqlalchemy.orm import Session

from app.config import settings
from app.models import Photo
from app.services import queues
from app.services.editing import edit_photo
from app.workers.base import QueueWorker, run_worker

log = logging.getLogger("crop_worker")


class Worker(QueueWorker):
    name = "crop_worker"

    def queue_name(self) -> str:
        return settings.crop_queue_name

    def handle(self, body: str, session: Session) -> None:
        photo = session.get(Photo, queues.read_photo_id(body))
        if photo is None:
            log.info("photo is gone, nothing to do")
            return
        force = bool(json.loads(body).get("force"))
        started = time.monotonic()
        edit_photo(session, self.storage, photo, force=force)
        log.info(
            "photo %s: roll %s, pitch %s, %d crops in %.0f ms",
            photo.id, photo.roll_deg, photo.pitch_deg, len(photo.crops), (time.monotonic() - started) * 1000,
        )


if __name__ == "__main__":
    run_worker(Worker)

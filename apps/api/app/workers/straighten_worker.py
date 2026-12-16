"""The straighten worker: rotation and keystone for each photo.

    pip install -e '.[ml]'          # OpenCV, once
    python -m app.workers.straighten_worker

Reads {"photo_id": ...} from the straighten queue (filled by the analyze worker,
since keystone correction depends on the category), saves the straightened photo,
then passes the photo to the compose queue.

With BEDROCK_MODEL_ID set, the straighten agent decides the angles by trying them
on a preview and checking the result. Without it, or when Bedrock fails, line
detection decides.

Idempotent: a photo that's already straightened is passed on without redoing it.
{"force": true} (POST /photos/{id}/edit) does it again.
"""

import json
import logging
import time

from sqlalchemy.orm import Session

from app.agents import factory
from app.config import settings
from app.models import Photo
from app.services import queues
from app.services.editing import straighten_photo
from app.workers.base import QueueWorker, run_worker

log = logging.getLogger("straighten_worker")


class Worker(QueueWorker):
    name = "straighten_worker"

    def __init__(self, *args, agent="default", **kwargs):
        super().__init__(*args, **kwargs)
        self.agent = factory.straighten_agent() if agent == "default" else agent

    def queue_name(self) -> str:
        return settings.straighten_queue_name

    def handle(self, body: str, session: Session) -> None:
        photo = session.get(Photo, queues.read_photo_id(body))
        if photo is None:
            log.info("photo is gone, nothing to do")
            return
        force = bool(json.loads(body).get("force"))
        started = time.monotonic()
        if straighten_photo(session, self.storage, photo, force=force, agent=self.agent):
            entry = (photo.agent_log or {}).get("straighten", {})
            log.info("photo %s: roll %s, pitch %s by %s in %.0f ms (%s turns, %s tokens in) %s",
                     photo.id, photo.roll_deg, photo.pitch_deg, photo.straighten_method,
                     (time.monotonic() - started) * 1000, entry.get("turns", 0), entry.get("input_tokens", 0),
                     entry.get("reason", entry.get("error", "")))
        # The crops are made from this version, so a forced redo forces them too.
        queues.enqueue(settings.compose_queue_name, photo.id, **({"force": True} if force else {}))


if __name__ == "__main__":
    run_worker(Worker)

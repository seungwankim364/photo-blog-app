"""The upload worker: turns S3 upload events into photos.

    python -m app.workers.upload_worker

S3 puts a message in SQS for every new object under originals/. This worker
creates the photo for each new file (EXIF and all, the same code
POST /uploads/complete uses) and passes it on to the analyze stage.

Safe to run many copies, and safe when a message comes twice: SQS delivers
"at least once", and the API's /uploads/complete may have made the photo
already. Either way the existing photo is kept.
"""

import json
import logging
import time
import uuid
from urllib.parse import unquote_plus

from sqlalchemy.orm import Session

from app.config import settings
from app.services import queues
from app.services.ingest import IngestError, ingest, photo_id_from_key
from app.services.storage import Storage
from app.workers.base import QueueWorker, run_worker

log = logging.getLogger("upload_worker")


def handle_message(body: str, session: Session, storage: Storage) -> list[uuid.UUID]:
    """Handles one S3 event message. Returns the photos it made or found. Raises
    when the message should be retried later."""
    event = json.loads(body)

    # S3 sends this once when the notification is set up.
    if event.get("Event") == "s3:TestEvent":
        log.info("skipped s3 test event")
        return []

    photo_ids = []
    for record in event.get("Records", []):
        if not record.get("eventName", "").startswith("ObjectCreated"):
            continue
        # Keys arrive URL-encoded: spaces as +, other characters as %XX.
        key = unquote_plus(record["s3"]["object"]["key"])
        try:
            photo_id_from_key(key)
        except ValueError:
            log.warning("skipped key that the API didn't hand out: %s", key)
            continue

        started = time.monotonic()
        try:
            # The worker doesn't know the browser's file name, /uploads/complete fills it in.
            photo = ingest(session, storage, key, original_filename=key.rsplit("/", 1)[-1])
        except IngestError as e:
            # Gone, too big or not an image: retrying won't change that.
            log.warning("rejected %s: %s", key, e)
            continue
        log.info("photo %s ready from %s in %.0f ms", photo.id, key, (time.monotonic() - started) * 1000)
        photo_ids.append(photo.id)
    return photo_ids


class Worker(QueueWorker):
    name = "upload_worker"

    def queue_name(self) -> str:
        return settings.sqs_queue_name

    def handle(self, body: str, session: Session) -> None:
        for photo_id in handle_message(body, session, self.storage):
            queues.enqueue(settings.analyze_queue_name, photo_id)


if __name__ == "__main__":
    run_worker(Worker)

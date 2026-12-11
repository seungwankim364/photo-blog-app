"""The SQS loop every pipeline worker shares. A worker only says which queue it
reads and how to handle one message.

What happens to a message:
- handle() returns: done, the message is deleted
- handle() raises: left in the queue. It comes back after the visibility
  timeout, and after 5 tries SQS moves it to that queue's DLQ

On SIGTERM (Kubernetes, Spot interruption) or Ctrl+C the worker finishes the
current batch and exits. Unfinished messages come back for another worker.
"""

import logging
import signal
import time
from collections.abc import Callable

import boto3
from sqlalchemy.orm import Session

from app.config import settings
from app.db import SessionLocal
from app.services.storage import Storage, get_storage

BATCH = 10  # the most SQS hands out per receive call


class QueueWorker:
    name = "worker"

    def queue_name(self) -> str:
        raise NotImplementedError

    def handle(self, body: str, session: Session) -> None:
        raise NotImplementedError

    def __init__(
        self,
        sqs=None,
        session_factory: Callable[[], Session] = SessionLocal,
        storage: Storage | None = None,
    ):
        self.log = logging.getLogger(self.name)
        self.sqs = sqs or boto3.client(
            "sqs", endpoint_url=settings.sqs_endpoint_url, region_name=settings.aws_region
        )
        self.queue_url = self.sqs.get_queue_url(QueueName=self.queue_name())["QueueUrl"]
        self.session_factory = session_factory
        self.storage = storage or get_storage()
        self.stopping = False

    def stop(self, *_) -> None:
        self.log.info("stopping after the current batch")
        self.stopping = True

    def run_once(self, wait_seconds: int | None = None) -> int:
        """One receive call. Returns how many messages were handled."""
        res = self.sqs.receive_message(
            QueueUrl=self.queue_url,
            MaxNumberOfMessages=BATCH,
            WaitTimeSeconds=settings.sqs_wait_seconds if wait_seconds is None else wait_seconds,
        )
        handled = 0
        for message in res.get("Messages", []):
            with self.session_factory() as session:
                try:
                    self.handle(message["Body"], session)
                except Exception:
                    session.rollback()
                    self.log.exception("failed, will retry: message %s", message["MessageId"])
                    continue
            self.sqs.delete_message(QueueUrl=self.queue_url, ReceiptHandle=message["ReceiptHandle"])
            handled += 1
        return handled

    def run(self) -> None:
        signal.signal(signal.SIGTERM, self.stop)
        signal.signal(signal.SIGINT, self.stop)
        self.log.info("listening on %s", self.queue_url)
        while not self.stopping:
            try:
                self.run_once()
            except Exception:
                # SQS itself unreachable: wait a bit instead of spinning.
                self.log.exception("receive failed, retrying in 5 s")
                time.sleep(5)
        self.log.info("stopped")


def run_worker(worker_class: type[QueueWorker]) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    worker_class().run()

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
import threading
from collections.abc import Callable
from contextlib import contextmanager

import boto3
from botocore.exceptions import ClientError, EndpointConnectionError
from sqlalchemy.orm import Session

from app.config import settings
from app.db import SessionLocal
from app.services.storage import Storage, get_storage

BATCH = 10  # the most SQS hands out per receive call
HEARTBEAT_EVERY = 30
EXTEND_BY = 120
STARTUP_TRIES = 10  # SQS may not be up yet when the pod starts
STARTUP_WAIT = 3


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
        self.queue_url = self._queue_url()
        self.session_factory = session_factory
        self.storage = storage or get_storage()
        self.stopping = False

    def _queue_url(self) -> str:
        """Look up the queue, waiting a little if SQS isn't reachable yet."""
        for attempt in range(1, STARTUP_TRIES + 1):
            try:
                return self.sqs.get_queue_url(QueueName=self.queue_name())["QueueUrl"]
            except (EndpointConnectionError, ClientError) as e:
                if attempt == STARTUP_TRIES:
                    raise
                self.log.warning(
                    "queue not reachable yet (%s), try %d/%d", type(e).__name__, attempt, STARTUP_TRIES
                )
                time.sleep(STARTUP_WAIT)
        raise AssertionError("unreachable")
    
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
        messages = res.get("Messages", [])
        pending = {m["ReceiptHandle"] for m in messages}
        handled = 0
        with self._keep_hidden(pending):
            for message in messages:
                with self.session_factory() as session:
                    try:
                        self.handle(message["Body"], session)
                    except Exception:
                        session.rollback()
                        self.log.exception("failed, will retry: message %s", message["MessageId"])
                        pending.discard(message["ReceiptHandle"])
                        continue
                pending.discard(message["ReceiptHandle"])
                self.sqs.delete_message(QueueUrl=self.queue_url, ReceiptHandle=message["ReceiptHandle"])
                handled += 1
        return handled

    @contextmanager
    def _keep_hidden(self, handles: set[str]):
        """While a batch is being handled, keep pushing out the visibility timeout of
        the messages still in `handles`, so SQS doesn't give them to another worker.
        If this worker dies, the extensions stop and the messages come back within
        EXTEND_BY seconds."""
        done = threading.Event()

        def beat() -> None:
            while not done.wait(HEARTBEAT_EVERY):
                for handle in list(handles):
                    try:
                        self.sqs.change_message_visibility(
                            QueueUrl=self.queue_url, ReceiptHandle=handle, VisibilityTimeout=EXTEND_BY
                        )
                    except ClientError:
                        self.log.warning("could not extend visibility", exc_info=True)

        thread = threading.Thread(target=beat, daemon=True)
        thread.start()
        try:
            yield
        finally:
            done.set()
            thread.join()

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

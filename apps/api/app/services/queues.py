"""Sends a photo to the next pipeline stage by putting a small message on its queue."""

import json
import logging
import uuid
from functools import lru_cache

import boto3

from app.config import settings

log = logging.getLogger("queues")


@lru_cache
def _sqs():
    return boto3.client("sqs", endpoint_url=settings.sqs_endpoint_url, region_name=settings.aws_region)


@lru_cache
def _queue_url(name: str) -> str:
    return _sqs().get_queue_url(QueueName=name)["QueueUrl"]


def enqueue(queue_name: str, photo_id: uuid.UUID, **extra) -> bool:
    """Returns False instead of raising when the queue can't be reached: the photo is
    already saved, and it can be sent again (POST /photos/{id}/analyze or /edit)."""
    try:
        body = json.dumps({"photo_id": str(photo_id), **extra})
        _sqs().send_message(QueueUrl=_queue_url(queue_name), MessageBody=body)
        return True
    except Exception:
        log.warning("could not queue photo %s on %s", photo_id, queue_name, exc_info=True)
        return False


def read_photo_id(body: str) -> uuid.UUID:
    return uuid.UUID(json.loads(body)["photo_id"])

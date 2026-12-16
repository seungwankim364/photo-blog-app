import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

Category = Literal["architecture", "nature", "art", "daily"]
Status = Literal["processing", "review", "published", "rejected"]


class CropOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    rank: int
    x: int
    y: int
    w: int
    h: int
    score: float
    scores: dict[str, float]
    reason: str | None  # from the compose agent
    method: str  # "agent" or "rules"


class PhotoOut(BaseModel):
    """What the API returns for a photo. Leaves out storage details and the embedding."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    original_filename: str
    content_type: str
    size_bytes: int
    width: int | None
    height: int | None
    taken_at: datetime | None
    camera_make: str | None
    camera_model: str | None
    lens_model: str | None
    focal_length_mm: float | None
    focal_35mm: int | None
    aperture: float | None
    shutter: str | None
    iso: int | None
    category: Category | None
    category_source: Literal["model", "me"] | None
    category_confidence: float | None
    category_method: str | None
    status: Status
    # What the blog shows: this crop, or the straightened photo when there's none.
    chosen_crop: CropOut | None
    reviewed_at: datetime | None
    created_at: datetime


class PhotoDetail(PhotoOut):
    """Single photo view, with every EXIF tag and the crop worker's results."""

    exif_raw: dict
    roll_deg: float | None
    pitch_deg: float | None
    yaw_deg: float | None
    edited_at: datetime | None
    straighten_method: str | None  # "agent" or "rules"
    # What each agent did: model, tool calls, tokens and its reason.
    agent_log: dict
    crops: list[CropOut]


class CategoryUpdate(BaseModel):
    """Setting it by hand makes the photo one of my labeled examples."""

    category: Category


class Approve(BaseModel):
    """category: leave out to keep the one the analyze worker picked.
    crop_id: one of the photo's suggested crops, or null for the straightened photo uncropped."""

    category: Category | None = None
    crop_id: uuid.UUID | None = None


class Reject(BaseModel):
    note: str | None = None

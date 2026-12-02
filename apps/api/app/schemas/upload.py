from typing import Literal

from pydantic import BaseModel, Field

# What the browser says the file is. The real type is checked from the content
# once the file is in S3, so this only picks the file extension.
UploadContentType = Literal["image/jpeg", "image/png", "image/heic", "image/heif"]


class UploadRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    content_type: UploadContentType
    size_bytes: int = Field(gt=0)


class UploadTicket(BaseModel):
    """Where and how the browser sends the file."""

    key: str
    upload_url: str
    method: Literal["PUT"] = "PUT"
    # The browser must send exactly these headers, they are part of the signature.
    headers: dict[str, str]
    expires_in: int


class UploadComplete(BaseModel):
    key: str = Field(max_length=200)
    filename: str = Field(min_length=1, max_length=255)

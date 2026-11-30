from typing import Literal

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """All settings come from environment variables, so local and EKS differ only by config."""

    database_url: str = "postgresql+psycopg://photoblog:photoblog@localhost:5432/photoblog"

    # Where photo files are kept: a local folder, or S3 (LocalStack locally, real S3 on AWS).
    storage_backend: Literal["local", "s3"] = "local"
    upload_dir: str = "./uploads"  # used when storage_backend is "local"
    s3_bucket: str = "photoblog-originals"
    # Empty means real AWS. Locally it's LocalStack, e.g. http://localhost:4566
    s3_endpoint_url: str | None = None
    aws_region: str = "ap-northeast-2"
    max_upload_mb: int = 30

    # Cameras often write the time without a timezone. This one is assumed then.
    exif_default_tz: str = "Asia/Seoul"


settings = Settings()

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
    # How long presigned URLs work. Uploads need a few minutes, image links a bit longer.
    upload_url_ttl_seconds: int = 300
    download_url_ttl_seconds: int = 3600

    # The queue S3 sends upload events to. The name is enough: the worker looks up
    # its URL, so the same setting works on LocalStack and on AWS.
    sqs_queue_name: str = "photoblog-uploads"
    # Empty means real AWS. Locally it's LocalStack, e.g. http://localhost:4566
    sqs_endpoint_url: str | None = None
    # How long one receive call waits for messages (long polling, max 20).
    sqs_wait_seconds: int = 20
    # Next stages of the pipeline, one queue each: upload -> analyze -> crop.
    analyze_queue_name: str = "photoblog-analyze"
    crop_queue_name: str = "photoblog-crop"

    # CLIP model for embeddings. Weights (~600 MB) download on first use to the
    # Hugging Face cache (HF_HOME), so set that to a volume in containers.
    clip_model: str = "ViT-B-32"
    clip_pretrained: str = "laion2b_s34b_b79k"
    # k-NN on my own labels takes over from zero-shot once there are enough of them.
    knn_k: int = 7
    knn_min_examples: int = 8

    # Cameras often write the time without a timezone. This one is assumed then.
    exif_default_tz: str = "Asia/Seoul"


settings = Settings()

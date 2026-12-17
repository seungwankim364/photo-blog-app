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
    # Next stages of the pipeline, one queue each:
    # upload -> analyze (category) -> straighten -> compose (crops) -> my review.
    analyze_queue_name: str = "photoblog-analyze"
    straighten_queue_name: str = "photoblog-straighten"
    compose_queue_name: str = "photoblog-compose"

    # Agents on Bedrock. Empty model id: agents off, the rule-based code does the
    # edits (tests, and anyone without Bedrock access).
    bedrock_model_id: str = ""  # straighten and compose, e.g. global.anthropic.claude-sonnet-4-6
    bedrock_fast_model_id: str = ""  # classify when CLIP is unsure, e.g. a Haiku model
    bedrock_region: str = "ap-northeast-2"
    # A named AWS profile for Bedrock only. Locally S3 and SQS use LocalStack's fake
    # keys from the environment, so Bedrock needs its own credentials. Empty on EKS:
    # the worker's Pod Identity role is used.
    bedrock_profile: str | None = None
    agent_max_turns: int = 6  # tool calls per agent before falling back to the rules
    compose_max_turns: int = 8  # compose previews several crops, so it gets a few more

    # Filling empty canvas and erasing small distractions in crops, with Stability AI
    # on Bedrock. Off by default. Those models run in the US only (Oregon, N.
    # Virginia, Ohio), so their own region; the us. profiles route between the three.
    fill_enabled: bool = False
    fill_region: str = "us-east-1"
    fill_profile: str | None = None  # empty: bedrock_profile, then the default chain
    fill_erase_model_id: str = "us.stability.stable-image-erase-object-v1:0"
    fill_outpaint_model_id: str = "us.stability.stable-outpaint-v1:0"
    # At most this share of a crop may be generated (empty canvas, past the frame,
    # erased distractions). Above it a crop has to be moved, not filled.
    fill_max_share: float = 0.1
    # Ask the LLM about the category only when CLIP is less sure than this.
    classify_llm_below: float = 0.6

    # CLIP model for embeddings. Weights (~600 MB) download on first use to the
    # Hugging Face cache (HF_HOME), so set that to a volume in containers.
    clip_model: str = "ViT-B-32"
    clip_pretrained: str = "laion2b_s34b_b79k"
    # k-NN on my own labels takes over from zero-shot once there are enough of them.
    knn_k: int = 7
    knn_min_examples: int = 8

    # Cameras often write the time without a timezone. This one is assumed then.
    exif_default_tz: str = "Asia/Seoul"

    #Number of crops to generate for each photo.
    compose_max_crops: int = 5


settings = Settings()

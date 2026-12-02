import boto3
from botocore.exceptions import ClientError 

from app.config import settings


class S3Storage:
    def __init__(self, bucket: str, endpoint_url: str | None = None):
        self.bucket = bucket
        # endpoint_url=None means real AWS. Credentials come from the environment:
        # locally AWS_ACCESS_KEY_ID=test and AWS_SECRET_ACCESS_KEY=test for LocalStack,
        # on EKS from Pod Identity, with no keys at all.
        self.s3 = boto3.client("s3", endpoint_url=endpoint_url, region_name=settings.aws_region)

    def save(self, key: str, data: bytes, content_type: str | None = None) -> None:
        extra_args = {"ContentType": content_type} if content_type else {}
        self.s3.put_object(Bucket=self.bucket, Key=key, Body=data, **extra_args)

    def read(self, key: str) -> bytes:

        try:
            response = self.s3.get_object(Bucket=self.bucket, Key=key)
            return response["Body"].read()
        except ClientError as e:
            if e.response["Error"]["Code"] == "NoSuchKey":
                raise FileNotFoundError(key) from e
            raise 

    def exists(self, key: str) -> bool:
        try:
            self.s3.head_object(Bucket=self.bucket, Key=key)
            return True
        except ClientError as e:
            if e.response["Error"]["Code"] == "404":
                return False
            raise

    def delete(self, key: str) -> None:
        self.s3.delete_object(Bucket=self.bucket, Key=key) 

    def presigned_put_url(self, key: str, content_type: str, expires_in: int) -> str:
        return self.s3.generate_presigned_url(
            "put_object",
            Params={"Bucket": self.bucket, "Key": key, "ContentType": content_type},
            ExpiresIn=expires_in,
        )

    def presigned_get_url(self, key: str, expires_in: int) -> str:
        return self.s3.generate_presigned_url(
            "get_object",
            Params={"Bucket": self.bucket, "Key": key},
            ExpiresIn=expires_in,
        )

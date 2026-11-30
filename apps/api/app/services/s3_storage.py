"""Storage in S3. Locally the same code talks to LocalStack, on AWS to real S3:
only endpoint_url changes.

TODO (Seungwan): fill in the four methods. Run the tests until they pass:

    pytest tests/test_storage.py -v

The local tests pass already. The S3 tests run once LocalStack is up with the
bucket created, and they fail until each method below is done.

boto3 docs for the calls you need:
https://boto3.amazonaws.com/v1/documentation/api/latest/reference/services/s3.html
"""

import boto3
from botocore.exceptions import ClientError  # noqa: F401  you'll need this

from app.config import settings


class S3Storage:
    def __init__(self, bucket: str, endpoint_url: str | None = None):
        self.bucket = bucket
        # endpoint_url=None means real AWS. Credentials come from the environment:
        # locally AWS_ACCESS_KEY_ID=test and AWS_SECRET_ACCESS_KEY=test for LocalStack,
        # on EKS from Pod Identity, with no keys at all.
        self.s3 = boto3.client("s3", endpoint_url=endpoint_url, region_name=settings.aws_region)

    def save(self, key: str, data: bytes) -> None:
        # Hint: put_object
        self.s3.put_object(Bucket=self.bucket, Key=key, Body=data)

    def read(self, key: str) -> bytes:
        # Hint: get_object returns a dict, and the bytes are in its "Body" stream.
        # A missing key raises ClientError with code "NoSuchKey".
        # Turn that into FileNotFoundError, so callers don't depend on boto3.
        try:
            response = self.s3.get_object(Bucket=self.bucket, Key=key)
            return response["Body"].read()
        except ClientError as e:
            if e.response["Error"]["Code"] == "NoSuchKey":
                raise FileNotFoundError(key) from e
            raise 

    def exists(self, key: str) -> bool:
        # Hint: head_object. It doesn't return False for a missing key, it raises
        # ClientError. Return False for a 404, and let other errors (403, network) raise.
        try:
            self.s3.head_object(Bucket=self.bucket, Key=key)
            return True
        except ClientError as e:
            if e.response["Error"]["Code"] == "404":
                return False
            raise

    def delete(self, key: str) -> None:
        # Hint: delete_object. S3 doesn't complain when the key is already gone.
        self.s3.delete_object(Bucket=self.bucket, Key=key)  # Body is required for LocalStack, but ignored by AWS

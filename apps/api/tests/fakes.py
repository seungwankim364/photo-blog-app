"""Test doubles."""

from urllib.parse import quote

from app.services.storage import LocalStorage


class FakeS3Storage(LocalStorage):
    """A local folder that also hands out (fake) presigned URLs, so the upload
    endpoints can be tested without LocalStack. Files the "browser" uploads are
    written straight into the folder with save()."""

    def presigned_put_url(self, key: str, content_type: str, expires_in: int) -> str:
        return f"http://s3.test/{quote(key)}?method=PUT&content-type={quote(content_type)}&expires={expires_in}"

    def presigned_get_url(self, key: str, expires_in: int) -> str:
        return f"http://s3.test/{quote(key)}?method=GET&expires={expires_in}"

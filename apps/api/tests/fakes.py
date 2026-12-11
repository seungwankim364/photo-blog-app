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


class FakeEmbedder:
    """Stands in for CLIP so tests run without torch. Each category gets its own
    direction in the 512-number space, and a photo points the way of its main
    color: red -> architecture, green -> nature, blue -> art, gray -> daily."""

    def __init__(self):
        self.image_calls = 0

    @staticmethod
    def axis(i: int, noise: float = 0.0, seed: int = 0):
        import numpy as np

        v = np.zeros(512, dtype=np.float32)
        v[i] = 1.0
        if noise:
            v += np.random.default_rng(seed).normal(0, noise, 512).astype(np.float32)
        return v / np.linalg.norm(v)

    def embed_image(self, image):
        self.image_calls += 1
        r, g, b = image.convert("RGB").resize((1, 1)).getpixel((0, 0))
        if max(r, g, b) - min(r, g, b) < 30:
            return self.axis(3, 0.05, 1)
        return self.axis([r, g, b].index(max(r, g, b)), 0.05, 2)

    def embed_texts(self, texts):
        import numpy as np

        from app.services.classify import PROMPTS

        rows = []
        for text in texts:
            category = next(c for c, prompts in PROMPTS.items() if text in prompts)
            rows.append(self.axis(list(PROMPTS).index(category)))
        return np.stack(rows)

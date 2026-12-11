"""Turns photos and sentences into CLIP embeddings: 512 numbers each, normalized,
so that cosine similarity says how alike two things are. A photo of a facade
lands close to other facades and close to the sentence "architecture photography".

The model (torch + open_clip) is only needed by the analyze worker. It's imported
lazily, so the API and the tests never load it.
"""

from functools import lru_cache
from typing import Protocol

import numpy as np
from PIL import Image

from app.config import settings


class Embedder(Protocol):
    def embed_image(self, image: Image.Image) -> np.ndarray: ...  # shape (512,), unit length
    def embed_texts(self, texts: list[str]) -> np.ndarray: ...  # shape (n, 512), unit length


class ClipEmbedder:
    def __init__(self, model_name: str = settings.clip_model, pretrained: str = settings.clip_pretrained):
        import open_clip  # heavy: only when a worker actually embeds
        import torch

        self.torch = torch
        torch.set_grad_enabled(False)  # inference only
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)

    def embed_image(self, image: Image.Image) -> np.ndarray:
        batch = self.preprocess(image.convert("RGB")).unsqueeze(0)
        return self.model.encode_image(batch, normalize=True)[0].numpy().astype(np.float32)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        return self.model.encode_text(self.tokenizer(texts), normalize=True).numpy().astype(np.float32)


@lru_cache
def get_embedder() -> Embedder:
    """Loaded once per worker process: loading takes seconds and ~600 MB of memory."""
    return ClipEmbedder()

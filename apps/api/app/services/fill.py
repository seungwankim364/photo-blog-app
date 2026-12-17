"""Fills what a crop needs but the photo doesn't have, with Stability AI on Bedrock.

Straightening a keystone leaves empty wedges on the canvas, and a crop that keeps a
whole tower sometimes runs into them or past the photo's frame. Two tools:
- Erase (mask-based inpainting) fills the empty wedges inside the crop, and erases
  small distractions the compose agent marked (a person cut by the edge, a sign).
- Outpaint extends the crop where it runs past the canvas, guided by a prompt.

The photo's own pixels are never replaced: the generated image is used only where
the fill mask says so, and that mask is saved next to the crop so the review shows
what was made up. Stability's models run in the US only (Oregon, N. Virginia,
Ohio), so this has its own client, on the us. cross-region inference profiles.
"""

import base64
import io
import json
import logging
import math
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from PIL import Image

log = logging.getLogger("fill")

MAX_PIXELS = 9_437_184  # Stability's limit per image
MIN_SIDE = 64
MAX_ASPECT = 2.5  # 1:2.5 to 2.5:1
MAX_OUTPAINT = 2000  # pixels per side
SEAM = 3  # the warp blends the canvas gray into the photo's last pixels; fill those too


class InvokeClient(Protocol):
    def invoke_model(self, **kwargs: Any) -> dict: ...


class FillError(Exception):
    pass


@dataclass
class Filled:
    rgb: np.ndarray  # the crop, h x w x 3
    mask: np.ndarray  # 255 where pixels were generated
    erased: int  # distraction boxes erased
    outpainted: bool

    @property
    def fraction(self) -> float:
        return float((self.mask > 0).mean())


class Filler:
    def __init__(self, client: InvokeClient, erase_model: str, outpaint_model: str):
        self.client, self.erase_model, self.outpaint_model = client, erase_model, outpaint_model

    def fill(self, canvas: np.ndarray, valid: np.ndarray, box: tuple[int, int, int, int], *,
             prompt: str = "", erase: list[tuple[int, int, int, int]] = (), seed: int = 0) -> Filled:
        """The crop `box` (canvas pixels, may run past the canvas) with its empty
        parts generated. valid: 255 where the canvas is photo. erase: boxes in canvas
        pixels to remove."""
        x, y, w, h = box
        ch, cw = valid.shape
        # The part of the crop that is on the canvas.
        ix0, iy0, ix1, iy1 = max(x, 0), max(y, 0), min(x + w, cw), min(y + h, ch)
        if ix1 <= ix0 or iy1 <= iy0:
            raise FillError("the crop is not on the photo")
        inner = canvas[iy0:iy1, ix0:ix1].copy()
        hole = _seam(valid[iy0:iy1, ix0:ix1] < 128)
        erased = 0
        for ex, ey, ew, eh in erase:
            ex0, ey0 = max(ex - ix0, 0), max(ey - iy0, 0)
            ex1, ey1 = min(ex + ew - ix0, inner.shape[1]), min(ey + eh - iy0, inner.shape[0])
            if ex1 > ex0 and ey1 > ey0:
                hole[ey0:ey1, ex0:ex1] = True
                erased += 1
        if hole.any():
            inner = self._erase(inner, hole, seed)

        out = np.zeros((h, w, 3), np.uint8)
        made = np.zeros((h, w), np.uint8)
        ox, oy = ix0 - x, iy0 - y
        out[oy:oy + inner.shape[0], ox:ox + inner.shape[1]] = inner
        made[oy:oy + inner.shape[0], ox:ox + inner.shape[1]] = hole * 255
        sides = {"left": ox, "up": oy, "right": w - ox - inner.shape[1], "down": h - oy - inner.shape[0]}
        outpainted = any(sides.values())
        if outpainted:
            grown = self._outpaint(inner, sides, prompt, seed)
            outside = np.full((h, w), True)
            outside[oy:oy + inner.shape[0], ox:ox + inner.shape[1]] = False
            out[outside] = grown[outside]
            made[outside] = 255
        return Filled(out, made, erased, outpainted)

    # ---- the two calls ----

    def _erase(self, rgb: np.ndarray, hole: np.ndarray, seed: int) -> np.ndarray:
        """Erase with a mask. Only the hole's pixels change in the result."""
        h, w = hole.shape
        pieces = _pieces(w, h)
        out = rgb.copy()
        for px0, px1 in pieces:  # extreme shapes go in overlapping pieces within 1:2.5
            sub, sub_hole = rgb[:, px0:px1] if w > h else rgb[px0:px1], hole[:, px0:px1] if w > h else hole[px0:px1]
            if not sub_hole.any():
                continue
            s = _scale_for(sub.shape[1], sub.shape[0])
            img, msk = _resize(sub, s), _resize((sub_hole * 255).astype(np.uint8), s)
            body = {"image": _b64(img, "JPEG"), "mask": _b64(msk), "grow_mask": 5, "output_format": "jpeg"}
            if seed:
                body["seed"] = seed
            got = _resize(self._invoke(self.erase_model, body), size=(sub.shape[1], sub.shape[0]))
            target = out[:, px0:px1] if w > h else out[px0:px1]
            target[sub_hole] = got[sub_hole]
        return out

    def _outpaint(self, rgb: np.ndarray, sides: dict[str, int], prompt: str, seed: int) -> np.ndarray:
        """The image grown by `sides` pixels, at full size. The middle is the input."""
        h, w = rgb.shape[:2]
        full_w, full_h = w + sides["left"] + sides["right"], h + sides["up"] + sides["down"]
        # Scale so that both the input and the grown result fit Stability's limits.
        s = 0.99 * min(1.0, math.sqrt(MAX_PIXELS / (full_w * full_h)),
                *(MAX_OUTPAINT / v for v in sides.values() if v))
        img = _resize(rgb, s)
        body = {k: max(1, round(v * s)) if v else 0 for k, v in sides.items()}
        body.update(image=_b64(img, "JPEG"), output_format="jpeg", creativity=0.3, style_preset="photographic",
                    prompt=prompt or "photograph, continue the scene naturally, same light and perspective")
        if seed:
            body["seed"] = seed
        got = self._invoke(self.outpaint_model, body)
        return _resize(got, size=(full_w, full_h))

    def _invoke(self, model: str, body: dict) -> np.ndarray:
        try:
            response = self.client.invoke_model(modelId=model, body=json.dumps(body))
            data = json.loads(response["body"].read())
        except Exception as e:
            raise FillError(f"{model}: {type(e).__name__}: {e}"[:1000]) from e
        images = data.get("images") or []
        if not images or not images[0]:
            reasons = data.get("finish_reasons") or data.get("finishReasons")
            raise FillError(f"{model}: no image back ({reasons})")
        with Image.open(io.BytesIO(base64.b64decode(images[0]))) as img:
            return np.asarray(img.convert("RGB"))


def fill_share(valid: np.ndarray, box: tuple[int, int, int, int]) -> float:
    """How much of a crop has to be generated: empty canvas plus whatever runs
    past the canvas."""
    x, y, w, h = box
    ch, cw = valid.shape
    ix0, iy0, ix1, iy1 = max(x, 0), max(y, 0), min(x + w, cw), min(y + h, ch)
    if ix1 <= ix0 or iy1 <= iy0:
        return 1.0
    photo = int((valid[iy0:iy1, ix0:ix1] >= 128).sum())
    return 1 - photo / (w * h)


def _seam(hole: np.ndarray) -> np.ndarray:
    if not hole.any():
        return hole
    import cv2

    return cv2.dilate(hole.astype(np.uint8), np.ones((2 * SEAM + 1, 2 * SEAM + 1), np.uint8)) > 0


def _pieces(w: int, h: int) -> list[tuple[int, int]]:
    """Ranges along the long side so that each piece is within 2.5:1."""
    long, short = max(w, h), min(w, h)
    if long <= MAX_ASPECT * short:
        return [(0, long)]
    size = int(2.4 * short)
    step = size - short // 4  # overlap so a seam never lands on a piece edge
    starts = list(range(0, long - size, step)) + [long - size]
    return [(s, s + size) for s in starts]


def _scale_for(w: int, h: int) -> float:
    s = min(1.0, math.sqrt(MAX_PIXELS / (w * h)))
    if min(w, h) * s < MIN_SIDE:
        s = MIN_SIDE / min(w, h)
    return s


def _resize(rgb: np.ndarray, s: float = 1.0, size: tuple[int, int] | None = None) -> np.ndarray:
    img = Image.fromarray(rgb)
    size = size or (max(1, int(img.width * s)), max(1, int(img.height * s)))
    return rgb if size == img.size else np.asarray(img.resize(size, Image.LANCZOS))


def _b64(rgb: np.ndarray, format: str = "PNG") -> str:
    buf = io.BytesIO()
    if format == "JPEG":
        Image.fromarray(rgb).save(buf, "JPEG", quality=95)
    else:
        Image.fromarray(rgb).save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()

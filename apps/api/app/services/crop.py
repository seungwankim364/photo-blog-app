"""Suggests 4:5 crops in my style. Searches many crop windows and scores each on
the rules from my photos, then keeps the best few for me to choose from.

The rules, each scored 0..1:
- symmetry: the left and right halves mirror each other (centered compositions)
- center: the main vanishing point sits near the middle (one-point perspective)
- fill: little empty area, the structure fills the frame (repetition)
- framing: more structure at the edges than in the middle (foreground framing)
- size: keeps more of the photo, so crops only tighten when it pays off

Each category weighs them differently: symmetry and center matter most for
architecture, keeping the scene matters most for nature and daily photos.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

RATIO = 4 / 5  # width / height, portrait
ANALYSIS_SIZE = 512
SCALES = (1.0, 0.9, 0.8, 0.7)
STEPS_X, STEPS_Y = 9, 7

WEIGHTS = {
    "architecture": {"symmetry": 0.3, "center": 0.3, "fill": 0.2, "framing": 0.1, "size": 0.1},
    "nature": {"symmetry": 0.1, "center": 0.1, "fill": 0.25, "framing": 0.2, "size": 0.35},
    "art": {"symmetry": 0.2, "center": 0.15, "fill": 0.3, "framing": 0.1, "size": 0.25},
    "daily": {"symmetry": 0.15, "center": 0.1, "fill": 0.25, "framing": 0.1, "size": 0.4},
}


@dataclass
class CropCandidate:
    x: int
    y: int
    w: int
    h: int
    score: float
    scores: dict[str, float] = field(default_factory=dict)


def suggest_crops(rgb: np.ndarray, category: str | None, keep: int = 3) -> list[CropCandidate]:
    """rgb: HxWx3 uint8, already straightened. Returns up to `keep` crops, best first,
    in full-size pixel coordinates, never overlapping much with each other."""
    h, w = rgb.shape[:2]
    s = min(1.0, ANALYSIS_SIZE / max(h, w))
    gray = cv2.cvtColor(cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 60, 160).astype(np.float32) / 255.0
    vp = _vanishing_point(gray)
    weights = WEIGHTS.get(category or "", WEIGHTS["daily"])

    gh, gw = gray.shape
    base_h = min(gh, gw / RATIO)
    candidates = []
    for scale in SCALES:
        ch = base_h * scale
        cw = ch * RATIO
        for x in np.linspace(0, gw - cw, STEPS_X) if gw > cw else [0.0]:
            for y in np.linspace(0, gh - ch, STEPS_Y) if gh > ch else [0.0]:
                box = (int(x), int(y), int(cw), int(ch))
                parts = _score(edges, box, vp, scale)
                total = sum(weights[k] * v for k, v in parts.items())
                candidates.append((total, box, parts))

    candidates.sort(key=lambda c: c[0], reverse=True)
    picked: list[CropCandidate] = []
    for total, (x, y, cw, ch), parts in candidates:
        full = CropCandidate(
            x=round(x / s), y=round(y / s), w=min(round(cw / s), w), h=min(round(ch / s), h),
            score=round(total, 4), scores={k: round(v, 3) for k, v in parts.items()},
        )
        if all(_iou(full, p) < 0.7 for p in picked):
            picked.append(full)
        if len(picked) == keep:
            break
    return picked


def score_boxes(rgb: np.ndarray, category: str | None, boxes: list[tuple[int, int, int, int]]) -> list[CropCandidate]:
    """The same rule scores for crops chosen elsewhere (by the compose agent), so
    every suggestion is stored with comparable numbers."""
    h, w = rgb.shape[:2]
    s = min(1.0, ANALYSIS_SIZE / max(h, w))
    gray = cv2.cvtColor(cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 60, 160).astype(np.float32) / 255.0
    vp = _vanishing_point(gray)
    weights = WEIGHTS.get(category or "", WEIGHTS["daily"])
    base_h = min(h, w / RATIO)
    out = []
    for x, y, cw, ch in boxes:
        parts = _score(edges, (int(x * s), int(y * s), max(1, int(cw * s)), max(1, int(ch * s))), vp, ch / base_h)
        total = sum(weights[k] * v for k, v in parts.items())
        out.append(CropCandidate(x=x, y=y, w=cw, h=ch, score=round(total, 4), scores={k: round(v, 3) for k, v in parts.items()}))
    return out


def _score(edges: np.ndarray, box: tuple[int, int, int, int], vp: tuple[float, float] | None, scale: float) -> dict[str, float]:
    x, y, w, h = box
    crop = edges[y:y + h, x:x + w]
    if crop.size == 0:
        return {"symmetry": 0, "center": 0, "fill": 0, "framing": 0, "size": 0}

    # Symmetry: compare with the mirror image, on a blurred edge map so lines
    # one pixel apart still count as matching.
    soft = cv2.GaussianBlur(crop, (0, 0), 3)
    symmetry = 1.0 - float(np.abs(soft - soft[:, ::-1]).mean() / (soft.mean() + 1e-6)) / 2
    symmetry = max(0.0, min(1.0, symmetry))

    # Center: how close the vanishing point is to the middle of the crop.
    if vp is None:
        center = 0.5
    else:
        dx = (vp[0] - (x + w / 2)) / (w / 2)
        dy = (vp[1] - (y + h / 2)) / (h / 2)
        center = max(0.0, 1.0 - (abs(dx) * 0.8 + abs(dy) * 0.2))

    # Fill: share of cells with some structure in them.
    cells = cv2.resize(crop, (5, 6), interpolation=cv2.INTER_AREA)
    fill = float((cells > 0.02).mean())

    # Framing: structure in the outer band compared with the middle.
    bx, by = max(1, w // 6), max(1, h // 6)
    inner = crop[by:h - by, bx:w - bx].mean() if h > 2 * by and w > 2 * bx else crop.mean()
    band = (crop.sum() - crop[by:h - by, bx:w - bx].sum()) / max(1, crop.size - (h - 2 * by) * (w - 2 * bx))
    framing = float(min(1.0, band / (inner + 1e-6) / 2))

    return {"symmetry": symmetry, "center": center, "fill": fill, "framing": framing, "size": scale}


def _vanishing_point(gray: np.ndarray) -> tuple[float, float] | None:
    """Where the diagonal lines meet: the depth vanishing point of a one-point
    perspective. None when there aren't enough converging lines."""
    lines = cv2.createLineSegmentDetector().detect(gray)[0]
    if lines is None:
        return None
    seg = lines.reshape(-1, 4)
    dx, dy = seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1]
    length = np.hypot(dx, dy)
    angle = np.degrees(np.abs(np.arctan2(dy, dx))) % 180
    diagonal = (length > 0.08 * min(gray.shape)) & (np.abs(angle - 90) > 15) & (np.minimum(angle, 180 - angle) > 15)
    seg = seg[diagonal]
    if len(seg) < 4:
        return None
    a, b = seg[:, 3] - seg[:, 1], seg[:, 0] - seg[:, 2]
    c = a * seg[:, 0] + b * seg[:, 1]
    norm = np.hypot(a, b)
    point, *_ = np.linalg.lstsq(np.stack([a, b], 1) / norm[:, None], c / norm, rcond=None)
    h, w = gray.shape
    if not (-0.5 * w < point[0] < 1.5 * w and -0.5 * h < point[1] < 1.5 * h):
        return None
    return float(point[0]), float(point[1])


def _iou(a: CropCandidate, b: CropCandidate) -> float:
    x0, y0 = max(a.x, b.x), max(a.y, b.y)
    x1, y1 = min(a.x + a.w, b.x + b.w), min(a.y + a.h, b.y + b.h)
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    return inter / (a.w * a.h + b.w * b.h - inter)

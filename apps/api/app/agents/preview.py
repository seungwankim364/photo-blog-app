"""What the agents look at: small copies of the photo with a level grid or a
ruler drawn on top, and line measurements in numbers."""

import cv2
import numpy as np

PREVIEW_SIZE = 1024  # long side. Enough to judge lines, cheap in tokens


def shrink(rgb: np.ndarray, size: int = PREVIEW_SIZE) -> np.ndarray:
    h, w = rgb.shape[:2]
    s = min(1.0, size / max(h, w))
    if s == 1.0:
        return rgb
    return cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def with_level_grid(rgb: np.ndarray, rows: int = 12, cols: int = 8) -> np.ndarray:
    """Exact horizontal and vertical lines to compare the photo's lines against."""
    out = rgb.copy()
    h, w = out.shape[:2]
    for i in range(1, rows):
        y = round(h * i / rows)
        cv2.line(out, (0, y), (w, y), (255, 40, 40), 1, cv2.LINE_AA)
    for i in range(1, cols):
        x = round(w * i / cols)
        cv2.line(out, (x, 0), (x, h), (40, 230, 230), 1, cv2.LINE_AA)
    return out


def with_ruler(rgb: np.ndarray, step: int = 10) -> np.ndarray:
    """Faint lines every 10% with numbers, so crops can be given as percentages."""
    out = rgb.copy()
    h, w = out.shape[:2]
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, max(0.4, w / 1600), 1
    for p in range(step, 100, step):
        x, y = round(w * p / 100), round(h * p / 100)
        cv2.line(out, (x, 0), (x, h), (255, 255, 0), 1, cv2.LINE_AA)
        cv2.line(out, (0, y), (w, y), (255, 255, 0), 1, cv2.LINE_AA)
        for pos in ((x + 3, 16), (3, y - 4)):
            cv2.putText(out, str(p), pos, font, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
            cv2.putText(out, str(p), pos, font, scale, (255, 255, 0), thick, cv2.LINE_AA)
    return out


def measure(rgb: np.ndarray, mask: np.ndarray | None = None) -> str:
    """Line measurements in words, by region, as a second opinion next to the
    picture. mask: where the photo is on a warped canvas; lines touching the empty
    area (its edge is a slanted line too) are left out."""
    from app.services.straighten import (
        _angle_from_horizontal, _angle_from_vertical, _near_horizontal, _near_vertical, _weighted_median, find_segments,
    )

    seg = find_segments(rgb)
    if mask is not None and len(seg):
        inside = cv2.erode((mask > 0).astype(np.uint8), np.ones((15, 15), np.uint8))
        h, w = inside.shape

        def ok(x, y):
            return inside[np.clip(y.astype(int), 0, h - 1), np.clip(x.astype(int), 0, w - 1)] > 0

        seg = seg[ok(seg[:, 0], seg[:, 1]) & ok(seg[:, 2], seg[:, 3])]
    hz, vt = _near_horizontal(seg), _near_vertical(seg)
    width = rgb.shape[1]

    def part(lines, angle, name):
        if len(lines) < 2:
            return f"{name} -"
        return f"{name} {_weighted_median(angle(lines), lines):+.2f}° ({len(lines)})"

    def thirds(lines):
        mid = (lines[:, 0] + lines[:, 2]) / 2
        return lines[mid < width / 3], lines[(mid >= width / 3) & (mid < 2 * width / 3)], lines[mid >= 2 * width / 3]

    parts = []
    if len(hz) >= 2:
        left, middle, right = thirds(hz)
        parts.append("Horizontal lines, tilt (positive: right end lower): " + ", ".join([
            part(left, _angle_from_horizontal, "left third"), part(middle, _angle_from_horizontal, "middle"),
            part(right, _angle_from_horizontal, "right third")]))
    else:
        parts.append("Too few horizontal lines to measure")
    if len(vt) >= 2:
        mid = (vt[:, 0] + vt[:, 2]) / 2
        parts.append("Vertical lines, lean (positive: top leans right): " + ", ".join([
            part(vt[mid < width / 2], _angle_from_vertical, "left half"),
            part(vt[mid >= width / 2], _angle_from_vertical, "right half")]))
    else:
        parts.append("Too few vertical lines to measure")
    return ". ".join(parts) + (". Line counts in brackets. Short segments from snow, signs or people can mislead; "
                               "trust what you see in the picture.")

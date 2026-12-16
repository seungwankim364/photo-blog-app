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


def measure(rgb: np.ndarray) -> str:
    """Line measurements in words, as a second opinion next to the picture."""
    from app.services.straighten import (
        _angle_from_horizontal, _angle_from_vertical, _near_horizontal, _near_vertical, _segments, _weighted_median,
    )

    seg = _segments(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    hz, vt = _near_horizontal(seg), _near_vertical(seg)
    w = rgb.shape[1]
    parts = []
    if len(hz) >= 2:
        parts.append(f"{len(hz)} near-horizontal lines, median tilt {_weighted_median(_angle_from_horizontal(hz), hz):+.2f}° "
                     "(positive: right end lower)")
    else:
        parts.append("too few horizontal lines to measure")
    mid = (vt[:, 0] + vt[:, 2]) / 2 if len(vt) else np.array([])
    left, right = vt[mid < w / 2], vt[mid >= w / 2]
    if len(left) >= 1 and len(right) >= 1:
        parts.append(f"{len(vt)} near-vertical lines, lean {_weighted_median(_angle_from_vertical(left), left):+.2f}° "
                     f"on the left half and {_weighted_median(_angle_from_vertical(right), right):+.2f}° on the right half "
                     "(positive: top leans right). Parallel verticals read the same on both sides; "
                     "left positive with right negative means they converge towards the top")
    elif len(vt):
        parts.append(f"{len(vt)} near-vertical lines, median lean {_weighted_median(_angle_from_vertical(vt), vt):+.2f}°")
    else:
        parts.append("too few vertical lines to measure")
    return ". ".join(parts) + ". Measurements come from short line segments and can be fooled by snow, signs or people; trust what you see."

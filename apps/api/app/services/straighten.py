"""Straightens a photo: geometry only, the colors are never touched.

Two corrections, the way Lightroom's Upright works:
- roll: the camera was tilted sideways. Measured from both line families:
  horizontal lines (brick rows, floors, window sills) and vertical lines. When
  the verticals converge (looking up), their lean is perspective, not roll, so
  roll comes from the direction of their vanishing point instead of their median
- keystone (architecture only): the camera pointed up at a building, so its
  verticals converge towards a vanishing point above the frame. The camera's
  pitch follows from that point and the focal length, and a perspective warp
  undoes it, so verticals become parallel

Both are limited (roll 10 degrees, pitch 25 degrees) and skipped when there are
too few lines to trust, so a photo without structure is left as it is.

estimate() measures, apply() warps. The straighten agent uses both: the estimate
is its first guess, and it calls apply() with its own corrections.
"""

import math
from dataclasses import dataclass

import cv2
import numpy as np

MAX_ROLL = 10.0
MAX_PITCH = 25.0
MIN_ROLL = 0.3  # below this it's not worth resampling the photo
MIN_LINES = 4
NEAR_VERTICAL = 20.0  # degrees from vertical that still count as a vertical line
NEAR_HORIZONTAL = 15.0
DISAGREE = 1.0  # degrees: when the two line families disagree by more, trust the one with more line length
ANALYSIS_SIZE = 1200  # lines are found on a smaller copy, the warp is applied to the full photo


@dataclass
class Straightening:
    roll_deg: float = 0.0
    pitch_deg: float = 0.0
    lines: int = 0
    roll_from: str = "none"  # "horizontals", "verticals", "vanishing point", "both" or "none"

    @property
    def changed(self) -> bool:
        return self.roll_deg != 0.0 or self.pitch_deg != 0.0


def straighten(rgb: np.ndarray, keystone: bool, focal_35mm: int | None) -> tuple[np.ndarray, Straightening]:
    """rgb: HxWx3 uint8, upright. Returns the corrected image (cropped to remove the
    empty corners the warp leaves) and what was done."""
    result = estimate(rgb, keystone, focal_35mm)
    if not result.changed:
        return rgb, result
    return apply(rgb, result.roll_deg, result.pitch_deg, focal_35mm), result


def estimate(rgb: np.ndarray, keystone: bool, focal_35mm: int | None) -> Straightening:
    """Measures roll (and pitch, if keystone) from the photo's lines. Nothing is warped."""
    h, w = rgb.shape[:2]
    scale = min(1.0, ANALYSIS_SIZE / max(h, w))
    small = cv2.resize(rgb, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else rgb
    segments = _segments(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)) / scale  # back to full-size coordinates

    result = Straightening()
    verticals = _near_vertical(segments)
    horizontals = _near_horizontal(segments)
    result.lines = len(verticals) + len(horizontals)
    if result.lines < MIN_LINES:
        return result

    roll, result.roll_from = _roll(verticals, horizontals, w, h)
    if MIN_ROLL <= abs(roll) <= MAX_ROLL:
        result.roll_deg = round(roll, 2)

    if keystone and len(verticals) >= 2:
        rotated = _rotate_segments(verticals, result.roll_deg, w, h)
        vp = _vertical_vanishing_point(rotated)
        if vp is not None:
            # A camera pitched by theta puts the vertical vanishing point at
            # y = cy - f / tan(theta), so theta = atan(f / (cy - vy)).
            pitch = math.degrees(math.atan2(_focal_px(focal_35mm, w, h), h / 2 - vp[1]))
            pitch = pitch - 180 if pitch > 90 else pitch
            if 0.5 <= abs(pitch) <= MAX_PITCH:
                result.pitch_deg = round(pitch, 2)
    return result


def apply(rgb: np.ndarray, roll_deg: float, pitch_deg: float, focal_35mm: int | None) -> np.ndarray:
    """Rotates and un-keystones the photo, then cuts the largest rectangle with no
    empty corners. Geometry only."""
    if roll_deg == 0 and pitch_deg == 0:
        return rgb
    h, w = rgb.shape[:2]
    H = _homography(roll_deg, pitch_deg, _focal_px(focal_35mm, w, h), w, h)
    warped = cv2.warpPerspective(rgb, H, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT)
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), H, (w, h), flags=cv2.INTER_NEAREST)
    x0, y0, x1, y1 = _inner_rect(mask)
    return warped[y0:y1, x0:x1]


def _roll(verticals: np.ndarray, horizontals: np.ndarray, w: int, h: int) -> tuple[float, str]:
    """Roll from each line family, then one answer. Both families lean the same way
    when the camera is tilted, so they should agree. When they don't, the family
    with more line length wins: a few short door edges shouldn't outvote forty
    rows of bricks."""
    candidates = []
    if len(verticals) >= 2:
        vp = _vertical_vanishing_point(verticals)
        if vp is not None:
            # Converging verticals: their lean is perspective. The vanishing point
            # sits straight above the center unless the camera is also rolled.
            vx, vy = vp
            lean = math.degrees(math.atan2(vx - w / 2, h / 2 - vy))
            lean = lean - 180 if lean > 90 else lean + 180 if lean < -90 else lean
            candidates.append((lean, _length(verticals), "vanishing point"))
        else:
            candidates.append((_weighted_median(_angle_from_vertical(verticals), verticals), _length(verticals), "verticals"))
    if len(horizontals) >= 2:
        candidates.append((_weighted_median(_angle_from_horizontal(horizontals), horizontals), _length(horizontals), "horizontals"))

    if not candidates:
        return 0.0, "none"
    if len(candidates) == 1:
        return candidates[0][0], candidates[0][2]
    (a, wa, na), (b, wb, nb) = candidates
    if abs(a - b) > DISAGREE:
        return (a, na) if wa >= wb else (b, nb)
    return (a * wa + b * wb) / (wa + wb), "both"


def _segments(gray: np.ndarray) -> np.ndarray:
    """Line segments as rows of x1, y1, x2, y2, long ones only."""
    lines = cv2.createLineSegmentDetector().detect(gray)[0]
    if lines is None:
        return np.zeros((0, 4), np.float32)
    lines = lines.reshape(-1, 4)
    length = np.hypot(lines[:, 2] - lines[:, 0], lines[:, 3] - lines[:, 1])
    return lines[length >= 0.05 * min(gray.shape)]


def _angle_from_vertical(seg: np.ndarray) -> np.ndarray:
    """Signed lean in degrees: positive leans right going up the image."""
    dx = seg[:, 2] - seg[:, 0]
    dy = seg[:, 3] - seg[:, 1]
    flip = dy > 0  # make every segment point upwards (y decreases)
    dx = np.where(flip, -dx, dx)
    dy = np.where(flip, -dy, dy)
    return np.degrees(np.arctan2(dx, -dy))


def _angle_from_horizontal(seg: np.ndarray) -> np.ndarray:
    """Signed tilt in degrees, positive when the right end is lower. Same sign as
    _angle_from_vertical for the same camera roll."""
    dx = seg[:, 2] - seg[:, 0]
    dy = seg[:, 3] - seg[:, 1]
    flip = dx < 0  # make every segment point right
    dx = np.where(flip, -dx, dx)
    dy = np.where(flip, -dy, dy)
    return np.degrees(np.arctan2(dy, dx))


def _near_vertical(seg: np.ndarray) -> np.ndarray:
    if len(seg) == 0:
        return seg
    return seg[np.abs(_angle_from_vertical(seg)) <= NEAR_VERTICAL]


def _near_horizontal(seg: np.ndarray) -> np.ndarray:
    if len(seg) == 0:
        return seg
    return seg[np.abs(_angle_from_horizontal(seg)) <= NEAR_HORIZONTAL]


def _length(seg: np.ndarray) -> float:
    return float(np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1]).sum())


def _weighted_median(angles: np.ndarray, seg: np.ndarray) -> float:
    weights = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])
    order = np.argsort(angles)
    cumulative = np.cumsum(weights[order])
    return float(angles[order][np.searchsorted(cumulative, cumulative[-1] / 2)])


def _rotate_segments(seg: np.ndarray, deg: float, w: int, h: int) -> np.ndarray:
    if deg == 0:
        return seg
    m = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    pts = seg.reshape(-1, 2)
    pts = pts @ m[:, :2].T + m[:, 2]
    return pts.reshape(-1, 4)


def _vertical_vanishing_point(seg: np.ndarray) -> tuple[float, float] | None:
    """Least-squares meeting point of the (roughly) vertical lines. None when they
    don't converge, so there's no perspective to fix."""
    angles = _angle_from_vertical(seg)
    # Parallel lines have no meeting point, and least squares would invent one.
    if np.percentile(angles, 90) - np.percentile(angles, 10) < 1.0:
        return None
    # Converging lines lean by where they are: one way on the left, the other way
    # on the right. Without that pattern the spread is noise, not perspective.
    middle_x = (seg[:, 0] + seg[:, 2]) / 2
    if abs(np.corrcoef(middle_x, angles)[0, 1]) < 0.6:
        return None

    a = seg[:, 3] - seg[:, 1]
    b = seg[:, 0] - seg[:, 2]
    c = a * seg[:, 0] + b * seg[:, 1]
    weights = np.hypot(a, b)
    A = np.stack([a, b], axis=1) / weights[:, None]
    point, *_ = np.linalg.lstsq(A, c / weights, rcond=None)
    residual = np.abs(A @ point - c / weights)
    if not np.isfinite(point).all() or np.median(residual) > 0.05 * abs(point[1] or 1) + 50:
        return None  # lines don't really meet: no consistent keystone
    return float(point[0]), float(point[1])


def _focal_px(focal_35mm: int | None, w: int, h: int) -> float:
    """Focal length in pixels. 35mm-equivalent is measured against a 36mm-wide frame
    on the long side. Without EXIF, assume a phone's ~26mm wide angle."""
    return (focal_35mm or 26) / 36.0 * max(w, h)


def _homography(roll_deg: float, pitch_deg: float, f: float, w: int, h: int) -> np.ndarray:
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    t = math.radians(pitch_deg)
    # Undo the pitch: rotate the view back down (or up) around the x axis.
    Rx = np.array([[1, 0, 0], [0, math.cos(t), -math.sin(t)], [0, math.sin(t), math.cos(t)]])
    H = K @ Rx @ np.linalg.inv(K)
    # A measured lean of +x degrees is undone by turning the photo x degrees the
    # other way, which in OpenCV's counterclockwise convention is an angle of +x.
    R2 = cv2.getRotationMatrix2D((w / 2, h / 2), roll_deg, 1.0)
    roll = np.vstack([R2, [0, 0, 1]])
    H = H @ roll
    # Keep the result centered in the frame.
    corners = cv2.perspectiveTransform(np.array([[[0, 0]], [[w, 0]], [[w, h]], [[0, h]]], np.float64), H)
    cx, cy = corners[:, 0, 0].mean(), corners[:, 0, 1].mean()
    shift = np.array([[1, 0, w / 2 - cx], [0, 1, h / 2 - cy], [0, 0, 1]])
    return shift @ H


def _inner_rect(mask: np.ndarray) -> tuple[int, int, int, int]:
    """Shrinks the frame until no border row or column touches an empty corner."""
    small = 400 / max(mask.shape)
    m = cv2.resize(mask, None, fx=small, fy=small, interpolation=cv2.INTER_NEAREST) > 0
    y0, x0, y1, x1 = 0, 0, m.shape[0], m.shape[1]
    while y1 - y0 > 10 and x1 - x0 > 10:
        edges = {
            "top": m[y0, x0:x1].mean(), "bottom": m[y1 - 1, x0:x1].mean(),
            "left": m[y0:y1, x0].mean(), "right": m[y0:y1, x1 - 1].mean(),
        }
        worst = min(edges, key=edges.get)
        if edges[worst] == 1.0:
            break
        if worst == "top":
            y0 += 1
        elif worst == "bottom":
            y1 -= 1
        elif worst == "left":
            x0 += 1
        else:
            x1 -= 1
    return (math.ceil(x0 / small) + 1, math.ceil(y0 / small) + 1, int(x1 / small) - 1, int(y1 / small) - 1)

"""Straightens a photo: geometry only, the colors are never touched.

Three corrections, the way Lightroom's Upright works:
- roll: the camera was tilted sideways
- pitch (keystone): the camera pointed up or down, so things that stand upright
  (buildings, shelves, trunks, a train's door frames) converge towards the top
- yaw: the camera was turned sideways to a flat surface, so its horizontals
  converge towards one side. Correcting it makes the surface frontal. Not for a
  surface seen steeply (past about 35 degrees) or a corridor, where the converging
  lines are the picture

Two steps. estimate() makes a first guess from the photo's lines (roll from
horizontals and verticals, pitch from where the verticals meet). refine() then
fits all three angles at once by least squares: it moves the line segments it
found through the warp and makes the near-horizontal ones exactly horizontal and
the near-vertical ones exactly vertical. That gets within about 0.1 degree, which
no one can judge by eye on a preview. A photo with too few straight lines (trees,
people, sky) is not refined, since there is nothing reliable to fit, and a fit
whose lines still disagree by more than MAX_FIT_ERROR is dropped: no correction
beats a confident wrong one. A yaw pinned at its limit means a surface seen too
steeply to turn head-on; then only the verticals are fitted.

warp_full() returns the whole warped photo on a canvas big enough to hold it, plus
a mask of where the photo is. The compose stage crops from that, so a crop can
keep the top of a tower that a plain rectangle would cut. apply() is the safe
version: the largest rectangle with no empty corners.
"""

import math
from dataclasses import dataclass

import cv2
import numpy as np

MAX_ROLL = 10.0
MAX_PITCH = 30.0
MAX_YAW = 35.0
MIN_ROLL = 0.3  # below this it's not worth resampling the photo
MIN_LINES = 4
MIN_FIT_LINES = 12  # refine() needs at least this many straight lines to trust its fit
MAX_FIT_ERROR = 1.0  # median degrees left over; above it the fit is not trusted
NEAR_VERTICAL = 20.0  # degrees from vertical that still count as a vertical line
NEAR_HORIZONTAL = 15.0
DISAGREE = 1.0  # degrees: when the two line families disagree by more, trust the one with more line length
ANALYSIS_SIZE = 1200  # lines are found on a smaller copy, the warp is applied to the full photo
MAX_CANVAS_GROW = 1.6  # the warped canvas may have at most this much more area than the photo


@dataclass
class Straightening:
    roll_deg: float = 0.0
    pitch_deg: float = 0.0
    yaw_deg: float = 0.0
    lines: int = 0
    roll_from: str = "none"  # "horizontals", "verticals", "vanishing point", "both", "fit" or "none"
    fit_lines: tuple[int, int] = (0, 0)  # (horizontal, vertical) lines the fit used
    fit_error: float | None = None  # median angle left over on those lines, in degrees

    @property
    def changed(self) -> bool:
        return any((self.roll_deg, self.pitch_deg, self.yaw_deg))


def straighten(rgb: np.ndarray, keystone: bool, focal_35mm: int | None) -> tuple[np.ndarray, Straightening]:
    """rgb: HxWx3 uint8, upright. Returns the corrected image (cropped to remove the
    empty corners the warp leaves) and what was done."""
    result = estimate(rgb, keystone, focal_35mm)
    if not result.changed:
        return rgb, result
    return apply(rgb, result.roll_deg, result.pitch_deg, focal_35mm, result.yaw_deg), result


def estimate(rgb: np.ndarray, keystone: bool, focal_35mm: int | None, fit: bool = True) -> Straightening:
    """First guess from the lines, then the least-squares fit (unless fit=False)."""
    h, w = rgb.shape[:2]
    segments = find_segments(rgb)

    result = Straightening()
    verticals = _near_vertical(segments)
    horizontals = _near_horizontal(segments)
    result.lines = len(verticals) + len(horizontals)
    if result.lines < MIN_LINES:
        return result

    roll, result.roll_from = _roll(verticals, horizontals, w, h)
    if abs(roll) <= MAX_ROLL:
        result.roll_deg = round(roll, 2)

    if keystone and len(verticals) >= 2:
        rotated = _rotate_segments(verticals, result.roll_deg, w, h)
        vp = _vertical_vanishing_point(rotated)
        if vp is not None:
            # A camera pitched by theta puts the vertical vanishing point at
            # y = cy - f / tan(theta), so theta = atan(f / (cy - vy)).
            pitch = math.degrees(math.atan2(_focal_px(focal_35mm, w, h), h / 2 - vp[1]))
            pitch = pitch - 180 if pitch > 90 else pitch
            if abs(pitch) <= MAX_PITCH:
                result.pitch_deg = round(pitch, 2)

    if fit:
        free = ("roll", "pitch", "yaw") if keystone else ("roll",)
        fitted = refine(rgb, result.roll_deg, result.pitch_deg, 0.0, focal_35mm, free=free, segments=segments)
        if fitted is not None and abs(fitted.yaw_deg) >= MAX_YAW - 1:
            # Yaw pinned at its limit: a surface seen too steeply to turn head-on
            # (a tower from far to the side). Its diagonals are the picture; fix
            # only the verticals.
            fitted = refine(rgb, result.roll_deg, result.pitch_deg, 0.0, focal_35mm, free=free,
                            lines="verticals", segments=segments)
        if fitted is not None and fitted.fit_error <= MAX_FIT_ERROR:
            result.roll_deg, result.pitch_deg, result.yaw_deg = fitted.roll_deg, fitted.pitch_deg, fitted.yaw_deg
            result.roll_from, result.fit_lines, result.fit_error = "fit", fitted.fit_lines, fitted.fit_error
            # An angle no lines spoke for keeps nothing from the rough guess.
            if fitted.fit_lines[1] < 4:
                result.pitch_deg = 0.0
            if fitted.fit_lines[0] < 4:
                result.yaw_deg = 0.0
        elif fitted is not None:
            # The lines don't agree on any camera turn (branches, curves, a crowd).
            # Better no correction than a confident wrong one; the agent judges by eye.
            result.roll_deg = result.pitch_deg = result.yaw_deg = 0.0
            result.roll_from, result.fit_lines, result.fit_error = "none", fitted.fit_lines, fitted.fit_error

    # Too small to be worth resampling the photo.
    if abs(result.roll_deg) < MIN_ROLL:
        result.roll_deg = 0.0
    if abs(result.pitch_deg) < 0.5:
        result.pitch_deg = 0.0
    if abs(result.yaw_deg) < 0.5:
        result.yaw_deg = 0.0
    return result


def refine(rgb: np.ndarray, roll: float, pitch: float, yaw: float, focal_35mm: int | None,
           free: tuple[str, ...] = ("roll", "pitch", "yaw"), lines: str = "both",
           segments: np.ndarray | None = None) -> Straightening | None:
    """Least-squares fit of the angles in `free`, starting from the given ones.
    lines: "both", "horizontals" or "verticals", the lines that should come out
    straight. Returns None when there are too few lines to trust a fit."""
    from scipy.optimize import least_squares  # workers only, like OpenCV

    h, w = rgb.shape[:2]
    f = _focal_px(focal_35mm, w, h)
    seg = find_segments(rgb) if segments is None else segments
    if len(seg) < MIN_FIT_LINES:
        return None
    limits = {"roll": MAX_ROLL, "pitch": MAX_PITCH, "yaw": MAX_YAW}
    start = {"roll": roll, "pitch": pitch, "yaw": yaw}
    if not any(n in free for n in limits):
        return None
    use_h, use_v = lines in ("both", "horizontals"), lines in ("both", "verticals")

    def fit_from(begin: dict) -> tuple[dict, float, int, int] | None:
        """One fit from a starting point: the angles, the balanced error, and how
        many lines of each family it ended up straightening."""
        names = [n for n in ("roll", "pitch", "yaw") if n in free]
        base = dict(begin)

        def angles_of(x):
            p = dict(base, **dict(zip(names, x)))
            return _transformed_angles(seg, _rotation_homography(p["roll"], p["pitch"], p["yaw"], f, w, h))

        lo = [-limits[n] for n in names]
        hi = [limits[n] for n in names]
        x = np.clip(np.array([base[n] for n in names], float), lo, hi)
        # Wide net first, then only the lines that are almost straight, so the fit
        # isn't pulled by lines that were never meant to be level (a road, a slope).
        for threshold in (20.0, 10.0, 5.0):
            ah, av, length = angles_of(x)
            hz = use_h & (np.abs(ah) < threshold)
            vt = use_v & (np.abs(av) < threshold)
            if hz.sum() + vt.sum() < MIN_FIT_LINES:
                return None
            # Yaw is only pinned down by horizontals, pitch only by verticals.
            # Without enough of them the fit would wander, so they go back to the
            # guess (not to this start's offset) and stay there.
            for name, family in (("yaw", hz), ("pitch", vt)):
                if name in names and family.sum() < 4:
                    keep = names.index(name)
                    base[name] = float(np.clip(start[name], -limits[name], limits[name]))
                    names.pop(keep)
                    x = np.delete(x, keep)
                    lo.pop(keep)
                    hi.pop(keep)
            if not names:
                break
            # Each family counts the same in total, so forty window edges can't
            # outvote six floor lines.
            weight = np.sqrt(length / length.max())
            wh = weight[hz] / np.sqrt(max(hz.sum(), 1))
            wv = weight[vt] / np.sqrt(max(vt.sum(), 1))

            def residual(params):
                a, b, _ = angles_of(params)
                return np.concatenate([a[hz] * wh, b[vt] * wv])

            x = least_squares(residual, x, loss="soft_l1", f_scale=1.0, bounds=(lo, hi)).x
        ah, av, _ = angles_of(x)
        errs = [float(np.median(np.abs(a))) for a in (ah[hz], av[vt]) if len(a)]
        return dict(base, **dict(zip(names, x))), float(np.mean(errs)), int(hz.sum()), int(vt.sum())

    # Pitch and yaw trade off against roll, so one start can settle in the wrong
    # valley. A few starts around the guess, and the fit that straightens the
    # most lines best wins.
    starts = [start]
    if "pitch" in free or "yaw" in free:
        for dp in ((-12, 0, 12) if "pitch" in free else (0,)):
            for dy in ((-12, 0, 12) if "yaw" in free else (0,)):
                if dp or dy:
                    starts.append(dict(start, pitch=start["pitch"] + dp, yaw=start["yaw"] + dy))
    fits = [r for r in (fit_from(s) for s in starts) if r is not None]
    if not fits:
        return None
    most = max(nh + nv for _, _, nh, nv in fits)
    out, err, nh, nv = min((r for r in fits if r[2] + r[3] >= 0.8 * most), key=lambda r: r[1])
    hz_count, vt_count = nh, nv
    return Straightening(roll_deg=round(out["roll"], 2), pitch_deg=round(out["pitch"], 2), yaw_deg=round(out["yaw"], 2),
                         lines=len(seg), roll_from="fit", fit_lines=(hz_count, vt_count), fit_error=round(err, 2))


def warp_full(rgb: np.ndarray, roll_deg: float, pitch_deg: float, focal_35mm: int | None,
              yaw_deg: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """The whole warped photo on a canvas that holds all of it, and a mask that is
    255 where the photo is and 0 in the empty corners."""
    h, w = rgb.shape[:2]
    H = _rotation_homography(roll_deg, pitch_deg, yaw_deg, _focal_px(focal_35mm, w, h), w, h)
    H, cw, ch = _fit_canvas(H, w, h)
    warped = cv2.warpPerspective(rgb, H, (cw, ch), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=(128, 128, 128))
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), H, (cw, ch), flags=cv2.INTER_NEAREST)
    # Pull the mask in by a pixel so resampled edge pixels never count as photo.
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8))
    return warped, mask


def apply(rgb: np.ndarray, roll_deg: float, pitch_deg: float, focal_35mm: int | None, yaw_deg: float = 0.0) -> np.ndarray:
    """The warped photo cut to the largest rectangle with no empty corners."""
    if roll_deg == 0 and pitch_deg == 0 and yaw_deg == 0:
        return rgb
    warped, mask = warp_full(rgb, roll_deg, pitch_deg, focal_35mm, yaw_deg)
    x0, y0, x1, y1 = inner_rect(mask)
    return warped[y0:y1, x0:x1]


def find_segments(rgb: np.ndarray) -> np.ndarray:
    """Line segments in full-size coordinates. Contrast is evened out first, so
    lines in dark or hazy parts of a photo are found too."""
    h, w = rgb.shape[:2]
    scale = min(1.0, ANALYSIS_SIZE / max(h, w))
    small = cv2.resize(rgb, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else rgb
    gray = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY))
    return _segments(gray) / scale


def _transformed_angles(seg: np.ndarray, H: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each segment's tilt from horizontal and lean from vertical after the warp H."""
    pts = seg.reshape(-1, 1, 2).astype(np.float64)
    t = cv2.perspectiveTransform(pts, H).reshape(-1, 4)
    return _angle_from_horizontal(t), _angle_from_vertical(t), np.hypot(t[:, 2] - t[:, 0], t[:, 3] - t[:, 1])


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
    """Focal length in pixels. A 35mm-equivalent focal length is defined against the
    full-frame diagonal (43.27 mm), which also holds for a phone's 4:3 sensor. Without
    EXIF, assume a phone's ~26mm wide angle."""
    return (focal_35mm or 26) / 43.27 * math.hypot(w, h)


def _rotation_homography(roll_deg: float, pitch_deg: float, yaw_deg: float, f: float, w: int, h: int) -> np.ndarray:
    """Turns the camera back: first roll about the view axis, then pitch about the
    horizontal, then yaw about the true vertical. In that order a change of yaw never
    bends the verticals that pitch made upright, so each angle can be tuned on its own.
    Positive roll turns the photo counterclockwise, undoing a measured lean of the same
    sign; positive pitch undoes looking up; positive yaw undoes a surface whose right
    side is farther away."""
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    r, p, y = (math.radians(v) for v in (-roll_deg, pitch_deg, yaw_deg))
    Rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    Ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    return K @ Ry @ Rx @ Rz @ np.linalg.inv(K)


def _homography(roll_deg: float, pitch_deg: float, f: float, w: int, h: int, yaw_deg: float = 0.0) -> np.ndarray:
    """The warp kept centered in a frame of the same size (used by the synthetic test photos)."""
    H = _rotation_homography(roll_deg, pitch_deg, yaw_deg, f, w, h)
    corners = cv2.perspectiveTransform(np.array([[[0, 0]], [[w, 0]], [[w, h]], [[0, h]]], np.float64), H)
    cx, cy = corners[:, 0, 0].mean(), corners[:, 0, 1].mean()
    return np.array([[1, 0, w / 2 - cx], [0, 1, h / 2 - cy], [0, 0, 1]]) @ H


def _fit_canvas(H: np.ndarray, w: int, h: int) -> tuple[np.ndarray, int, int]:
    """Moves and scales the warp so the whole photo lands on the canvas, with the
    canvas at most MAX_CANVAS_GROW times the photo's area."""
    corners = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], float) @ H.T
    if (corners[:, 2] <= 0).any():
        raise ValueError("these angles turn part of the photo behind the camera")
    xy = corners[:, :2] / corners[:, 2:]
    x0, y0 = xy.min(axis=0)
    x1, y1 = xy.max(axis=0)
    bw, bh = x1 - x0, y1 - y0
    s = min(1.0, math.sqrt(MAX_CANVAS_GROW * w * h / (bw * bh)))
    move = np.array([[s, 0, -x0 * s], [0, s, -y0 * s], [0, 0, 1]])
    return move @ H, max(1, round(bw * s)), max(1, round(bh * s))


def inner_rect(mask: np.ndarray) -> tuple[int, int, int, int]:
    """Shrinks the frame until no border row or column touches an empty corner."""
    small = 400 / max(mask.shape)
    m = cv2.resize(mask, None, fx=small, fy=small, interpolation=cv2.INTER_AREA) > 250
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


def valid_fraction(mask: np.ndarray, x: int, y: int, w: int, h: int) -> float:
    """How much of a crop box is photo (1.0: no empty corner at all)."""
    region = mask[max(0, y):y + h, max(0, x):x + w]
    return float((region > 0).mean()) if region.size else 0.0

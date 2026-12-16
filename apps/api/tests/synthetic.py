"""Synthetic photos with known geometry, for the straighten and crop tests."""

import cv2
import numpy as np


def facade(w: int = 1600, h: int = 2000) -> np.ndarray:
    """A flat building front: window columns and floor lines, perfectly upright."""
    img = np.full((h, w, 3), 200, np.uint8)
    for x in range(150, w - 100, 130):
        cv2.rectangle(img, (x, 100), (x + 60, h - 100), (60, 60, 60), -1)
    for y in range(150, h - 100, 160):
        cv2.line(img, (100, y), (w - 100, y), (90, 90, 90), 6)
    return img


def tilted(img: np.ndarray, deg: float) -> np.ndarray:
    h, w = img.shape[:2]
    return cv2.warpAffine(img, cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0), (w, h), borderValue=(200, 200, 200))


def looking_up(img: np.ndarray, pitch_deg: float, roll_deg: float = 0.0, focal_35mm: int = 26) -> np.ndarray:
    """As if the camera pointed up at the building (and was tilted by roll_deg)."""
    from app.services.straighten import _focal_px, _homography

    h, w = img.shape[:2]
    H = _homography(roll_deg, -pitch_deg, _focal_px(focal_35mm, w, h), w, h)
    return cv2.warpPerspective(img, H, (w, h), borderValue=(200, 200, 200))


def corridor(vp=(1100, 560), w: int = 1800, h: int = 1200) -> np.ndarray:
    """Lines converging on one vanishing point, like a one-point perspective."""
    img = np.full((h, w, 3), 220, np.uint8)
    for t in np.linspace(0, 2 * np.pi, 24, endpoint=False):
        cv2.line(img, vp, (int(vp[0] + 2000 * np.cos(t)), int(vp[1] + 2000 * np.sin(t))), (40, 40, 40), 4)
    return img


def lean_of_verticals(img: np.ndarray) -> tuple[float, float]:
    """(median lean, spread between the 10th and 90th percentile), in degrees."""
    from app.services.straighten import _angle_from_vertical, _near_vertical, _segments

    a = _angle_from_vertical(_near_vertical(_segments(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY))))
    return float(np.median(a)), float(np.percentile(a, 90) - np.percentile(a, 10))


def from_the_side(img: np.ndarray, yaw_deg: float, pitch_deg: float = 0.0, focal_35mm: int = 26) -> np.ndarray:
    """As if the camera stood to one side of the facade (and pointed up by pitch_deg).
    A pure camera turn about the photo's center, not re-centered afterwards, so the
    straightening can undo it exactly."""
    from app.services.straighten import _focal_px, _rotation_homography

    h, w = img.shape[:2]
    H = np.linalg.inv(_rotation_homography(0, pitch_deg, yaw_deg, _focal_px(focal_35mm, w, h), w, h))
    return cv2.warpPerspective(img, H, (w, h), borderValue=(200, 200, 200))


def banded_facade(w: int = 1600, h: int = 2000) -> np.ndarray:
    """A facade with bold floor bands across the columns, so floors are found as
    long lines (the thin floor lines in facade() break at every column)."""
    img = np.full((h, w, 3), 200, np.uint8)
    for x in range(150, w - 100, 130):
        cv2.rectangle(img, (x, 100), (x + 60, h - 100), (90, 90, 90), -1)
    for y in range(150, h - 100, 160):
        cv2.rectangle(img, (100, y), (w - 100, y + 30), (20, 20, 20), -1)
    return img

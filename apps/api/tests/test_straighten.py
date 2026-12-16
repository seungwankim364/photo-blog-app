"""Straightening on synthetic photos where the right answer is known."""

import numpy as np
import pytest

from app.services.straighten import estimate, straighten
from tests.synthetic import facade, lean_of_verticals, looking_up, tilted


@pytest.mark.parametrize("deg", [4, -6, 1.5])
def test_roll_is_corrected(deg):
    out, how = straighten(tilted(facade(), deg), keystone=False, focal_35mm=26)
    assert how.roll_deg == pytest.approx(-deg, abs=0.2)
    median, spread = lean_of_verticals(out)
    assert abs(median) < 0.2 and spread < 0.2


def test_keystone_makes_verticals_parallel():
    photo = looking_up(facade(), pitch_deg=15)
    assert lean_of_verticals(photo)[1] > 5  # converging before

    out, how = straighten(photo, keystone=True, focal_35mm=26)
    assert how.pitch_deg > 5
    assert lean_of_verticals(out)[1] < 0.5  # parallel after


def test_roll_and_keystone_together():
    out, how = straighten(looking_up(facade(), pitch_deg=12, roll_deg=3), keystone=True, focal_35mm=26)
    median, spread = lean_of_verticals(out)
    assert abs(median) < 0.3 and spread < 0.5


def test_no_keystone_unless_asked():
    out, how = straighten(looking_up(facade(), pitch_deg=15), keystone=False, focal_35mm=26)
    assert how.pitch_deg == 0


def test_straight_photo_is_left_alone():
    img = facade()
    out, how = straighten(img, keystone=True, focal_35mm=26)
    assert not how.changed and out is img


def test_photo_without_lines_is_left_alone():
    flat = np.random.default_rng(0).integers(90, 110, (1200, 1600, 3)).astype(np.uint8)
    out, how = straighten(flat, keystone=True, focal_35mm=None)
    assert not how.changed and out.shape == flat.shape


def test_colors_are_not_changed():
    img = facade()
    out, _ = straighten(tilted(img, 3), keystone=False, focal_35mm=26)
    # Geometry only: the same palette (the facade's 3 tones), just moved around.
    assert abs(float(out.mean()) - float(img.mean())) < 6


# ---- real photos ----
# Synthetic facades have long vertical columns. Real ones often don't, which is how
# the first version rotated a level photo by 2.7 degrees.

from pathlib import Path

from PIL import Image

PHOTOS = Path(__file__).parent / "photos"


def _photo(name: str) -> np.ndarray:
    return np.array(Image.open(PHOTOS / name).convert("RGB"))


def _horizontal_tilt(img: np.ndarray) -> float:
    from app.services.straighten import _angle_from_horizontal, _near_horizontal, _segments, _weighted_median
    import cv2

    seg = _near_horizontal(_segments(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)))
    return _weighted_median(_angle_from_horizontal(seg), seg)


def test_otaru_is_not_rotated():
    """Shot looking up at a brick storefront in the snow. The photo is level
    (brick rows at 0.1 degrees). Only a few short door edges are vertical, and they
    converge because of the angle, which the first version mistook for roll."""
    how = estimate(_photo("otaru-kitakaro.jpg"), keystone=True, focal_35mm=26)
    assert abs(how.roll_deg) < 0.5
    assert 10 < how.pitch_deg < 19


def test_otaru_comes_out_level():
    img = _photo("otaru-kitakaro.jpg")
    out, _ = straighten(img, keystone=True, focal_35mm=26)
    assert abs(_horizontal_tilt(out)) < 0.5


def test_looking_up_alone_is_not_roll():
    # Converging verticals without any camera roll: nothing to rotate.
    how = estimate(looking_up(facade(), pitch_deg=15), keystone=False, focal_35mm=26)
    assert how.roll_deg == 0

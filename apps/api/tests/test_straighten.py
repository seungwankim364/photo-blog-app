"""Straightening on synthetic photos where the right answer is known."""

import numpy as np
import pytest

from app.services.straighten import straighten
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

"""Straightening on synthetic photos where the right answer is known."""

import numpy as np
import pytest

from app.services.straighten import estimate, inner_rect, refine, straighten, valid_fraction, warp_full
from tests.synthetic import banded_facade, facade, from_the_side, lean_of_verticals, looking_up, tilted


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
    # Geometry only: the same palette (the facade's 3 tones), just moved around,
    # and none of the canvas's gray fill.
    assert abs(float(out.mean()) - float(img.mean())) < 10
    assert (np.abs(out.astype(int) - 128).max(axis=2) < 4).mean() < 0.001


# ---- real photos ----
# Synthetic facades have long vertical columns. Real ones often don't, which is how
# the first version rotated a level photo by 2.7 degrees.

from pathlib import Path

from PIL import Image, ImageOps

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
    converge because of the angle, which the first version mistook for a 2.7 degree
    roll. The camera roll the fit finds is under a degree, and the result is level
    (test_otaru_comes_out_level)."""
    how = estimate(_photo("otaru-kitakaro.jpg"), keystone=True, focal_35mm=26)
    assert abs(how.roll_deg) < 1.2 and how.fit_error < 0.5
    assert 10 < how.pitch_deg < 19


def test_otaru_comes_out_level():
    img = _photo("otaru-kitakaro.jpg")
    out, _ = straighten(img, keystone=True, focal_35mm=26)
    assert abs(_horizontal_tilt(out)) < 0.5


def test_looking_up_alone_is_not_roll():
    # Converging verticals without any camera roll: nothing to rotate.
    how = estimate(looking_up(facade(), pitch_deg=15), keystone=False, focal_35mm=26)
    assert how.roll_deg == 0


def _level(img) -> float:
    """How far the facade's horizontal edges are from level, at worst."""
    from app.services.straighten import find_segments, _angle_from_horizontal

    segs = find_segments(img)
    angles = _angle_from_horizontal(segs)
    angles = angles[np.abs(angles) < 15]
    return max(abs(np.percentile(angles, 10)), abs(np.percentile(angles, 90)))


def test_yaw_makes_a_facade_shot_from_the_side_frontal():
    photo = from_the_side(banded_facade(), yaw_deg=18)
    assert _level(photo) > 3  # the floors run downhill toward the far side

    how = estimate(photo, keystone=True, focal_35mm=26)
    assert how.yaw_deg == pytest.approx(18, abs=0.3)
    canvas, mask = warp_full(photo, how.roll_deg, how.pitch_deg, 26, yaw_deg=how.yaw_deg)
    x0, y0, x1, y1 = inner_rect(mask)
    out = canvas[y0:y1, x0:x1]
    assert _level(out) < 0.5
    assert abs(lean_of_verticals(out)[0]) < 0.5


@pytest.mark.parametrize("yaw, pitch", [(-10, 12), (15, 8), (-20, 15)])
def test_refine_finds_pitch_and_yaw_together(yaw, pitch):
    """Pitch and yaw both bend the lines, and one start can settle on a roll that
    fixes only one family. The fit finds the real camera turn from a cold start."""
    photo = from_the_side(banded_facade(), yaw_deg=yaw, pitch_deg=pitch)
    fit = refine(photo, 0, 0, 0, 26, free=("roll", "pitch", "yaw"))
    assert fit is not None and fit.fit_error < 0.1
    assert (fit.pitch_deg, fit.yaw_deg) == (pytest.approx(pitch, abs=0.3), pytest.approx(yaw, abs=0.3))
    assert abs(fit.roll_deg) < 0.3


def test_refine_gives_up_without_lines():
    flat = np.full((800, 600, 3), 120, np.uint8)
    assert refine(flat, 0, 0, 0, 26, free=("roll",)) is None


def test_full_canvas_keeps_everything_and_marks_the_empty_part():
    photo = facade()
    canvas, mask = warp_full(photo, 0, 20, 26)
    h, w = photo.shape[:2]
    assert canvas.shape[:2] == mask.shape
    assert mask.mean() / 255 < 0.97  # the keystone leaves empty corners
    assert canvas.shape[0] * canvas.shape[1] <= 1.6 * w * h * 1.01  # give or take rounding
    x0, y0, x1, y1 = inner_rect(mask)
    assert valid_fraction(mask, x0, y0, x1 - x0, y1 - y0) > 0.998
    assert valid_fraction(mask, 0, 0, w // 4, h // 4) < 0.9  # a top corner is mostly empty


def test_yaw_stays_put_without_horizontals():
    """Only vertical lines (tree trunks, poles): nothing tells yaw apart from roll,
    so the fit leaves yaw at the guess instead of inventing one."""
    trunks = np.full((2000, 1600, 3), 200, np.uint8)
    for x in range(150, 1500, 130):
        trunks[100:1900, x:x + 60] = 70
    fit = refine(tilted(trunks, 3), 0, 0, 0, 26, free=("roll", "pitch", "yaw"))
    assert fit is not None and fit.fit_lines[0] == 0
    assert fit.yaw_deg == 0 and fit.roll_deg == pytest.approx(-3, abs=0.3)


# ---- the photographer's own edits (tests/photos/style/) ----

STYLE = Path(__file__).parent / "photos" / "style"


def _style(name: str) -> np.ndarray:
    with Image.open(STYLE / f"{name}-before.jpg") as img:
        return np.asarray(ImageOps.exif_transpose(img).convert("RGB"))


def test_shelf_wall_from_the_side_is_turned_head_on():
    how = estimate(_style("macwall"), keystone=True, focal_35mm=None)
    assert how.yaw_deg == pytest.approx(21, abs=2) and how.pitch_deg == pytest.approx(6, abs=2)


def test_steep_facade_keeps_its_diagonals():
    """A tower seen about 57 degrees to the side: turning it head-on would pin yaw at
    its limit, so only the verticals are fitted."""
    how = estimate(_style("tower"), keystone=True, focal_35mm=None)
    assert how.yaw_deg == 0 and how.pitch_deg > 5 and how.fit_lines[0] == 0


def test_louvers_are_not_tilt():
    how = estimate(_style("louver"), keystone=True, focal_35mm=None)
    assert abs(how.roll_deg) < 0.7 and abs(how.pitch_deg) < 2.5 and abs(how.yaw_deg) < 2


def test_a_fit_the_lines_disagree_on_is_dropped():
    """Forest: branches and curved trunks give lines that fit no camera turn. No
    correction (the agent judges by eye) instead of a confident wrong one."""
    how = estimate(_style("forest"), keystone=True, focal_35mm=None)
    assert how.roll_from == "none" and (how.roll_deg, how.pitch_deg, how.yaw_deg) == (0, 0, 0)
    assert how.fit_error > 1.0

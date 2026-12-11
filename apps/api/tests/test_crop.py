"""Crop suggestions on synthetic photos."""

from app.services.crop import RATIO, _iou, suggest_crops
from tests.synthetic import corridor, facade


def test_crops_are_4_by_5_and_inside_the_photo():
    img = facade(1600, 1200)
    for c in suggest_crops(img, "architecture"):
        assert abs(c.w / c.h - RATIO) < 0.01
        assert c.x >= 0 and c.y >= 0 and c.x + c.w <= 1600 and c.y + c.h <= 1200


def test_one_point_perspective_is_centered():
    best = suggest_crops(corridor(vp=(1100, 560)), "architecture")[0]
    assert abs((best.x + best.w / 2) - 1100) < 60
    assert best.scores["center"] > 0.9


def test_suggestions_are_different_from_each_other():
    crops = suggest_crops(corridor(), "architecture")
    assert len(crops) == 3
    assert all(_iou(a, b) < 0.7 for i, a in enumerate(crops) for b in crops[i + 1:])
    assert crops[0].score >= crops[1].score >= crops[2].score


def test_every_category_works():
    for category in ("architecture", "nature", "art", "daily", None):
        assert suggest_crops(facade(1200, 900), category)

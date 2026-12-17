"""Fill and erase with a fake Stability AI on Bedrock: only empty or erased pixels
change, Stability's size limits are kept, and the pipeline records what was made up."""

import base64
import io
import json

import numpy as np
import pytest
from PIL import Image

from app.agents.compose_agent import ComposeAgent
from app.services.fill import MAX_ASPECT, MAX_PIXELS, FillError, Filler, fill_share
from app.services.straighten import warp_full
from tests.test_agents import EDGES, OTARU, ScriptedModel, texts, tool_use

GREEN = (0, 200, 0)
BLUE = (30, 60, 200)


def _decode(b64: str) -> np.ndarray:
    with Image.open(io.BytesIO(base64.b64decode(b64))) as img:
        return np.asarray(img)


class FakeStability:
    """Erase paints the mask green; outpaint returns the grown image with blue
    around the input. Both answer at the size they were sent, like the real ones."""

    def __init__(self, fail: bool = False):
        self.calls: list[tuple[str, dict]] = []
        self.fail = fail

    def invoke_model(self, modelId: str, body: str) -> dict:
        req = json.loads(body)
        self.calls.append((modelId, req))
        img = _decode(req["image"])
        if self.fail:
            return {"body": io.BytesIO(json.dumps({"images": [None], "finish_reasons": ["CONTENT_FILTERED"]}).encode())}
        if "erase" in modelId:
            out = img.copy()
            out[_decode(req["mask"]) > 127] = GREEN
        else:
            h, w = img.shape[:2]
            out = np.zeros((h + req["up"] + req["down"], w + req["left"] + req["right"], 3), np.uint8)
            out[:] = BLUE
            out[req["up"]:req["up"] + h, req["left"]:req["left"] + w] = img
        buf = io.BytesIO()
        Image.fromarray(out).save(buf, "PNG")
        return {"body": io.BytesIO(json.dumps({"images": [base64.b64encode(buf.getvalue()).decode()]}).encode())}


def filler(fake=None) -> Filler:
    return Filler(fake or FakeStability(), "us.stability.stable-image-erase-object-v1:0",
                  "us.stability.stable-outpaint-v1:0")


def _keystone():
    return warp_full(OTARU, 0, 20, 26)  # strong keystone: gray wedges at the top


def test_only_the_empty_canvas_is_generated():
    canvas, mask = _keystone()
    h, w = mask.shape
    box = (0, 0, w // 2, h // 2)  # the top-left corner, half of it gray
    got = filler().fill(canvas, mask, box)
    photo = mask[:h // 2, :w // 2] >= 128
    made = got.mask > 0
    assert made[~photo].all()  # every gray pixel filled
    # Photo pixels stay exactly the same, apart from the thin seam the warp blended.
    untouched = photo & ~made
    assert np.array_equal(got.rgb[untouched], canvas[:h // 2, :w // 2][untouched])
    assert (made & photo).mean() < 0.02
    assert (got.rgb[~photo] == GREEN).all()
    assert not got.outpainted and got.fraction == pytest.approx(made.mean())


def test_a_crop_that_is_all_photo_costs_no_call():
    fake = FakeStability()
    canvas, mask = _keystone()
    h, w = mask.shape
    got = filler(fake).fill(canvas, mask, (w // 3, h // 2, w // 3, h // 3))
    assert fake.calls == [] and got.fraction == 0


def test_erase_boxes_are_filled_and_nothing_else():
    fake = FakeStability()
    full = np.full(OTARU.shape[:2], 255, np.uint8)
    got = filler(fake).fill(OTARU, full, (100, 100, 600, 800), erase=[(150, 700, 80, 150)])
    assert got.erased == 1
    assert (got.rgb[600:750, 50:130] == GREEN).all()  # the box, in crop coordinates
    assert np.array_equal(got.rgb[:500], OTARU[100:600, 100:700])
    assert got.mask.sum() // 255 == 80 * 150


def test_past_the_canvas_is_outpainted_with_the_prompt():
    fake = FakeStability()
    full = np.full(OTARU.shape[:2], 255, np.uint8)
    h, w = full.shape
    box = (-50, -80, w // 2, h // 2)
    got = filler(fake).fill(OTARU, full, box, prompt="clear blue sky")
    assert got.outpainted and got.rgb.shape == (h // 2, w // 2, 3)
    model, req = fake.calls[-1]
    assert "outpaint" in model and req["prompt"] == "clear blue sky"
    assert (req["left"], req["up"], req["right"], req["down"]) == (50, 80, 0, 0)
    assert (got.rgb[:80] == BLUE).all() and (got.mask[:80] == 255).all()
    assert np.array_equal(got.rgb[80:, 50:], OTARU[:h // 2 - 80, :w // 2 - 50])


def test_big_crops_are_sent_within_stabilitys_limits():
    fake = FakeStability()
    big = np.zeros((4000, 3000, 3), np.uint8)
    valid = np.full((4000, 3000), 255, np.uint8)
    valid[:200, :200] = 0
    got = filler(fake).fill(big, valid, (0, 0, 3000, 4000))
    sent = _decode(fake.calls[0][1]["image"])
    assert sent.shape[0] * sent.shape[1] <= MAX_PIXELS
    assert got.rgb.shape == (4000, 3000, 3) and (got.rgb[:150, :150] == GREEN).all()


def test_a_very_tall_crop_is_erased_in_pieces_within_the_aspect_limit():
    fake = FakeStability()
    tall = np.zeros((3000, 900, 3), np.uint8)
    valid = np.full((3000, 900), 255, np.uint8)
    valid[:100] = 0
    valid[-100:] = 0
    got = filler(fake).fill(tall, valid, (0, 0, 900, 3000))
    for _, req in fake.calls:
        h, w = _decode(req["image"]).shape[:2]
        assert max(h, w) / min(h, w) <= MAX_ASPECT
    assert (got.rgb[:90] == GREEN).all() and (got.rgb[-90:] == GREEN).all()


def test_a_refused_fill_raises():
    canvas, mask = _keystone()
    with pytest.raises(FillError, match="CONTENT_FILTERED"):
        filler(FakeStability(fail=True)).fill(canvas, mask, (0, 0, 300, 300))


def test_fill_share_counts_gray_and_past_the_canvas():
    valid = np.full((100, 100), 255, np.uint8)
    valid[:, :10] = 0
    assert fill_share(valid, (0, 0, 100, 100)) == pytest.approx(0.1)
    assert fill_share(valid, (50, -50, 50, 100)) == pytest.approx(0.5)


# ---- the compose agent with fill on ----

def _church_like():
    canvas, mask = _keystone()
    return canvas, mask


def test_with_fill_a_crop_may_keep_some_gray_but_must_say_what_goes_there():
    canvas, mask = _church_like()
    # The whole top: a little gray in the corners.
    whole = {"x": 5, "y": 0, "w": 90, "h": 100, "ratio": "4:5", "reason": "The whole storefront.", "edges": EDGES}
    model = ScriptedModel(
        [tool_use("preview_crops", crops=[whole])],
        [tool_use("finish", crops=[whole])],                                   # no fill_prompt
        [tool_use("finish", crops=[{**whole, "fill_prompt": "snowy sky"}])],
    )
    d = ComposeAgent(model, "m", fill_max_share=0.1).decide(canvas, category="architecture", mask=mask)
    assert "will be generated" in texts(model.tool_results(1)[0])
    assert "fill_prompt" in texts(model.tool_results(2)[0])
    c = d.crops[0]
    assert d.method == "agent" and c.fill_prompt == "snowy sky" and 0 < c.fill_share <= 0.1


def test_without_fill_the_same_crop_is_refused():
    canvas, mask = _church_like()
    whole = {"x": 0, "y": 0, "w": 100, "h": 100, "ratio": "4:5", "reason": "r", "edges": EDGES}
    inside = {"x": 25, "y": 30, "w": 50, "h": 60, "ratio": "4:5", "reason": "r", "edges": EDGES}
    model = ScriptedModel([tool_use("preview_crops", crops=[whole])], [tool_use("finish", crops=[inside])])
    ComposeAgent(model, "m").decide(canvas, category="architecture", mask=mask)
    assert model.tool_results(1)[0]["status"] == "error"
    assert "erase" not in json.dumps(model.requests[0]["toolConfig"])  # no erase or fill_prompt offered


def test_erase_boxes_must_be_inside_the_crop():
    model = ScriptedModel(
        [tool_use("finish", crops=[{"x": 20, "y": 20, "w": 50, "h": 50, "ratio": "1:1", "reason": "r", "edges": EDGES,
                                    "erase": [{"x": 5, "y": 5, "w": 5, "h": 5, "what": "a sign"}]}])],
        [tool_use("finish", crops=[{"x": 20, "y": 20, "w": 50, "h": 50, "ratio": "1:1", "reason": "r", "edges": EDGES,
                                    "erase": [{"x": 30, "y": 60, "w": 4, "h": 8, "what": "half a person"}]}])],
    )
    d = ComposeAgent(model, "m", fill_max_share=0.1).decide(OTARU, category="architecture")
    assert "inside the crop" in texts(model.tool_results(1)[0])
    (ex, ey, ew, eh, what), = d.crops[0].erase
    assert what == "half a person" and d.crops[0].fill_share > 0

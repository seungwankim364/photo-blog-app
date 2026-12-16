"""The agents with a scripted model: the loop, the tools, the limits, the fallbacks.
No Bedrock calls. The request shape is checked against botocore's own Converse
schema, so a malformed request fails here, not on AWS."""

import io
import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.agents.bedrock import Tool, run_agent, text
from app.agents.classify_agent import ClassifyAgent
from app.agents.compose_agent import RATIOS, ComposeAgent, snap
from app.agents.straighten_agent import StraightenAgent
from app.services.straighten import estimate, valid_fraction, warp_full
from tests.fake_model import ScriptedModel, images, texts, tool_use

OTARU = np.array(Image.open(Path(__file__).parent / "photos" / "otaru-kitakaro.jpg").convert("RGB"))


def _tilt(result) -> float:
    """The middle third's horizontal tilt from a try's measurements."""
    return float(re.search(r"middle ([+-][\d.]+)°", texts(result)).group(1))


def _agent(model, **kw):
    return StraightenAgent(model, "m", **kw)


def _decide(model, keystone=True, **kw):
    return _agent(model, **kw).decide(OTARU, category="architecture" if keystone else "daily", keystone=keystone,
                                      focal_35mm=26, estimate=estimate(OTARU, keystone=keystone, focal_35mm=26))


# ---- straighten agent ----

def test_straighten_agent_checks_its_own_work():
    """It first tries the old mistake by hand (2.68° roll, no fit), sees the brick
    rows tilt in the measurements, then lets the line fit finish the job."""
    model = ScriptedModel(
        [tool_use("try_correction", roll_deg=2.68, pitch_deg=14.4, yaw_deg=0, fit="off")],
        [tool_use("try_correction", roll_deg=0, pitch_deg=14.4, yaw_deg=0, fit="both")],
        lambda messages: [tool_use("finish", **_reported(messages), reason="Brick rows level, door frames upright.")],
    )
    d = _decide(model)

    assert d.method == "agent" and d.reason.startswith("Brick rows")
    assert abs(d.roll_deg) < 1.2 and 12 < d.pitch_deg < 18
    assert d.log["turns"] == 3 and d.log["input_tokens"] == 3000
    by_hand, fitted = model.tool_results(1)[0], model.tool_results(2)[0]
    assert abs(_tilt(by_hand)) > 2 and abs(_tilt(fitted)) < 0.5  # the numbers tell it which one is level
    assert "Fit on" in texts(fitted) and "Fit on" not in texts(by_hand)
    assert images(fitted)[0][:2] == b"\xff\xd8"  # a JPEG preview comes back
    first = model.requests[0]["messages"][0]["content"]
    assert "Estimate (fitted to" in first[0]["text"]
    assert model.requests[0]["toolConfig"]["toolChoice"] == {"any": {}}


def _reported(messages) -> dict:
    """The angles the last try reported, as the model would copy them."""
    last = " ".join(b["text"] for r in messages[-1]["content"] for b in r["toolResult"]["content"] if "text" in b)
    roll, pitch, yaw = (float(v) for v in re.search(
        r"roll ([+-][\d.]+)°, pitch ([+-][\d.]+)°, yaw ([+-][\d.]+)°", last).groups())
    return {"roll_deg": roll, "pitch_deg": pitch, "yaw_deg": yaw}


def test_no_pitch_or_yaw_unless_a_building():
    model = ScriptedModel([tool_use("finish", roll_deg=1, pitch_deg=12, yaw_deg=8, reason="x")])
    d = _decide(model, keystone=False)
    assert (d.roll_deg, d.pitch_deg, d.yaw_deg) == (1, 0, 0)
    assert "Perspective correction is off" in model.requests[0]["messages"][0]["content"][0]["text"]


def test_angles_are_clamped():
    model = ScriptedModel([tool_use("finish", roll_deg=40, pitch_deg=-60, yaw_deg=90, reason="x")])
    d = _decide(model)
    assert (d.roll_deg, d.pitch_deg, d.yaw_deg) == (10, -30, 35)


def test_out_of_turns_uses_the_last_try():
    model = ScriptedModel(*[[tool_use("try_correction", roll_deg=0.5, pitch_deg=12, yaw_deg=0, fit="off")]] * 3)
    d = _decide(model, max_turns=3)
    assert (d.roll_deg, d.pitch_deg, d.yaw_deg, d.method) == (0.5, 12, 0, "agent")
    assert d.log["finished"] is False


def test_bad_tool_input_goes_back_to_the_model():
    model = ScriptedModel(
        [tool_use("try_correction", roll_deg="level", pitch_deg=0, yaw_deg=0, fit="both")],
        [tool_use("try_correction", roll_deg=0, pitch_deg=0, yaw_deg=0, fit="sideways")],
        [tool_use("finish", roll_deg=0, pitch_deg=0, yaw_deg=0, reason="ok")],
    )
    _decide(model)
    assert "must be numbers" in texts(model.tool_results(1)[0])
    assert model.tool_results(2)[0]["status"] == "error" and "fit must be" in texts(model.tool_results(2)[0])


def test_fit_is_skipped_without_lines():
    flat = np.random.default_rng(0).integers(90, 110, (800, 600, 3)).astype(np.uint8)
    model = ScriptedModel(
        [tool_use("try_correction", roll_deg=2, pitch_deg=0, yaw_deg=0, fit="both")],
        [tool_use("finish", roll_deg=2, pitch_deg=0, yaw_deg=0, reason="Leveled by the pole.")],
    )
    d = StraightenAgent(model, "m").decide(flat, category="nature", keystone=False, focal_35mm=26,
                                           estimate=estimate(flat, keystone=False, focal_35mm=26))
    assert "Fit skipped" in texts(model.tool_results(1)[0])
    assert d.roll_deg == 2  # its own number, by eye


def test_preview_shows_the_whole_warp_and_what_a_clean_crop_keeps():
    model = ScriptedModel(
        [tool_use("try_correction", roll_deg=0, pitch_deg=20, yaw_deg=0, fit="off")],
        [tool_use("finish", roll_deg=0, pitch_deg=20, yaw_deg=0, reason="x")],
    )
    _decide(model)
    result = model.tool_results(1)[0]
    keeps = int(re.search(r"keep up to (\d+)%", texts(result)).group(1))
    assert 40 < keeps < 100
    with Image.open(io.BytesIO(images(result)[0])) as img:
        assert img.width > 768  # the whole canvas, wider than the photo after the warp


# ---- compose agent ----

@pytest.mark.parametrize("ratio", list(RATIOS))
@pytest.mark.parametrize("box", [
    {"x": 30, "y": 50, "w": 40, "h": 40},
    {"x": 0, "y": 0, "w": 100, "h": 30},
    {"x": 90, "y": 90, "w": 30, "h": 50},   # runs off the corner: moved back inside
    {"x": 0, "y": 0, "w": 100, "h": 100},
])
def test_snap_makes_the_exact_ratio_inside(box, ratio):
    x, y, w, h = snap(box, 900, 1200, RATIOS[ratio])
    assert abs(w / h - RATIOS[ratio]) < 0.01
    assert x >= 0 and y >= 0 and x + w <= 900 and y + h <= 1200


EDGES = {"top": "brick wall", "right": "wall beside the lamp", "bottom": "snow", "left": "wall beside the lamp"}


def test_compose_agent_previews_then_finishes():
    canvas, mask = warp_full(OTARU, 0, 14.4, 26)
    door = {"x": 22, "y": 50, "w": 56, "h": 45, "ratio": "1:1", "reason": "The door whole, centered.", "edges": EDGES}
    tall = {"x": 20, "y": 14, "w": 60, "h": 82, "ratio": "3:4", "reason": "Wall, sign and door.", "edges": EDGES}
    detail = {"x": 30, "y": 15, "w": 40, "h": 30, "ratio": "4:3", "reason": "The lamp on the bricks.", "edges": EDGES}
    no_edges = {k: v for k, v in door.items() if k != "edges"}
    model = ScriptedModel(
        [tool_use("preview_crops", crops=[door, tall, detail])],
        [tool_use("finish", crops=[no_edges])],      # must say what the edges cross
        [tool_use("finish", crops=[door, tall, detail])],
    )
    d = ComposeAgent(model, "m").decide(canvas, category="architecture", mask=mask)

    assert d.method == "agent" and [c.ratio for c in d.crops] == ["1:1", "3:4", "4:3"]
    assert d.crops[0].edges == EDGES
    for c in d.crops:
        assert abs(c.w / c.h - RATIOS[c.ratio]) < 0.01
        assert valid_fraction(mask, c.x, c.y, c.w, c.h) > 0.99  # no empty canvas inside
    previews = model.tool_results(1)[0]
    assert len(images(previews)) == 4  # where they are, then each crop
    assert "Crop 2, 3:4, as published" in texts(previews)
    assert "what each edge" in texts(model.tool_results(2)[0])


def test_crops_into_the_empty_canvas_are_refused():
    canvas, mask = warp_full(OTARU, 0, 20, 26)  # strong keystone: empty top corners
    corner = {"x": 0, "y": 0, "w": 30, "h": 30, "ratio": "1:1", "reason": "r", "edges": EDGES}
    model = ScriptedModel(
        [tool_use("preview_crops", crops=[corner])],
        [tool_use("finish", crops=[{**corner, "x": 35, "y": 40}])],
    )
    d = ComposeAgent(model, "m").decide(canvas, category="architecture", mask=mask)
    refused = model.tool_results(1)[0]
    assert refused["status"] == "error" and "empty gray canvas" in texts(refused)
    assert d.method == "agent"


def test_compose_agent_with_no_usable_crop_gives_nothing():
    crop = {"x": 0, "y": 0, "w": 50, "h": 50, "ratio": "16:9", "reason": "r"}
    model = ScriptedModel(*[[tool_use("preview_crops", crops=[crop])]] * 2)
    d = ComposeAgent(model, "m", max_turns=2).decide(OTARU, category="architecture")
    assert d.method == "rules" and d.crops == []


# ---- classify agent ----

def test_classify_agent_only_takes_real_categories():
    model = ScriptedModel(
        [tool_use("set_category", category="buildings", confidence=0.9, reason="x")],
        [tool_use("set_category", category="architecture", confidence=0.9, reason="A storefront facade.")],
    )
    d = ClassifyAgent(model, "fast").decide(Image.fromarray(OTARU), "daily", 0.4)
    assert (d.category, d.confidence) == ("architecture", 0.9)
    assert "daily (40% sure)" in model.requests[0]["messages"][0]["content"][0]["text"]


# ---- the requests are valid Converse calls ----

def test_requests_match_the_converse_schema():
    """botocore validates parameters against the real Converse API model before
    sending. Stubber replaces only the network part."""
    import boto3
    from botocore.stub import Stubber

    client = boto3.client("bedrock-runtime", region_name="ap-northeast-2", aws_access_key_id="x", aws_secret_access_key="x")
    scripted = ScriptedModel(
        [tool_use("try_correction", roll_deg=0, pitch_deg=14, yaw_deg=0, fit="both")],
        [tool_use("finish", roll_deg=0, pitch_deg=14, yaw_deg=0, reason="level")],
    )

    class Checked:
        def converse(self, **kwargs):
            response = scripted.converse(**kwargs)
            with Stubber(client) as stub:
                stub.add_response("converse", {**response, "metrics": {"latencyMs": 1}})
                client.converse(**kwargs)  # raises ParamValidationError if the shape is wrong
            return response

    StraightenAgent(Checked(), "global.anthropic.claude-sonnet-4-6").decide(
        OTARU, category="architecture", keystone=True, focal_35mm=26,
        estimate=estimate(OTARU, keystone=True, focal_35mm=26))
    assert len(scripted.requests) == 2


def test_loop_reminds_a_model_that_answers_in_text():
    class Chatty:
        calls = 0

        def converse(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return {"output": {"message": {"role": "assistant", "content": [{"text": "Looks level to me."}]}}, "usage": {}}
            return {"output": {"message": {"role": "assistant", "content": [
                {"toolUse": {"toolUseId": "a", "name": "done", "input": {}}}]}}, "usage": {}}

    run = run_agent(Chatty(), "m", "sys", [text("hi")], [Tool("done", "d", {"type": "object"}, lambda a: None, final=True)], 3)
    assert run.final == {} and run.turns == 2


def test_a_crop_that_grazes_the_gray_is_pulled_in_not_refused():
    """arch_1 on Dec 16: a finish refused over 0.2% of gray cost the last turns, and
    the run ended with no crops at all."""
    canvas, mask = warp_full(OTARU, 0, 20, 26)  # strong keystone: empty top corners
    h, w = mask.shape
    # A square in the top left that clips the empty corner by about 1.5%.
    graze = {"x": 4, "y": 0, "w": 40, "h": 40 * w / h, "ratio": "1:1", "reason": "r", "edges": EDGES}
    model = ScriptedModel([tool_use("finish", crops=[graze])])
    d = ComposeAgent(model, "m").decide(canvas, category="architecture", mask=mask)
    assert d.method == "agent" and len(d.crops) == 1
    c = d.crops[0]
    assert valid_fraction(mask, c.x, c.y, c.w, c.h) >= 0.998 and c.w == c.h
    assert "made" in d.log["adjusted"][0]


def test_near_duplicate_crops_are_dropped_not_refused():
    a = {"x": 20, "y": 14, "w": 60, "h": 80, "ratio": "3:4", "reason": "a", "edges": EDGES}
    b = {**a, "x": 21, "reason": "b"}
    model = ScriptedModel([tool_use("finish", crops=[a, b])])
    d = ComposeAgent(model, "m").decide(OTARU, category="architecture")
    assert [c.reason for c in d.crops] == ["a"]
    assert "nearly the same as crop 1" in d.log["adjusted"][0]


def test_out_of_turns_keeps_the_last_proposed_crops():
    crop = {"x": 20, "y": 14, "w": 60, "h": 80, "ratio": "3:4", "reason": "Wall and door."}
    model = ScriptedModel(*[[tool_use("preview_crops", crops=[crop])]] * 2)
    d = ComposeAgent(model, "m", max_turns=2).decide(OTARU, category="architecture")
    assert d.method == "agent" and d.log["fallback"] == "last proposed crops"
    assert d.crops[0].reason == "Wall and door." and d.crops[0].edges["top"] == ""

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
from app.agents.compose_agent import ComposeAgent, snap
from app.agents.straighten_agent import StraightenAgent
from app.services.crop import RATIO
from app.services.straighten import apply, estimate
from tests.fake_model import ScriptedModel, images, texts, tool_use

OTARU = np.array(Image.open(Path(__file__).parent / "photos" / "otaru-kitakaro.jpg").convert("RGB"))


def _tilt(result) -> float:
    return float(re.search(r"median tilt ([+-][\d.]+)", texts(result)).group(1))


# ---- straighten agent ----

def test_straighten_agent_checks_its_own_work():
    """It first repeats the old mistake (2.68° roll), sees the brick rows tilt in the
    preview measurements, and corrects to 0."""
    model = ScriptedModel(
        [tool_use("try_correction", roll_deg=2.68, pitch_deg=14.4)],
        [tool_use("try_correction", roll_deg=0, pitch_deg=14.4)],
        [tool_use("finish", roll_deg=0, pitch_deg=14.4, reason="Brick rows are level and the door frames are upright.")],
    )
    agent = StraightenAgent(model, "test-model")
    d = agent.decide(OTARU, category="architecture", keystone=True, focal_35mm=26,
                     estimate=estimate(OTARU, keystone=True, focal_35mm=26))

    assert (d.roll_deg, d.pitch_deg, d.method) == (0, 14.4, "agent")
    assert d.reason.startswith("Brick rows")
    assert d.log["turns"] == 3 and d.log["input_tokens"] == 3000
    wrong, right = model.tool_results(1)[0], model.tool_results(2)[0]
    assert abs(_tilt(wrong)) > 2 and abs(_tilt(right)) < 0.5  # the numbers tell it which one is level
    assert images(right) and images(right)[0][:2] == b"\xff\xd8"  # a JPEG preview comes back
    first = model.requests[0]["messages"][0]["content"]
    assert re.search(r"estimate: roll \+0\.00°, pitch \+1[45]\.\d\d°", first[0]["text"])  # starts from line detection
    assert model.requests[0]["toolConfig"]["toolChoice"] == {"any": {}}


def test_no_keystone_unless_allowed():
    model = ScriptedModel([tool_use("finish", roll_deg=1, pitch_deg=12, reason="x")])
    d = StraightenAgent(model, "m").decide(OTARU, category="daily", keystone=False, focal_35mm=26,
                                           estimate=estimate(OTARU, keystone=False, focal_35mm=26))
    assert (d.roll_deg, d.pitch_deg) == (1, 0)
    assert "Keystone correction is off" in model.requests[0]["messages"][0]["content"][0]["text"]


def test_angles_are_clamped():
    model = ScriptedModel([tool_use("finish", roll_deg=40, pitch_deg=-60, reason="x")])
    d = StraightenAgent(model, "m").decide(OTARU, category="architecture", keystone=True, focal_35mm=26,
                                           estimate=estimate(OTARU, keystone=True, focal_35mm=26))
    assert (d.roll_deg, d.pitch_deg) == (10, -25)


def test_out_of_turns_uses_the_last_try():
    model = ScriptedModel(*[[tool_use("try_correction", roll_deg=0.5, pitch_deg=12)]] * 3)
    d = StraightenAgent(model, "m", max_turns=3).decide(OTARU, category="architecture", keystone=True, focal_35mm=26,
                                                        estimate=estimate(OTARU, keystone=True, focal_35mm=26))
    assert (d.roll_deg, d.pitch_deg, d.method) == (0.5, 12, "agent")
    assert d.log["finished"] is False


def test_bad_tool_input_goes_back_to_the_model():
    model = ScriptedModel(
        [tool_use("try_correction", roll_deg="level", pitch_deg=0)],
        [tool_use("finish", roll_deg=0, pitch_deg=0, reason="ok")],
    )
    StraightenAgent(model, "m").decide(OTARU, category="architecture", keystone=True, focal_35mm=26,
                                       estimate=estimate(OTARU, keystone=True, focal_35mm=26))
    [result] = model.tool_results(1)
    assert result["status"] == "error" and "must be numbers" in texts(result)


# ---- compose agent ----

@pytest.mark.parametrize("box", [
    {"x": 30, "y": 50, "w": 40, "h": 40},   # square: widened to 4:5
    {"x": 0, "y": 0, "w": 100, "h": 30},    # wide strip: taller, then shrunk to fit
    {"x": 90, "y": 90, "w": 30, "h": 50},   # runs off the corner: moved back inside
    {"x": 0, "y": 0, "w": 100, "h": 100},   # the whole photo
])
def test_snap_makes_exact_4_by_5_inside(box):
    x, y, w, h = snap(box, 900, 1200)
    assert abs(w / h - RATIO) < 0.01
    assert x >= 0 and y >= 0 and x + w <= 900 and y + h <= 1200


def test_compose_agent_previews_then_finishes():
    straight = apply(OTARU, 0, 14.4, 26)
    door = {"x": 20, "y": 45, "w": 60, "h": 55, "reason": "The orange door whole, centered, with both lamps."}
    wide = {"x": 0, "y": 5, "w": 100, "h": 95, "reason": "The whole facade with the sign and the door."}
    sign = {"x": 55, "y": 15, "w": 45, "h": 45, "reason": "The sign as a detail."}
    model = ScriptedModel(
        [tool_use("preview_crops", crops=[door, wide, sign])],
        [tool_use("finish", crops=[door, door])],  # duplicates are refused
        [tool_use("finish", crops=[door, wide, sign])],
    )
    d = ComposeAgent(model, "m").decide(straight, category="architecture")

    assert d.method == "agent" and len(d.crops) == 3
    assert d.crops[0].reason.startswith("The orange door")
    h, w = straight.shape[:2]
    for c in d.crops:
        assert abs(c.w / c.h - RATIO) < 0.01 and c.x + c.w <= w and c.y + c.h <= h
    previews = model.tool_results(1)[0]
    assert len(images(previews)) == 3 and "as 4:5" in texts(previews)
    refused = model.tool_results(2)[0]
    assert refused["status"] == "error" and "almost the same" in texts(refused)


def test_compose_agent_that_never_finishes_gives_nothing():
    model = ScriptedModel(*[[tool_use("preview_crops", crops=[{"x": 0, "y": 0, "w": 50, "h": 50, "reason": "r"}])]] * 2)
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
        [tool_use("try_correction", roll_deg=0, pitch_deg=14)],
        [tool_use("finish", roll_deg=0, pitch_deg=14, reason="level")],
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

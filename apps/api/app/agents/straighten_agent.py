"""Straighten agent: decides the rotation (roll) and keystone (pitch) by trying a
correction, looking at the result with a level grid on top, and adjusting.

Vision models judge "is this level" well and guess exact angles poorly, so the
loop starts from the line-detection estimate and lets the model check its own work.
"""

from dataclasses import dataclass, field

import numpy as np

from app.agents.bedrock import ModelClient, Tool, ToolError, image, jpeg, run_agent, text
from app.agents.preview import measure, shrink, with_level_grid
from app.services.straighten import MAX_PITCH, MAX_ROLL, Straightening, apply

SYSTEM = """You straighten photos for a photo blog. You only decide geometry: a rotation \
(roll) and, for buildings, a keystone correction (pitch). The code applies your numbers \
to the original; you never change colors or content.

The photographer's style: true verticals and level horizontals on buildings, like a \
tilt-shift lens or Lightroom's Upright.

How the numbers work:
- roll_deg turns the photo counterclockwise by that many degrees (negative turns it \
clockwise). If lines that should be horizontal sit lower on the right, turn \
counterclockwise (positive). Usually within ±3°.
- pitch_deg undoes looking up at a building. With the right value, the building's \
vertical edges become parallel. If they still lean towards each other at the top, \
increase it; if they spread apart at the top, decrease it. 0 means no keystone \
correction. Usually 0 to 20°.

In the previews, the red lines are exactly horizontal and the cyan lines exactly \
vertical. Compare the building to them: brick rows, floors, window sills, door frames, \
the building's corners. Ignore lines that are not supposed to be level or upright: a \
street going into the distance, a slope, stairs seen from the side, people, snow.

Process: start from the estimate, call try_correction, look at the preview and the \
measurements, adjust in small steps (0.2 to 1 degree), then call finish. One to three \
tries is usual. If the photo is already straight, finish with 0 and 0. Keep the reason \
to one short sentence about what you saw."""


@dataclass
class StraightenDecision:
    roll_deg: float
    pitch_deg: float
    method: str  # "agent" or "rules"
    reason: str = ""
    log: dict = field(default_factory=dict)


class StraightenAgent:
    def __init__(self, client: ModelClient, model_id: str, max_turns: int = 6):
        self.client, self.model_id, self.max_turns = client, model_id, max_turns

    def decide(self, rgb: np.ndarray, *, category: str | None, keystone: bool,
               focal_35mm: int | None, estimate: Straightening) -> StraightenDecision:
        small = shrink(rgb)
        tried: list[tuple[float, float]] = []

        def clamp(args: dict) -> tuple[float, float]:
            try:
                roll, pitch = float(args.get("roll_deg", 0)), float(args.get("pitch_deg", 0))
            except (TypeError, ValueError):
                raise ToolError("roll_deg and pitch_deg must be numbers")
            roll = max(-MAX_ROLL, min(MAX_ROLL, roll))
            pitch = max(-MAX_PITCH, min(MAX_PITCH, pitch)) if keystone else 0.0
            return round(roll, 2), round(pitch, 2)

        def try_correction(args: dict) -> list[dict]:
            roll, pitch = clamp(args)
            tried.append((roll, pitch))
            out = apply(small, roll, pitch, focal_35mm)
            note = "" if keystone or not args.get("pitch_deg") else " Keystone is off for this photo, so pitch was set to 0."
            return [text(f"Applied roll {roll:+.2f}°, pitch {pitch:+.2f}°.{note} {measure(out)}"),
                    image(jpeg(with_level_grid(out)))]

        def finish(args: dict) -> None:
            clamp(args)  # validates
            return None

        number = {"type": "number"}
        tools = [
            Tool("try_correction", "Apply a correction to a preview copy and see the result with a level grid.",
                 {"type": "object", "properties": {"roll_deg": number, "pitch_deg": number},
                  "required": ["roll_deg", "pitch_deg"]}, try_correction),
            Tool("finish", "The final correction for the original photo.",
                 {"type": "object", "properties": {"roll_deg": number, "pitch_deg": number,
                                                   "reason": {"type": "string"}},
                  "required": ["roll_deg", "pitch_deg", "reason"]}, finish, final=True),
        ]
        keystone_line = ("Keystone correction is allowed (this is a building)." if keystone else
                         "Keystone correction is off for this photo: only roll can change, pitch stays 0.")
        first = [
            text(f"Category: {category or 'unknown'}. {keystone_line}\n"
                 f"Line-detection estimate: roll {estimate.roll_deg:+.2f}°, pitch {estimate.pitch_deg:+.2f}° "
                 f"(roll measured from {estimate.roll_from}).\n"
                 f"The photo as taken: {measure(small)}"),
            image(jpeg(with_level_grid(small))),
        ]
        run = run_agent(self.client, self.model_id, SYSTEM, first, tools, self.max_turns)
        log = {"model": self.model_id, "estimate": [estimate.roll_deg, estimate.pitch_deg], **run.summary()}
        if run.final is not None:
            roll, pitch = clamp(run.final)
            return StraightenDecision(roll, pitch, "agent", str(run.final.get("reason", ""))[:300], log)
        if tried:  # ran out of turns: the last thing it tried is still its best guess
            roll, pitch = tried[-1]
            return StraightenDecision(roll, pitch, "agent", "Stopped before finishing; used the last correction it tried.", log)
        return StraightenDecision(estimate.roll_deg, estimate.pitch_deg, "rules", "Agent gave no answer; used line detection.", log)

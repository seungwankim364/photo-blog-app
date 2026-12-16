"""Straighten agent: decides how a photo should be straightened, and checks it.

The model judges, the code measures. Vision models see well whether a facade
looks frontal or whether a road is meant to recede, but can't tell 0.3 degrees
apart on a preview. So each try runs the least-squares line fit (refine) from the
model's starting angles, with the lines the model says should come out straight,
and shows the whole warped photo with a level grid and measurements by region.
The model decides between full and partial correction, which lines to trust, and
when it's done.
"""

from dataclasses import dataclass, field

import numpy as np

from app.agents.bedrock import ModelClient, Tool, ToolError, image, jpeg, run_agent, text
from app.agents.preview import measure, shrink, with_level_grid
from app.services.straighten import MAX_PITCH, MAX_ROLL, MAX_YAW, Straightening, find_segments, inner_rect, refine, warp_full

SYSTEM = """You straighten photos for a photo blog. You only decide geometry; the code \
warps the original with your angles. Colors and content are never changed.

The photographer's style is a level virtual camera, like Lightroom's Upright or a \
tilt-shift lens: whatever stands upright in the real world ends up vertical and \
parallel, and level lines end up level. A flat surface only moderately off to one side \
is also turned to face the camera. Correct fully; don't leave a little lean for a \
natural look.

Three angles. The code applies roll, then pitch, then yaw about the true vertical, so \
changing yaw never bends the verticals pitch made upright:
- roll_deg turns the photo counterclockwise (negative: clockwise). Usually within ±3
- pitch_deg undoes looking up (positive) or down (negative); makes verticals parallel. \
Usually 0 to 12, more when looking up at a tall building from close by
- yaw_deg undoes shooting a flat surface from the side; makes its horizontals parallel. \
Positive when the right side is farther away. Up to about 25

Pitch: correct it whenever the photo has things that stand upright: building edges, \
columns, door frames, shelves, poles, lanterns, tree trunks. A forest path shot slightly \
upwards gets its trunks straightened too. Pitch 0 only when nothing should be vertical \
(sky, sea, a flat landscape) or the verticals are already parallel.

Yaw: only when one flat surface fills most of the frame, is meant to be seen head-on, \
and is turned less than about 35 degrees away. Keep yaw 0 (use fit "verticals") when:
- the surface is seen steeply (more than about 35 degrees): its diagonals are the \
composition
- the photo looks down a corridor, an aisle, a road or a path: lines meeting in the \
distance are the point
- two faces of a building are visible (a corner)

Six photos the photographer corrected by hand, for scale:
- wall of shelves shot from the lower left: yaw 21, pitch 6, roll -1
- concrete facade head-on from across the street: roll -1.6, pitch and yaw 0
- facade of diagonal louvers with a curved roof, shot level: 0, 0, 0. The diagonals and \
the curve are the design, not tilt
- forest path, camera tilted up: pitch 8.6, roll -2.1, yaw 2.7
- train aisle: pitch 6.6, roll 0.7, yaw 0
- tower facade seen about 57 degrees from the side: pitch about 6, roll 0.5, not turned \
to face the camera; the steep floor lines stay diagonal

try_correction warps a preview with your angles. With a fit, the code first fits the \
angles to the photo's straight lines, to about 0.1 degree, starting from yours. You \
choose which lines it trusts:
- "both": horizontals level and verticals upright (a facade or shelf wall turned \
head-on)
- "verticals": only verticals upright; yaw stays as you set it. For the yaw exceptions \
above
- "horizontals": only horizontals level, when the verticals can't be trusted
- "off": exactly your numbers. For few straight lines (tree trunks, a lantern, a pole: \
judge by eye), or to keep part of the convergence
The fit only sees line segments. Lines that are not meant to be level or upright fool \
it: a street or path going into the distance, a slope, stairs from the side, diagonal \
stripes or louvers, curved roofs, branches, people, snow, and in an aisle the seat rows \
running toward the far end. If the fit chased those, switch mode or go "off".

The preview shows the whole warped photo; gray is empty canvas. The next stage crops \
from it, so empty corners are fine as long as the subject is whole.

In the preview, red lines are exactly horizontal and cyan lines exactly vertical. Check \
the subject against them (shelf edges, brick rows, floors, sills, door frames, columns, \
poles, trunks) and read the measurements by region.

Process: try the estimate first, even when it is large; if it is one of the yaw \
exceptions, start with yaw 0 and fit "verticals". Get the perspective right before \
fine-tuning roll. Size each step to the error: whole degrees while lines visibly \
converge, 0.2 to 0.5 near the end. Below 1 degree trust the measurements over your eye. \
Two to four tries is usual. Finish with the exact angles of the try you want (copy the \
numbers it reported); 0, 0, 0 if it was already straight. Keep the reason to one short \
sentence about what you saw."""


@dataclass
class StraightenDecision:
    roll_deg: float
    pitch_deg: float
    method: str  # "agent" or "rules"
    reason: str = ""
    log: dict = field(default_factory=dict)
    yaw_deg: float = 0.0


class StraightenAgent:
    def __init__(self, client: ModelClient, model_id: str, max_turns: int = 6):
        self.client, self.model_id, self.max_turns = client, model_id, max_turns

    def decide(self, rgb: np.ndarray, *, category: str | None, keystone: bool,
               focal_35mm: int | None, estimate: Straightening) -> StraightenDecision:
        small = shrink(rgb)
        segments = find_segments(small)
        tried: list[tuple[float, float, float]] = []

        def numbers(args: dict) -> tuple[float, float, float]:
            try:
                roll = float(args.get("roll_deg", 0))
                pitch = float(args.get("pitch_deg", 0))
                yaw = float(args.get("yaw_deg", 0))
            except (TypeError, ValueError):
                raise ToolError("roll_deg, pitch_deg and yaw_deg must be numbers")
            roll = max(-MAX_ROLL, min(MAX_ROLL, roll))
            pitch = max(-MAX_PITCH, min(MAX_PITCH, pitch)) if keystone else 0.0
            yaw = max(-MAX_YAW, min(MAX_YAW, yaw)) if keystone else 0.0
            return round(roll, 2), round(pitch, 2), round(yaw, 2)

        def try_correction(args: dict) -> list[dict]:
            roll, pitch, yaw = numbers(args)
            fit = args.get("fit", "both")
            if fit not in ("both", "verticals", "horizontals", "off"):
                raise ToolError('fit must be "both", "verticals", "horizontals" or "off"')
            note = ""
            if fit != "off":
                free = {"both": ("roll", "pitch", "yaw"), "verticals": ("roll", "pitch"),
                        "horizontals": ("roll", "yaw")}[fit]
                if not keystone:
                    free = ("roll",)
                fitted = refine(small, roll, pitch, yaw, focal_35mm, free=free, lines=fit, segments=segments)
                if fitted is None:
                    note = "Fit skipped: too few straight lines; your numbers were used as given. "
                else:
                    roll, pitch, yaw = fitted.roll_deg, fitted.pitch_deg, fitted.yaw_deg
                    note = (f"Fit on {fitted.fit_lines[0]} horizontal and {fitted.fit_lines[1]} vertical lines "
                            f"(median {fitted.fit_error}° left). ")
            try:
                warped, mask = warp_full(small, roll, pitch, focal_35mm, yaw)
            except ValueError as e:
                raise ToolError(str(e))
            tried.append((roll, pitch, yaw))
            x0, y0, x1, y1 = inner_rect(mask)
            keeps = 100 * (x1 - x0) * (y1 - y0) / (small.shape[0] * small.shape[1])
            return [text(f"Result: roll {roll:+.2f}°, pitch {pitch:+.2f}°, yaw {yaw:+.2f}°. {note}"
                         f"A crop with no empty corners can keep up to {keeps:.0f}% of the photo's area. "
                         f"{measure(warped, mask)}"),
                    image(jpeg(with_level_grid(warped)))]

        def finish(args: dict) -> None:
            numbers(args)  # validates
            return None

        number = {"type": "number"}
        angles = {"roll_deg": number, "pitch_deg": number, "yaw_deg": number}
        tools = [
            Tool("try_correction", "Warp a preview with these angles (fitted to the lines unless fit is off) "
                                   "and see the whole result with a level grid.",
                 {"type": "object", "properties": {**angles, "fit": {"type": "string",
                  "enum": ["both", "verticals", "horizontals", "off"]}},
                  "required": ["roll_deg", "pitch_deg", "yaw_deg", "fit"]}, try_correction),
            Tool("finish", "The final angles for the original photo, exactly as a try reported them.",
                 {"type": "object", "properties": {**angles, "reason": {"type": "string"}},
                  "required": ["roll_deg", "pitch_deg", "yaw_deg", "reason"]}, finish, final=True),
        ]
        keystone_line = ("Roll, pitch and yaw can all change." if keystone else
                         "Perspective correction is off for this photo: only roll can change; pitch and yaw stay 0.")
        if estimate.roll_from == "fit":
            fit_line = f"fitted to {estimate.fit_lines[0]} horizontal and {estimate.fit_lines[1]} vertical lines"
        elif estimate.fit_error is not None:
            fit_line = (f"none: the lines don't agree on a camera turn (median error {estimate.fit_error:.1f}°), "
                        "so judge by eye with fit \"off\"")
        else:
            fit_line = f"rough, roll from {estimate.roll_from}"
        first = [
            text(f"Category: {category or 'unknown'}. {keystone_line}\n"
                 f"Estimate ({fit_line}): roll {estimate.roll_deg:+.2f}°, pitch {estimate.pitch_deg:+.2f}°, "
                 f"yaw {estimate.yaw_deg:+.2f}°.\n"
                 f"The photo as taken. {measure(small)}"),
            image(jpeg(with_level_grid(small))),
        ]
        run = run_agent(self.client, self.model_id, SYSTEM, first, tools, self.max_turns)
        log = {"model": self.model_id, "estimate": [estimate.roll_deg, estimate.pitch_deg, estimate.yaw_deg],
               **run.summary()}
        if run.final is not None:
            roll, pitch, yaw = numbers(run.final)
            return StraightenDecision(roll, pitch, "agent", str(run.final.get("reason", ""))[:300], log, yaw)
        if tried:  # ran out of turns: the last thing it tried is still its best guess
            roll, pitch, yaw = tried[-1]
            return StraightenDecision(roll, pitch, "agent", "Stopped before finishing; used the last correction it tried.",
                                      log, yaw)
        return StraightenDecision(estimate.roll_deg, estimate.pitch_deg, "rules", "Agent gave no answer; used line detection.",
                                  log, estimate.yaw_deg)

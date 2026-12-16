"""Compose agent: picks three 4:5 crops of the straightened photo around its subject,
each with a reason, after looking at how they actually come out.

The model gives boxes in percent of the photo. The code turns each into an exact
4:5 crop that stays inside the photo, and shows the model the result.
"""

from dataclasses import dataclass, field

import numpy as np

from app.agents.bedrock import ModelClient, Tool, ToolError, image, jpeg, run_agent, text
from app.agents.preview import shrink, with_ruler
from app.services.crop import RATIO

SYSTEM = """You crop photos for a photo blog, in the photographer's style. Every crop is \
4:5 portrait. The code makes your box exactly 4:5 (keeping its center) and keeps it \
inside the photo, then shows you the result.

The photographer's style:
- the subject stays whole: never cut through the main subject (a door, a sign, a \
person, the top of a building) unless the crop is clearly a detail of it
- repetition filling the frame (bricks, windows, columns, trees)
- centered one-point perspective when there is one (a corridor, a street, a bridge)
- foreground framing (an arch, branches, a doorway at the edges)
- clean edges: no half objects or distracting bits cut at the border
- true verticals are already fixed; don't tilt anything

Give boxes in percent of the photo (x, y = top-left corner, w, h = size). The ruler \
lines in the preview are every 10%.

Process: look at the photo, call preview_crops with three different crops, best first \
(for example the whole scene, a tighter one on the subject, and a detail or a different \
center), look at the results, adjust if something is cut badly, then call finish. Each \
reason is one short sentence on why this crop works."""

MIN_SIDE = 0.2  # a crop smaller than 20% of the photo's height is too small to publish


@dataclass
class CropChoice:
    x: int
    y: int
    w: int
    h: int
    reason: str


@dataclass
class ComposeDecision:
    crops: list[CropChoice]
    method: str  # "agent" or "rules"
    log: dict = field(default_factory=dict)


def snap(box: dict, w: int, h: int) -> tuple[int, int, int, int]:
    """A box in percent -> an exact 4:5 crop in pixels, inside the photo."""
    try:
        x, y, bw, bh = (float(box[k]) / 100 for k in ("x", "y", "w", "h"))
    except (KeyError, TypeError, ValueError):
        raise ToolError("each crop needs numbers x, y, w and h, in percent")
    if bw <= 0 or bh <= 0:
        raise ToolError("w and h must be more than 0")
    cx, cy = (x + bw / 2) * w, (y + bh / 2) * h
    pw, ph = bw * w, bh * h
    if pw / ph > RATIO:  # too wide: grow the height
        ph = pw / RATIO
    else:
        pw = ph * RATIO
    if ph > h:
        ph, pw = h, h * RATIO
    if pw > w:
        pw, ph = w, w / RATIO
    if ph < MIN_SIDE * h:
        raise ToolError("that crop is too small; make it at least 20% of the photo's height")
    left = min(max(cx - pw / 2, 0), w - pw)
    top = min(max(cy - ph / 2, 0), h - ph)
    return round(left), round(top), int(pw), int(ph)


def _iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / (aw * ah + bw * bh - inter)


class ComposeAgent:
    def __init__(self, client: ModelClient, model_id: str, max_turns: int = 6):
        self.client, self.model_id, self.max_turns = client, model_id, max_turns

    def decide(self, rgb: np.ndarray, *, category: str | None) -> ComposeDecision:
        h, w = rgb.shape[:2]
        small = shrink(rgb)
        sh, sw = small.shape[:2]
        scale = w / sw

        def boxes(args: dict) -> list[tuple[tuple[int, int, int, int], str]]:
            crops = args.get("crops")
            if not isinstance(crops, list) or not 1 <= len(crops) <= 3:
                raise ToolError("give one to three crops")
            out = []
            for c in crops:
                if not isinstance(c, dict):
                    raise ToolError("each crop is an object with x, y, w, h and reason")
                out.append((snap(c, w, h), str(c.get("reason", ""))[:300]))
            return out

        def preview_crops(args: dict) -> list[dict]:
            content = []
            for i, ((x, y, cw, ch), _) in enumerate(boxes(args), start=1):
                pct = f"x {100 * x / w:.0f}%, y {100 * y / h:.0f}%, w {100 * cw / w:.0f}%, h {100 * ch / h:.0f}%"
                content.append(text(f"Crop {i} as 4:5: {pct}"))
                sx, sy, scw, sch = (round(v / scale) for v in (x, y, cw, ch))
                content.append(image(jpeg(shrink(small[sy:sy + sch, sx:sx + scw], 512))))
            return content

        def finish(args: dict) -> None:
            picked = boxes(args)
            for i, (a, _) in enumerate(picked):
                for b, _ in picked[i + 1:]:
                    if _iou(a, b) > 0.9:
                        raise ToolError("two crops are almost the same; make them different")
            return None

        box = {"type": "object", "properties": {k: {"type": "number"} for k in ("x", "y", "w", "h")}
               | {"reason": {"type": "string"}}, "required": ["x", "y", "w", "h", "reason"]}
        schema = {"type": "object", "properties": {"crops": {"type": "array", "items": box}}, "required": ["crops"]}
        tools = [
            Tool("preview_crops", "See how up to three crops come out as exact 4:5 crops.", schema, preview_crops),
            Tool("finish", "The final crops, best first.", schema, finish, final=True),
        ]
        first = [
            text(f"Category: {category or 'unknown'}. The photo is {w}x{h} pixels and already straightened."),
            image(jpeg(with_ruler(small))),
        ]
        run = run_agent(self.client, self.model_id, SYSTEM, first, tools, self.max_turns)
        log = {"model": self.model_id, **run.summary()}
        if run.final is None:
            return ComposeDecision([], "rules", log)
        return ComposeDecision([CropChoice(*b, reason=r) for b, r in boxes(run.final)], "agent", log)

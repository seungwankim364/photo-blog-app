"""Compose agent: picks up to three crops of the straightened photo, in the aspect
ratio each one needs, and checks how they actually come out.

It works on the whole warped canvas (gray where there is no photo), so a crop can
keep the top of a tower that a plain rectangle would have cut. The model gives
boxes in percent; the code makes each one exactly the chosen ratio, keeps it
inside the photo, refuses any crop with empty canvas in it, and shows the result.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

from app.agents.bedrock import ModelClient, Tool, ToolError, image, jpeg, run_agent, text
from app.agents.preview import shrink, with_ruler
from app.services.straighten import valid_fraction

RATIOS = {"1:1": 1.0, "4:5": 4 / 5, "3:4": 3 / 4, "2:3": 2 / 3, "5:4": 5 / 4, "4:3": 4 / 3, "3:2": 3 / 2}  # width / height
MIN_SIDE = 0.2  # a crop smaller than 20% of the canvas's height and width is too small to publish
MAX_OVERLAP = 0.7  # suggestions must differ: at most this much intersection over union
MIN_VALID = 0.998  # share of a crop that must be photo, not empty canvas

SYSTEM = """You crop photos for a photo blog, in the photographer's style. The photo is \
already straightened. The preview shows the whole straightened photo; gray areas are \
empty canvas and can't be in a crop.

The photographer's style, from his own before/after edits:
- the subject is what the photo is about, and everything else goes: parked cars, a \
passing bus, the road in front, a lamp post at the side. Cutting a lot of the photo \
is normal when that is what it takes
- a building he can fit whole stays whole and sits moderately centered, frontal, with \
a little sky above it and its base line (a curb, a sidewalk) along the bottom. Not \
crammed into a corner, nothing important cut (the top of a tower, a cross, a sign, a door)
- a building too big to fit becomes its pattern: the window grid or columns filling \
the frame edge to edge, no sky, no street
- a corridor, aisle, road or tunnel of trees is shot down its middle: the vanishing \
point on the vertical center line, both sides mirroring each other
- clean and calm: no half objects or stray bits at the edges, no clutter
- crop edges sit on the structure: along a beam, between two columns, at a ledge, \
rather than through a window or an object
- the ratio is chosen per photo. He crops close to square most often (1:1, 4:5, 5:4), \
even from a wide or tall original; 3:4 or 2:3 when the subject is clearly tall, 4:3 or \
3:2 when it is clearly wide. Options: 1:1, 4:5, 3:4, 2:3, 5:4, 4:3, 3:2

Give each box in percent of the canvas (x, y = top-left corner, w, h = size) with its \
ratio. The code makes it exactly that ratio around the same center and keeps it inside \
the canvas. The ruler lines in the preview are every 10%.

Process: look at the photo, call preview_crops with up to three crops, best first. \
Make them different (for example the whole subject, a tighter one, and a detail or a \
different ratio). Each preview shows the crop as it will be published. Check all four \
edges of each: what does each edge run through? If something important is cut or the \
edge is messy, move or resize the crop and preview again. Move by at least 5% when you \
do; a 2 or 3% nudge changes nothing you can judge. One or two previews is usual, three \
at most, then finish. A crop that only grazes the gray is pulled in by the code, and \
the preview says so. For every \
crop, say what each edge crosses (be honest; "cuts the cross on the left tower" is a \
reason to change it, not to hide it), and one short sentence on why the crop works."""


@dataclass
class CropChoice:
    x: int
    y: int
    w: int
    h: int
    reason: str
    ratio: str = "4:5"
    edges: dict = field(default_factory=dict)


@dataclass
class ComposeDecision:
    crops: list[CropChoice]
    method: str  # "agent" or "rules"
    log: dict = field(default_factory=dict)


def snap(box: dict, w: int, h: int, ratio: float) -> tuple[int, int, int, int]:
    """A box in percent -> a crop of exactly `ratio` (width / height) in pixels,
    around the same center, inside the canvas."""
    try:
        x, y, bw, bh = (float(box[k]) / 100 for k in ("x", "y", "w", "h"))
    except (KeyError, TypeError, ValueError):
        raise ToolError("each crop needs numbers x, y, w and h, in percent")
    if bw <= 0 or bh <= 0:
        raise ToolError("w and h must be more than 0")
    cx, cy = (x + bw / 2) * w, (y + bh / 2) * h
    pw, ph = bw * w, bh * h
    if pw / ph > ratio:  # too wide for the ratio: grow the height
        ph = pw / ratio
    else:
        pw = ph * ratio
    if ph > h:
        ph, pw = h, h * ratio
    if pw > w:
        pw, ph = w, w / ratio
    if ph < MIN_SIDE * h and pw < MIN_SIDE * w:
        raise ToolError("that crop is too small; make it at least 20% of the photo")
    left = min(max(cx - pw / 2, 0), w - pw)
    top = min(max(cy - ph / 2, 0), h - ph)
    return round(left), round(top), int(pw), int(ph)


def _empty_sides(mask: np.ndarray, x: int, y: int, w: int, h: int) -> str:
    """Which edges of a crop run into empty canvas, in words."""
    strip = max(2, min(w, h) // 40)
    sides = {"top": mask[y:y + strip, x:x + w], "bottom": mask[y + h - strip:y + h, x:x + w],
             "left": mask[y:y + h, x:x + strip], "right": mask[y:y + h, x + w - strip:x + w]}
    bad = [name for name, region in sides.items() if region.size and (region == 0).mean() > 0.001]
    return ", ".join(bad) or "a corner"


def _iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / (aw * ah + bw * bh - inter)


def _overview(small: np.ndarray, boxes: list[tuple[int, int, int, int]], scale: float) -> np.ndarray:
    """The canvas with each crop drawn as a numbered frame."""
    out = small.copy()
    colors = [(255, 70, 70), (70, 200, 255), (255, 210, 60)]
    for i, (x, y, cw, ch) in enumerate(boxes):
        p0 = (round(x / scale), round(y / scale))
        p1 = (round((x + cw) / scale) - 1, round((y + ch) / scale) - 1)
        cv2.rectangle(out, p0, p1, colors[i % 3], 3)
        cv2.putText(out, str(i + 1), (p0[0] + 8, p0[1] + 32), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(out, str(i + 1), (p0[0] + 8, p0[1] + 32), cv2.FONT_HERSHEY_SIMPLEX, 1.1, colors[i % 3], 2, cv2.LINE_AA)
    return out


class ComposeAgent:
    def __init__(self, client: ModelClient, model_id: str, max_turns: int = 8):
        self.client, self.model_id, self.max_turns = client, model_id, max_turns

    def decide(self, rgb: np.ndarray, *, category: str | None, mask: np.ndarray | None = None) -> ComposeDecision:
        """rgb: the straightened canvas. mask: where the photo is on it (None: everywhere)."""
        h, w = rgb.shape[:2]
        mask = np.full((h, w), 255, np.uint8) if mask is None else mask
        small = shrink(rgb)
        scale = w / small.shape[1]

        notes: list[str] = []  # what the code adjusted, told back to the model

        def boxes(args: dict, need_edges: bool = False, strict: bool = True) -> list[tuple[tuple[int, int, int, int], dict]]:
            """The crops as pixel boxes. A crop that only grazes the empty canvas is
            pulled in a little rather than refused, so a hair's miss doesn't cost a
            turn. strict=False drops bad crops instead of raising (the fallback)."""
            notes.clear()
            crops = args.get("crops")
            if not isinstance(crops, list) or not 1 <= len(crops) <= 3:
                raise ToolError("give one to three crops")
            out = []
            for i, c in enumerate(crops, start=1):
                try:
                    if not isinstance(c, dict):
                        raise ToolError("each crop is an object with x, y, w, h, ratio and reason")
                    ratio = c.get("ratio", "4:5")
                    if ratio not in RATIOS:
                        raise ToolError(f"crop {i}: ratio must be one of {', '.join(RATIOS)}")
                    box = snap(c, w, h, RATIOS[ratio])
                    if valid_fraction(mask, *box) < MIN_VALID:
                        fitted = _pull_inside(mask, box)
                        if fitted is None:
                            raise ToolError(f"crop {i} reaches into the empty gray canvas at the "
                                            f"{_empty_sides(mask, *box)}; move it or make it smaller")
                        notes.append(f"crop {i} grazed the gray canvas, so it was made "
                                     f"{100 * (1 - fitted[2] / box[2]):.0f}% smaller about its center")
                        box = fitted
                    if need_edges:
                        edges = c.get("edges")
                        if not isinstance(edges, dict) or any(not str(edges.get(k, "")).strip()
                                                              for k in ("top", "right", "bottom", "left")):
                            raise ToolError(f"crop {i}: say what each edge (top, right, bottom, left) runs through")
                    out.append((box, c))
                except ToolError:
                    if strict:
                        raise
            # Nearly the same crop twice: keep the first (they come best first).
            kept = []
            for i, (b, c) in enumerate(out, start=1):
                twin = next((j for j, (k, _) in enumerate(kept, start=1) if _iou(b, k) > MAX_OVERLAP), None)
                if twin is None:
                    kept.append((b, c))
                else:
                    notes.append(f"crop {i} was nearly the same as crop {twin} and was dropped")
            if not kept:
                raise ToolError("no usable crop")
            return kept

        def preview_crops(args: dict) -> list[dict]:
            picked = boxes(args)
            content = [text("; ".join(notes) + ".")] if notes else []
            content += [text("Where the crops are:"), image(jpeg(_overview(small, [b for b, _ in picked], scale)))]
            for i, ((x, y, cw, ch), c) in enumerate(picked, start=1):
                pct = f"x {100 * x / w:.0f}%, y {100 * y / h:.0f}%, w {100 * cw / w:.0f}%, h {100 * ch / h:.0f}%"
                content.append(text(f"Crop {i}, {c.get('ratio', '4:5')}, as published ({pct}):"))
                content.append(image(jpeg(shrink(rgb[y:y + ch, x:x + cw], 768))))
            return content

        def finish(args: dict) -> None:
            boxes(args, need_edges=True)
            return None

        edge = {"type": "string"}
        box = {"type": "object",
               "properties": {**{k: {"type": "number"} for k in ("x", "y", "w", "h")},
                              "ratio": {"type": "string", "enum": list(RATIOS)},
                              "reason": {"type": "string"},
                              "edges": {"type": "object", "properties": {k: edge for k in ("top", "right", "bottom", "left")}}},
               "required": ["x", "y", "w", "h", "ratio", "reason"]}
        schema = {"type": "object", "properties": {"crops": {"type": "array", "items": box}}, "required": ["crops"]}
        tools = [
            Tool("preview_crops", "See where up to three crops are and how each comes out.", schema, preview_crops),
            Tool("finish", "The final crops, best first, each with what its four edges run through.", schema,
                 finish, final=True),
        ]
        first = [
            text(f"Category: {category or 'unknown'}. The canvas is {w}x{h} pixels; gray is empty."),
            image(jpeg(with_ruler(small))),
        ]
        run = run_agent(self.client, self.model_id, SYSTEM, first, tools, self.max_turns, max_tokens=1500)
        log = {"model": self.model_id, **run.summary()}
        if run.final is not None:
            picked = boxes(run.final, need_edges=True)
        else:
            # Out of turns: the crops it last proposed, finish or preview, are still
            # its judgement. Keep the usable ones rather than nothing.
            picked = []
            for call in reversed(run.calls):
                if call["tool"] in ("finish", "preview_crops"):
                    try:
                        picked = boxes(call["input"], strict=False)
                    except ToolError:
                        continue
                    break
            if not picked:
                return ComposeDecision([], "rules", log)
            log["fallback"] = "last proposed crops"
        if notes:
            log["adjusted"] = list(notes)
        return ComposeDecision(
            [CropChoice(*b, reason=str(c.get("reason", ""))[:300], ratio=c.get("ratio", "4:5"),
                        edges=_edges(c)) for b, c in picked],
            "agent", log)


def _edges(c: dict) -> dict:
    edges = c.get("edges") if isinstance(c.get("edges"), dict) else {}
    return {k: str(edges.get(k, ""))[:200] for k in ("top", "right", "bottom", "left")}


def _pull_inside(mask: np.ndarray, box: tuple[int, int, int, int], most: float = 0.12):
    """The same crop made smaller about its center, same ratio, until it is all
    photo. None when that takes more than `most` of its width (a real miss)."""
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    for step in range(1, int(most * 100) + 1):
        k = 1 - step / 100
        nw, nh = max(1, round(w * k)), max(1, round(h * k))
        nx, ny = round(cx - nw / 2), round(cy - nh / 2)
        if valid_fraction(mask, nx, ny, nw, nh) >= MIN_VALID:
            return nx, ny, nw, nh
    return None

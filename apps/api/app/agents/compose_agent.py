"""Compose agent: picks up to three crops of the straightened photo, in the aspect
ratio each one needs, and checks how they actually come out.

It works on the whole warped canvas (gray where there is no photo), so a crop can
keep the top of a tower that a plain rectangle would have cut. The model gives
boxes in percent; the code makes each one exactly the chosen ratio and shows the
result. Without fill, a crop must be photo only. With fill (Stability AI, see
app/services/fill.py), a crop may have up to fill_max_share generated: empty canvas,
a margin past the canvas, and small distractions it marks to erase.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

from app.agents.bedrock import ModelClient, Tool, ToolError, image, jpeg, run_agent, text
from app.agents.preview import shrink, with_ruler
from app.services.fill import fill_share

RATIOS = {"1:1": 1.0, "4:5": 4 / 5, "3:4": 3 / 4, "2:3": 2 / 3, "9:16": 9 / 16, "1:2": 1 / 2,
          "5:4": 5 / 4, "4:3": 4 / 3, "3:2": 3 / 2, "16:9": 16 / 9, "2:1": 2.0}  # width / height
MAX_ERASE = 3  # distraction boxes per crop
MAX_PREVIEWS = 3  # the agent may suggest up to this many crops
MIN_SIDE = 0.2  # a crop smaller than 20% of the canvas's height and width is too small to publish
MAX_OVERLAP = 0.7  # suggestions must differ: at most this much intersection over union
MIN_VALID = 0.998  # share of a crop that must be photo, not empty canvas

SYSTEM = """You crop photos for a photo blog, in the photographer's style. The photo is \
already straightened. The preview shows the whole straightened photo; gray areas are \
empty canvas.

The photographer's style, from his own before/after edits:
- first the whole subject. A building he can fit whole stays whole: crosses, spires, \
the roof, the doors and its base. Nothing important cut. Sides tight on the building, a \
little sky above, the base line (a curb, a sidewalk, the fence) along the bottom. People \
in front at the bottom are fine
- the ratio follows from that. Close to square when the subject allows it (1:1, 4:5, \
5:4); a tall subject gets a tall crop: 3:4, 2:3, 9:16, even 1:2 for a church with two \
towers. A wide one 4:3, 3:2, 16:9 or 2:1. Cutting the top of a tower to get a squarer \
crop is wrong
- everything that is not the subject goes: parked cars, a passing bus, the road in \
front, a lamp post at the side
- only when a building can't be had whole at all (shot from too close, a facade going \
past the frame) does he crop to its pattern: the window grid or columns edge to edge
- a corridor, aisle, road or tunnel of trees is shot down its middle: the vanishing \
point on the vertical center line, both sides mirroring each other
- clean and calm: no half objects or stray bits at the edges, no clutter
- crop edges sit on the structure: along a beam, between two columns, at a ledge, \
rather than through a window or an object

Give each box in percent of the canvas (x, y = top-left corner, w, h = size) with its \
ratio. The code makes it exactly that ratio around the same center. The ruler lines in \
the preview are every 10%.
{fill}

Process: look at the photo and call preview_crops with the best crop first: the whole \
subject. Add more, up to {max_crops}, only if each is a different good picture (another ratio, \
a strong detail), not a tighter copy of the first; one crop is fine. Each preview shows \
the crop as it will be published. Check all four edges: what does each run through? If \
something important is cut or an edge is messy, move or resize by at least 5% and \
preview again. One or two previews is usual, three at most, then finish. For every \
crop, say what each edge crosses (be honest; "cuts the cross on the left tower" is a \
reason to change it, not to hide it), and one short sentence on why the crop works."""

NO_FILL = """Gray can't be in a crop. A crop that only grazes it is pulled in by the code, \
and the preview says so.
"""

WITH_FILL = """Up to {pct}% of a crop may be generated instead of photographed: gray empty \
canvas inside it, a margin past the canvas edge (x or y below 0, or x + w or y + h above \
100), and distractions you erase. Use it to keep a subject whole, for example the base \
of a church whose bottom corners are gray after straightening. Generated pixels are \
good for sky, plain pavement, grass, plain wall; bad for people, faces, text, railings \
and anything with a pattern that must line up. Keep the subject itself photographed. \
When a crop has gray or runs past the canvas, give fill_prompt: a short description \
of what belongs there ("clear blue sky", "grey stone plaza with a few people").
erase: up to 3 boxes per crop, in percent of the canvas, each with what it is: small \
distractions inside the crop, such as a person cut in half by the edge, a sign, a \
cone, part of a car. Never the subject, never a whole crowd, never something large. \
The preview marks them in magenta.
"""




@dataclass
class CropChoice:
    x: int
    y: int
    w: int
    h: int
    reason: str
    ratio: str = "4:5"
    edges: dict = field(default_factory=dict)
    fill_prompt: str = ""
    erase: list = field(default_factory=list)  # [(x, y, w, h, what)] in canvas pixels
    fill_share: float = 0.0  # share of the crop to generate


@dataclass
class ComposeDecision:
    crops: list[CropChoice]
    method: str  # "agent" or "rules"
    log: dict = field(default_factory=dict)


def snap(box: dict, w: int, h: int, ratio: float, outside: float = 0.0) -> tuple[int, int, int, int]:
    """A box in percent -> a crop of exactly `ratio` (width / height) in pixels,
    around the same center, inside the canvas. outside > 0 lets it run past the
    canvas by up to that share of its own size on each side (to be outpainted)."""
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
    grow = 1 + 2 * outside
    if ph > h * grow:
        ph, pw = h * grow, h * grow * ratio
    if pw > w * grow:
        pw, ph = w * grow, w * grow / ratio
    if ph < MIN_SIDE * h and pw < MIN_SIDE * w:
        raise ToolError("that crop is too small; make it at least 20% of the photo")
    mx, my = outside * pw, outside * ph
    left = min(max(cx - pw / 2, -mx), w - pw + mx)
    top = min(max(cy - ph / 2, -my), h - ph + my)
    return round(left), round(top), int(pw), int(ph)


def _empty_sides(mask: np.ndarray, x: int, y: int, w: int, h: int) -> str:
    """Which edges of a crop run into empty canvas, in words."""
    mask = _padded(mask, x, y, w, h)
    x, y = 0, 0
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
    def __init__(self, client: ModelClient, model_id: str, max_turns: int = 8, fill_max_share: float = 0.0, max_crops=3):
        """fill_max_share > 0: crops may have that share generated (fill is on)."""
        self.client, self.model_id, self.max_turns = client, model_id, max_turns
        self.fill = fill_max_share
        self.max_crops = max_crops

    def decide(self, rgb: np.ndarray, *, category: str | None, mask: np.ndarray | None = None) -> ComposeDecision:
        """rgb: the straightened canvas. mask: where the photo is on it (None: everywhere)."""
        h, w = rgb.shape[:2]
        mask = np.full((h, w), 255, np.uint8) if mask is None else mask
        small = shrink(rgb)
        scale = w / small.shape[1]
        limit = self.fill if self.fill else 1 - MIN_VALID  # share of a crop that may be non-photo
        outside = self.fill / 2 if self.fill else 0.0  # how far past the canvas a crop may run

        notes: list[str] = []  # what the code adjusted, told back to the model

        def erase_boxes(c: dict, i: int, box) -> list[tuple[int, int, int, int, str]]:
            raw = c.get("erase") or []
            if not raw:
                return []
            if not self.fill:
                raise ToolError("erasing is off for this photo; move the crop instead")
            if not isinstance(raw, list) or len(raw) > MAX_ERASE:
                raise ToolError(f"crop {i}: erase takes up to {MAX_ERASE} boxes")
            out = []
            for e in raw:
                try:
                    ex, ey, ew, eh = (float(e[k]) / 100 for k in ("x", "y", "w", "h"))
                except (KeyError, TypeError, ValueError):
                    raise ToolError(f"crop {i}: each erase box needs x, y, w, h in percent and what")
                px = (round(ex * w), round(ey * h), max(1, round(ew * w)), max(1, round(eh * h)))
                bx, by, bw, bh = box
                if px[0] < bx or px[1] < by or px[0] + px[2] > bx + bw or px[1] + px[3] > by + bh:
                    raise ToolError(f"crop {i}: an erase box must be inside the crop")
                out.append((*px, str(e.get("what", ""))[:80]))
            return out

        def boxes(args: dict, need_edges: bool = False, strict: bool = True) -> list[tuple[tuple[int, int, int, int], dict]]:
            """The crops as pixel boxes. A crop just over the limit is pulled in a
            little rather than refused, so a hair's miss doesn't cost a turn.
            strict=False drops bad crops instead of raising (the fallback)."""
            notes.clear()
            crops = args.get("crops")
            if not isinstance(crops, list) or not 1 <= len(crops) <= self.max_crops:
                raise ToolError(f"give one to {self.max_crops} crops")
            out = []
            for i, c in enumerate(crops, start=1):
                try:
                    if not isinstance(c, dict):
                        raise ToolError("each crop is an object with x, y, w, h, ratio and reason")
                    ratio = c.get("ratio", "4:5")
                    if ratio not in RATIOS:
                        raise ToolError(f"crop {i}: ratio must be one of {', '.join(RATIOS)}")
                    box = snap(c, w, h, RATIOS[ratio], outside)
                    erase = erase_boxes(c, i, box)
                    share = fill_share(mask, box) + sum(e[2] * e[3] for e in erase) / (box[2] * box[3])
                    if share > limit:
                        fitted = _pull_inside(mask, box, limit - (share - fill_share(mask, box)))
                        if fitted is None:
                            where = _empty_sides(mask, *box)
                            raise ToolError(
                                f"crop {i} reaches into the empty gray canvas at the {where}; move it or make it "
                                "smaller" if not self.fill else
                                f"crop {i} would be {100 * share:.0f}% generated (gray at the {where}); at most "
                                f"{100 * limit:.0f}% may be, so move it or make it smaller")
                        notes.append(f"crop {i} was a little over the limit, so it was made "
                                     f"{100 * (1 - fitted[2] / box[2]):.0f}% smaller about its center")
                        box = fitted
                        erase = [c for c in (_clip(e, box) for e in erase) if c]
                    gap = fill_share(mask, box)
                    if need_edges:
                        edges = c.get("edges")
                        if not isinstance(edges, dict) or any(not str(edges.get(k, "")).strip()
                                                              for k in ("top", "right", "bottom", "left")):
                            raise ToolError(f"crop {i}: say what each edge (top, right, bottom, left) runs through")
                        if gap > 1 - MIN_VALID and not str(c.get("fill_prompt", "")).strip():
                            raise ToolError(f"crop {i} has gray or runs past the canvas: give fill_prompt, "
                                            "what belongs there")
                    out.append((box, {**c, "_erase": erase, "_gap": gap}))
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

        previews: list[list] = []  # the boxes of each preview

        def preview_crops(args: dict) -> list[dict]:
            picked = boxes(args)
            shown = [b for b, _ in picked]
            if previews and shown == previews[-1]:
                raise ToolError("same crops as the last preview; change them by at least 5% or call finish")
            if len(previews) >= MAX_PREVIEWS:
                raise ToolError(f"that's {MAX_PREVIEWS} previews; call finish with your best crops now")
            previews.append(shown)
            content = [text("; ".join(notes) + ".")] if notes else []
            content += [text("Where the crops are:"), image(jpeg(_overview(small, [b for b, _ in picked], scale)))]
            for i, ((x, y, cw, ch), c) in enumerate(picked, start=1):
                pct = f"x {100 * x / w:.0f}%, y {100 * y / h:.0f}%, w {100 * cw / w:.0f}%, h {100 * ch / h:.0f}%"
                generated = c["_gap"] + sum(e[2] * e[3] for e in c["_erase"]) / (cw * ch)
                line = f"Crop {i}, {c.get('ratio', '4:5')}, as published ({pct})"
                if generated > 1 - MIN_VALID:
                    line += f"; {100 * generated:.0f}% of it will be generated (gray here, erase boxes in magenta)"
                content.append(text(line + ":"))
                content.append(image(jpeg(_crop_preview(rgb, (x, y, cw, ch), c["_erase"]))))
            return content

        

        def finish(args: dict) -> None:
            boxes(args, need_edges=True)
            return None

        edge = {"type": "string"}
        area = {"type": "object", "properties": {**{k: {"type": "number"} for k in ("x", "y", "w", "h")},
                                                 "what": {"type": "string"}}}
        props = {**{k: {"type": "number"} for k in ("x", "y", "w", "h")},
                 "ratio": {"type": "string", "enum": list(RATIOS)},
                 "reason": {"type": "string"},
                 "edges": {"type": "object", "properties": {k: edge for k in ("top", "right", "bottom", "left")}}}
        if self.fill:
            props.update(fill_prompt={"type": "string"}, erase={"type": "array", "items": area})
        box = {"type": "object", "properties": props, "required": ["x", "y", "w", "h", "ratio", "reason"]}
        schema = {"type": "object", "properties": {"crops": {"type": "array", "items": box}}, "required": ["crops"]}
        tools = [
            Tool("preview_crops", f"See where up to {self.max_crops} crops are and how each comes out.", schema, preview_crops),
            Tool("finish", "The final crops, best first, each with what its four edges run through.", schema,
                 finish, final=True),
        ]
        system = SYSTEM.replace("{fill}", WITH_FILL.replace("{pct}", f"{100 * self.fill:.0f}") if self.fill else NO_FILL).replace("{max_crops}", str(self.max_crops))
        first = [
            text(f"Category: {category or 'unknown'}. The canvas is {w}x{h} pixels; gray is empty."),
            image(jpeg(with_ruler(small))),
        ]
        run = run_agent(self.client, self.model_id, system, first, tools, self.max_turns, max_tokens=2000, force=lambda: "finish" if len(previews) >= MAX_PREVIEWS else None)
        log = {"model": self.model_id, **run.summary()}
        if run.final is not None:
            picked = boxes(run.final, need_edges=True)
        else:
            # Out of turns: the crops it last proposed, finish or preview, are still
            # its judgement. Keep the usable ones rather than nothing. Crops that
            # need fill but came without a prompt get a plain one.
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
            [CropChoice(*b, reason=str(c.get("reason", ""))[:300], ratio=c.get("ratio", "4:5"), edges=_edges(c),
                        fill_prompt=str(c.get("fill_prompt", ""))[:300], erase=c["_erase"],
                        fill_share=round(c["_gap"] + sum(e[2] * e[3] for e in c["_erase"]) / (b[2] * b[3]), 4))
             for b, c in picked],
            "agent", log)

def _clip(e, box):
    """An erase box cut to the crop, or None when it is outside."""
    ex, ey, ew, eh, what = e
    x0, y0 = max(ex, box[0]), max(ey, box[1])
    x1, y1 = min(ex + ew, box[0] + box[2]), min(ey + eh, box[1] + box[3])
    return (x0, y0, x1 - x0, y1 - y0, what) if x1 > x0 and y1 > y0 else None

def _crop_preview(rgb: np.ndarray, box, erase) -> np.ndarray:
    """The crop as published (gray past the canvas), erase boxes in magenta."""
    x, y, cw, ch = box
    out = _padded(rgb, x, y, cw, ch, fill=128)
    for ex, ey, ew, eh, _ in erase:
        cv2.rectangle(out, (ex - x, ey - y), (ex - x + ew, ey - y + eh), (255, 0, 255), max(3, cw // 150))
    return shrink(out, 768)


def _edges(c: dict) -> dict:
    edges = c.get("edges") if isinstance(c.get("edges"), dict) else {}
    return {k: str(edges.get(k, ""))[:200] for k in ("top", "right", "bottom", "left")}


def _pull_inside(mask: np.ndarray, box: tuple[int, int, int, int], limit: float, most: float = 0.12):
    """The same crop made smaller about its center, same ratio, until at most
    `limit` of it is not photo. None when that takes more than `most` of its width."""
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    for step in range(1, int(most * 100) + 1):
        k = 1 - step / 100
        nw, nh = max(1, round(w * k)), max(1, round(h * k))
        nx, ny = round(cx - nw / 2), round(cy - nh / 2)
        if fill_share(mask, (nx, ny, nw, nh)) <= limit:
            return nx, ny, nw, nh
    return None


def _padded(img: np.ndarray, x: int, y: int, w: int, h: int, fill=0) -> np.ndarray:
    """img[y:y+h, x:x+w], with `fill` where the box runs past img."""
    ih, iw = img.shape[:2]
    out = np.full((h, w) + img.shape[2:], fill, img.dtype)
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, iw), min(y + h, ih)
    if x1 > x0 and y1 > y0:
        out[y0 - y:y1 - y, x0 - x:x1 - x] = img[y0:y1, x0:x1]
    return out

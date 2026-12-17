"""Runs the straighten and compose agents on photo files, with real Bedrock, and
writes the results next to each other so they can be compared by eye. Nothing is
stored in the database or S3.

    cd apps/api && source .venv/bin/activate
    export BEDROCK_PROFILE=photoblog-bedrock
    export BEDROCK_MODEL_ID=global.anthropic.claude-sonnet-4-6
    python scripts/try_agents.py ~/Pictures/otaru.jpg --category architecture

For each photo, in agent-runs/<name>/:
    0-original.jpg     as taken
    1-rules.jpg        straightened by the line fit alone (whole canvas)
    2-agent.jpg        straightened by the agent (whole canvas, gray where empty)
    crop-1.jpg ...     the agent's crops, in the ratio it picked
    crop-1-fill.png    where pixels were generated, when FILL_ENABLED=true and the
                       crop needed some (empty canvas filled, distractions erased)
    log.json           angles, reasons, every tool call, tokens
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

from app.agents import factory  # noqa: E402
from app.agents.compose_agent import MIN_VALID, _pull_inside  # noqa: E402
from app.services.fill import fill_share  # noqa: E402
from app.agents.preview import with_level_grid  # noqa: E402
from app.config import settings  # noqa: E402
from app.services import exif  # noqa: E402,F401  HEIC support
from app.services.straighten import estimate, warp_full  # noqa: E402


def save(rgb: np.ndarray, path: Path, grid: bool = False) -> None:
    img = Image.fromarray(with_level_grid(rgb) if grid else rgb)
    img.thumbnail((1600, 1600))
    img.save(path, quality=88)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photos", nargs="+", type=Path)
    parser.add_argument("--category", default="architecture", choices=["architecture", "nature", "art", "daily"])
    parser.add_argument("--focal", type=int, default=None, help="35mm-equivalent focal length if the file has no EXIF")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "agent-runs")
    parser.add_argument("--fill-enabled", action="store_true",
                        help="let crops use Stability AI fill and erase (same as FILL_ENABLED=true)")
    args = parser.parse_args()
    if args.fill_enabled:
        settings.fill_enabled = True  # before the agents are built: both read it

    straighten, compose, filler = factory.straighten_agent(), factory.compose_agent(), factory.filler()
    if straighten is None:
        sys.exit("Set BEDROCK_MODEL_ID (and BEDROCK_PROFILE for local runs) first.")
    print(f"model {settings.bedrock_model_id}, profile {settings.bedrock_profile or '(default chain)'}")
    print(f"fill {'on, ' + settings.fill_region if filler else 'off'}\n")

    keystone = True  # pitch and yaw for anything that stands upright, as in the pipeline
    for path in args.photos:
        out = args.out / path.stem
        out.mkdir(parents=True, exist_ok=True)
        with Image.open(path) as img:
            rgb = np.asarray(ImageOps.exif_transpose(img).convert("RGB"))
        started = time.monotonic()

        guess = estimate(rgb, keystone=keystone, focal_35mm=args.focal)
        s = straighten.decide(rgb, category=args.category, keystone=keystone, focal_35mm=args.focal, estimate=guess)
        straight, mask = warp_full(rgb, s.roll_deg, s.pitch_deg, args.focal, s.yaw_deg)
        c = compose.decide(straight, category=args.category, mask=mask)

        save(rgb, out / "0-original.jpg", grid=True)
        save(warp_full(rgb, guess.roll_deg, guess.pitch_deg, args.focal, guess.yaw_deg)[0], out / "1-rules.jpg", grid=True)
        save(straight, out / "2-agent.jpg", grid=True)
        fills = []
        for i, crop in enumerate(c.crops, start=1):
            box = (crop.x, crop.y, crop.w, crop.h)
            if filler is not None and (crop.fill_share > 0.002 or crop.erase):
                try:
                    filled = filler.fill(straight, mask, box, prompt=crop.fill_prompt, erase=[e[:4] for e in crop.erase])
                    save(filled.rgb, out / f"crop-{i}.jpg")
                    Image.fromarray(filled.mask).save(out / f"crop-{i}-fill.png")
                    fills.append({"crop": i, "share": round(filled.fraction, 4), "erased": filled.erased})
                    continue
                except Exception as e:  # show it, then do what the pipeline does
                    fills.append({"crop": i, "error": str(e)[:1000]})
            if fill_share(mask, box) > 1 - MIN_VALID:
                # No fill: shrink about the center until it is photo only, as the
                # compose worker does, rather than save a crop with gray in it.
                box = _pull_inside(mask, box, 1 - MIN_VALID, most=0.6)
                if box is None:
                    continue
            x, y, w, h = box
            save(straight[y:y + h, x:x + w], out / f"crop-{i}.jpg")

        log = {
            "photo": str(path), "category": args.category, "seconds": round(time.monotonic() - started, 1),
            "rules": {"roll": guess.roll_deg, "pitch": guess.pitch_deg, "yaw": guess.yaw_deg, "roll_from": guess.roll_from,
                      "fit_lines": list(guess.fit_lines), "fit_error": guess.fit_error},
            "straighten": {"roll": s.roll_deg, "pitch": s.pitch_deg, "yaw": s.yaw_deg, "method": s.method,
                           "reason": s.reason, **s.log},
            "compose": {"method": c.method, "crops": [vars(x) for x in c.crops], "fill": fills, **c.log},
        }
        (out / "log.json").write_text(json.dumps(log, indent=2, ensure_ascii=False, default=str))

        tokens = s.log.get("input_tokens", 0) + c.log.get("input_tokens", 0)
        print(f"{path.name}: {log['seconds']}s, {tokens} input tokens")
        print(f"  rules     roll {guess.roll_deg:+.2f}  pitch {guess.pitch_deg:+.2f}  yaw {guess.yaw_deg:+.2f}  ({guess.roll_from})")
        print(f"  agent     roll {s.roll_deg:+.2f}  pitch {s.pitch_deg:+.2f}  yaw {s.yaw_deg:+.2f}  "
              f"in {s.log.get('turns')} turns: {s.reason}")
        for i, crop in enumerate(c.crops, start=1):
            print(f"  crop {i}    {crop.ratio}  {crop.reason}")
            print(f"            edges: {crop.edges}")
            if crop.fill_share > 0.002 or crop.erase:
                print(f"            generated {100 * crop.fill_share:.1f}%: fill '{crop.fill_prompt}', "
                      f"erase {[e[4] for e in crop.erase]}")
        for f in fills:
            if "error" in f:
                print(f"  fill failed on crop {f['crop']}, saved it shrunk to photo only:\n    {f['error']}")
        print(f"  -> {out}/\n")


if __name__ == "__main__":
    main()

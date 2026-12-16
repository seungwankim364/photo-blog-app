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
    parser.add_argument("--out", type=Path, default=Path("agent-runs"))
    args = parser.parse_args()

    straighten, compose = factory.straighten_agent(), factory.compose_agent()
    if straighten is None:
        sys.exit("Set BEDROCK_MODEL_ID (and BEDROCK_PROFILE for local runs) first.")
    print(f"model {settings.bedrock_model_id}, profile {settings.bedrock_profile or '(default chain)'}\n")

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
        for i, crop in enumerate(c.crops, start=1):
            save(straight[crop.y:crop.y + crop.h, crop.x:crop.x + crop.w], out / f"crop-{i}.jpg")

        log = {
            "photo": str(path), "category": args.category, "seconds": round(time.monotonic() - started, 1),
            "rules": {"roll": guess.roll_deg, "pitch": guess.pitch_deg, "yaw": guess.yaw_deg, "roll_from": guess.roll_from,
                      "fit_lines": list(guess.fit_lines), "fit_error": guess.fit_error},
            "straighten": {"roll": s.roll_deg, "pitch": s.pitch_deg, "yaw": s.yaw_deg, "method": s.method,
                           "reason": s.reason, **s.log},
            "compose": {"method": c.method, "crops": [vars(x) for x in c.crops], **c.log},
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
        print(f"  -> {out}/\n")


if __name__ == "__main__":
    main()

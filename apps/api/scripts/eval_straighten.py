"""Regression check for straightening: runs the line fit, and the straighten agent
when Bedrock is set up, on the "before" photos in tests/photos/style/ and compares
the angles with what the photographer did by hand (expected.json). Run it after
every prompt change to see whether anything got worse.

    cd apps/api && source .venv/bin/activate
    python scripts/eval_straighten.py                  # line fit only, no Bedrock
    export BEDROCK_PROFILE=photoblog-bedrock
    export BEDROCK_MODEL_ID=global.anthropic.claude-sonnet-4-6
    python scripts/eval_straighten.py                  # line fit and agent
    python scripts/eval_straighten.py tower train      # just these

Exit code 1 when the agent misses any photo, so it can gate a prompt change.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

from app.agents import factory  # noqa: E402
from app.services.straighten import estimate  # noqa: E402

STYLE = Path(__file__).resolve().parents[1] / "tests" / "photos" / "style"
AXES = ("roll", "pitch", "yaw")


def misses(got: dict, want: dict, tol: dict) -> list[str]:
    return [f"{a} {got[a]:+.1f} (want {want[a]:+.1f})" for a in AXES if abs(got[a] - want[a]) > tol[a]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help="photo names from expected.json (default: all)")
    args = parser.parse_args()

    expected = json.loads((STYLE / "expected.json").read_text())
    tol, photos = expected["tolerance"], expected["photos"]
    names = args.names or list(photos)
    agent = factory.straighten_agent()
    if agent is None:
        print("No BEDROCK_MODEL_ID: checking the line fit only.\n")

    failed = 0
    for name in names:
        want = photos[name]
        with Image.open(STYLE / f"{name}-before.jpg") as img:
            rgb = np.asarray(ImageOps.exif_transpose(img).convert("RGB"))
        guess = estimate(rgb, keystone=True, focal_35mm=None)
        fit = {"roll": guess.roll_deg, "pitch": guess.pitch_deg, "yaw": guess.yaw_deg}
        fit_miss = misses(fit, want, tol)
        line = f"{name:9} hand {want['roll']:+5.1f} {want['pitch']:+5.1f} {want['yaw']:+5.1f}"
        line += f" | fit {fit['roll']:+5.1f} {fit['pitch']:+5.1f} {fit['yaw']:+5.1f} {'ok' if not fit_miss else 'off'}"
        if agent is not None:
            d = agent.decide(rgb, category=None, keystone=True, focal_35mm=None, estimate=guess)
            got = {"roll": d.roll_deg, "pitch": d.pitch_deg, "yaw": d.yaw_deg}
            agent_miss = misses(got, want, tol)
            failed += bool(agent_miss)
            line += f" | agent {got['roll']:+5.1f} {got['pitch']:+5.1f} {got['yaw']:+5.1f} "
            line += "ok" if not agent_miss else "MISS: " + ", ".join(agent_miss)
            line += f" ({d.log.get('turns')} turns)"
        print(line)

    print(f"\ntolerance: roll ±{tol['roll']}, pitch ±{tol['pitch']}, yaw ±{tol['yaw']} degrees")
    if agent is not None:
        print(f"agent: {len(names) - failed} of {len(names)} within tolerance")
        sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

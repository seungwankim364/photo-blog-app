"""Classify agent: asked only when CLIP isn't sure which category a photo is."""

from dataclasses import dataclass

from PIL import Image

from app.agents.bedrock import ModelClient, Tool, ToolError, image, run_agent, text
from app.models.photo import CATEGORIES

SYSTEM = """You sort photos for a photo blog into exactly one category:
- architecture: buildings, facades, interiors, bridges, streets where the built structure is the subject
- nature: landscapes, sky, water, plants, animals, where nature is the subject
- art: artworks, exhibitions, murals, sculptures, objects shot as art
- daily: people, food, everyday scenes, anything else
Pick the one the photographer would file it under, with your confidence from 0 to 1 \
and one short sentence on why. Call set_category."""


@dataclass
class ClassifyDecision:
    category: str
    confidence: float
    reason: str
    log: dict


class ClassifyAgent:
    def __init__(self, client: ModelClient, model_id: str, max_turns: int = 2):
        self.client, self.model_id, self.max_turns = client, model_id, max_turns

    def decide(self, img: Image.Image, clip_guess: str | None, clip_confidence: float | None) -> ClassifyDecision | None:
        import io

        def set_category(args: dict) -> None:
            if args.get("category") not in CATEGORIES:
                raise ToolError(f"category must be one of {', '.join(CATEGORIES)}")
            return None

        small = img.convert("RGB")
        small.thumbnail((768, 768))
        buf = io.BytesIO()
        small.save(buf, "JPEG", quality=80)
        tools = [Tool("set_category", "The category of this photo.",
                      {"type": "object", "properties": {"category": {"type": "string", "enum": list(CATEGORIES)},
                                                        "confidence": {"type": "number"}, "reason": {"type": "string"}},
                       "required": ["category", "confidence", "reason"]}, set_category, final=True)]
        hint = f"An image model guessed {clip_guess} ({(clip_confidence or 0) * 100:.0f}% sure)." if clip_guess else ""
        run = run_agent(self.client, self.model_id, SYSTEM, [text(f"Which category? {hint}"), image(buf.getvalue())],
                        tools, self.max_turns, max_tokens=300)
        if run.final is None:
            return None
        confidence = min(1.0, max(0.0, float(run.final.get("confidence") or 0)))
        return ClassifyDecision(run.final["category"], round(confidence, 3), str(run.final.get("reason", ""))[:300],
                                {"model": self.model_id, **run.summary()})

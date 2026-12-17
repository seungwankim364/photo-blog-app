"""The agents the workers use, or None when Bedrock isn't configured (then the
rule-based code does the work)."""

from app.agents.bedrock import get_bedrock, get_stability
from app.config import settings


def straighten_agent():
    if not settings.bedrock_model_id:
        return None
    from app.agents.straighten_agent import StraightenAgent

    return StraightenAgent(get_bedrock(), settings.bedrock_model_id, settings.agent_max_turns)


def compose_agent():
    if not settings.bedrock_model_id:
        return None
    from app.agents.compose_agent import ComposeAgent

    return ComposeAgent(get_bedrock(), settings.bedrock_model_id, settings.compose_max_turns,
                    fill_max_share=settings.fill_max_share if settings.fill_enabled else 0.0,
                    max_crops=settings.compose_max_crops)

def filler():
    """Stability AI fill and erase, or None when off."""
    if not settings.fill_enabled:
        return None
    from app.services.fill import Filler

    return Filler(get_stability(), settings.fill_erase_model_id, settings.fill_outpaint_model_id)


def classify_agent():
    model = settings.bedrock_fast_model_id or settings.bedrock_model_id
    if not model:
        return None
    from app.agents.classify_agent import ClassifyAgent

    return ClassifyAgent(get_bedrock(), model)

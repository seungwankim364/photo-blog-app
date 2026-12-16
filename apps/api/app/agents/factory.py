"""The agents the workers use, or None when Bedrock isn't configured (then the
rule-based code does the work)."""

from app.agents.bedrock import get_bedrock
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

    return ComposeAgent(get_bedrock(), settings.bedrock_model_id, settings.agent_max_turns)


def classify_agent():
    model = settings.bedrock_fast_model_id or settings.bedrock_model_id
    if not model:
        return None
    from app.agents.classify_agent import ClassifyAgent

    return ClassifyAgent(get_bedrock(), model)

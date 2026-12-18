"""The tool-use loop on Bedrock's Converse API, and the client it runs on.

Converse is the same for every model on Bedrock, so switching models is only the
model id. Images go in as raw JPEG bytes inside message content blocks.
"""

import io
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Protocol

from app.config import settings

log = logging.getLogger("agents")


class ModelClient(Protocol):
    """What the loop needs from boto3's bedrock-runtime client. Tests pass a fake."""

    def converse(self, **kwargs: Any) -> dict: ...


@lru_cache
def get_bedrock() -> ModelClient:
    import boto3
    from botocore.config import Config

    session = boto3.Session(profile_name=settings.bedrock_profile or None, region_name=settings.bedrock_region)
    # Throttling is retried by botocore itself (adaptive mode backs off).
    return session.client("bedrock-runtime", config=Config(retries={"mode": "adaptive", "max_attempts": 4}, read_timeout=120))


@lru_cache
def get_stability():
    """bedrock-runtime in the US, for Stability AI's image tools."""
    import boto3
    from botocore.config import Config

    profile = settings.fill_profile or settings.bedrock_profile or None
    session = boto3.Session(profile_name=profile, region_name=settings.fill_region)
    return session.client("bedrock-runtime", config=Config(retries={"mode": "adaptive", "max_attempts": 4}, read_timeout=180))


def agents_enabled() -> bool:
    return bool(settings.bedrock_model_id)


# ---- message content helpers ----

def text(value: str) -> dict:
    return {"text": value}


def image(jpeg: bytes) -> dict:
    return {"image": {"format": "jpeg", "source": {"bytes": jpeg}}}


def jpeg(rgb, quality: int = 80) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=quality)
    return buf.getvalue()


# ---- the loop ----

@dataclass
class Tool:
    name: str
    description: str
    schema: dict
    # Runs the tool. Returns content blocks shown to the model (text, images).
    # For a final tool: returns None to accept and end, or content explaining what
    # was wrong so the model can try again.
    run: Callable[[dict], list[dict] | None]
    final: bool = False

    def spec(self) -> dict:
        return {"toolSpec": {"name": self.name, "description": self.description, "inputSchema": {"json": self.schema}}}


class ToolError(ValueError):
    """Raised inside a tool for bad input. The message goes back to the model."""


@dataclass
class AgentRun:
    final: dict | None = None  # input of the final tool call, None if the agent never finished
    turns: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    calls: list[dict] = field(default_factory=list)  # every tool call, for the log

    def summary(self) -> dict:
        return {"turns": self.turns, "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
                "calls": self.calls, "finished": self.final is not None}


def _choice(force) -> dict:
    name = force() if force else None
    return {"tool": {"name": name}} if name else {"any": {}}

def run_agent(
    client: ModelClient,
    model_id: str,
    system: str,
    first_message: list[dict],
    tools: list[Tool],
    max_turns: int,
    max_tokens: int = 1024,
    force=None,
) -> AgentRun:
    """Talks to the model until it calls a final tool, or max_turns model calls."""
    by_name = {t.name: t for t in tools}
    messages = [{"role": "user", "content": first_message}]
    run = AgentRun()
    while run.turns < max_turns:
        run.turns += 1
        res = client.converse(
            modelId=model_id,
            system=[{"text": system}],
            messages=messages,
            toolConfig={"tools": [t.spec() for t in tools], "toolChoice": _choice(force)},
            inferenceConfig={"maxTokens": max_tokens, "temperature": 0},
        )
        usage = res.get("usage", {})
        run.input_tokens += usage.get("inputTokens", 0)
        run.output_tokens += usage.get("outputTokens", 0)
        reply = res["output"]["message"]
        messages.append(reply)

        uses = [block["toolUse"] for block in reply["content"] if "toolUse" in block]
        if not uses:
            messages.append({"role": "user", "content": [text("Use one of the tools.")]})
            continue

        results = []
        for use in uses:
            tool = by_name.get(use["name"])
            run.calls.append({"tool": use["name"], "input": use["input"]})
            if tool is None:
                content, status = [text(f"No tool named {use['name']}.")], "error"
            else:
                try:
                    content, status = tool.run(use["input"]), "success"
                except ToolError as e:
                    content, status = [text(str(e))], "error"
                if tool.final and status == "success" and content is None:
                    run.final = use["input"]
                    return run
            results.append({"toolResult": {"toolUseId": use["toolUseId"], "content": content or [text("ok")], "status": status}})
        messages.append({"role": "user", "content": results})
    log.warning("agent stopped after %d turns without finishing", run.turns)
    return run

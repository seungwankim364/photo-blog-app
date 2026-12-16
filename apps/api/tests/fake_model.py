"""A stand-in for Bedrock's Converse: plays back tool calls from a script and keeps
every request, so tests can check what the agent sent and saw."""

import itertools


def tool_use(name: str, **inputs) -> dict:
    return {"name": name, "input": inputs}


class ScriptedModel:
    def __init__(self, *turns):
        """Each turn is a list of tool_use(...) dicts, or a callable that gets the
        messages so far and returns that list, or an exception to raise."""
        self.turns = list(turns)
        self.requests: list[dict] = []
        self._ids = itertools.count(1)

    def converse(self, **kwargs) -> dict:
        # The agent keeps appending to the same list, so keep a copy of it as it was.
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        if not self.turns:
            raise AssertionError("the agent called the model more times than the script has turns")
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        if callable(turn):
            turn = turn(kwargs["messages"])
        content = [{"toolUse": {"toolUseId": f"t{next(self._ids)}", **t}} for t in turn]
        return {"output": {"message": {"role": "assistant", "content": content}},
                "stopReason": "tool_use", "usage": {"inputTokens": 1000, "outputTokens": 50, "totalTokens": 1050}}

    def tool_results(self, request: int = -1) -> list[dict]:
        """The toolResult blocks the agent sent in a request (default: the last one)."""
        last = self.requests[request]["messages"][-1]["content"]
        return [b["toolResult"] for b in last if "toolResult" in b]


def texts(result: dict) -> str:
    return " ".join(b["text"] for b in result["content"] if "text" in b)


def images(result: dict) -> list[bytes]:
    return [b["image"]["source"]["bytes"] for b in result["content"] if "image" in b]

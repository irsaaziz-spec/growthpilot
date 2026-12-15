"""A scripted stand-in for ``anthropic.Anthropic`` so the AI layer is tested offline."""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any


def text_block(text: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=text)


def thinking_block() -> SimpleNamespace:
    return SimpleNamespace(type="thinking", thinking="", signature="sig")


def tool_use(tool_id: str, name: str, tool_input: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=tool_id, name=name, input=tool_input)


def message(content: list[Any], stop_reason: str = "end_turn") -> SimpleNamespace:
    return SimpleNamespace(
        content=content, stop_reason=stop_reason, model="claude-opus-5-5", usage=None
    )


def parsed(output: Any, stop_reason: str = "end_turn") -> SimpleNamespace:
    return SimpleNamespace(
        parsed_output=output,
        stop_reason=stop_reason,
        model="claude-opus-5-5",
        usage=None,
        stop_details=SimpleNamespace(category="cyber") if stop_reason == "refusal" else None,
    )


class _Messages:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def _next(self, kwargs: dict[str, Any]) -> Any:
        self.calls.append(copy.copy({**kwargs, "messages": list(kwargs["messages"])}))
        if not self.responses:
            raise AssertionError("FakeAnthropic ran out of scripted responses")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def parse(self, **kwargs: Any) -> Any:
        return self._next(kwargs)

    def create(self, **kwargs: Any) -> Any:
        return self._next(kwargs)


class FakeAnthropic:
    def __init__(self, responses: list[Any]) -> None:
        self.beta = SimpleNamespace(messages=_Messages(responses))

    @property
    def calls(self) -> list[dict[str, Any]]:
        calls: list[dict[str, Any]] = self.beta.messages.calls
        return calls

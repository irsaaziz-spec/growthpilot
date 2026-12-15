"""Thin, testable wrapper around the Anthropic Messages API (beta surface).

* Default model ``claude-opus-5-5`` with an explicit ``effort`` (its default is medium).
* Server-side refusal fallback is opted in (``fallbacks="default"``): if a safety
  classifier declines a request, the API retries on Anthropic's recommended model.
* ``stop_reason`` is checked *before* reading content (refusals return HTTP 200).
* Credentials resolve like the SDK does: ``ANTHROPIC_API_KEY``, ``ANTHROPIC_AUTH_TOKEN``
  or an ``ant auth login`` profile. Without any, GrowthPilot runs fully offline.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Literal, TypeVar

from pydantic import BaseModel

from growthpilot.config import LLMMode, Settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)
FALLBACK_BETA = "server-side-fallback-2026-07-01"
#: Models that accept the server-side refusal fallback. Others (e.g. Haiku) get no
#: ``fallbacks`` field, so switching ``GROWTHPILOT_CLAUDE_MODEL`` never breaks requests.
SERVER_FALLBACK_MODELS = frozenset(
    {
        "claude-opus-5-5",
        "claude-opus-5",
        "claude-sonnet-5-5",
        "claude-fable-5-2",
        "claude-fable-5-1",
        "claude-mythos-5-2",
        "claude-mythos-5-1",
    }
)


class LLMError(RuntimeError):
    """The model call failed or returned an unusable response."""


class LLMRefusalError(LLMError):
    """A safety classifier declined the request (after any fallback)."""


class LLMUnavailableError(LLMError):
    """Claude mode was requested but no credentials are configured."""


def claude_credentials_available() -> bool:
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    if os.environ.get("ANTHROPIC_PROFILE"):
        return True
    config_home = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return (config_home / "anthropic").is_dir()


def resolve_mode(mode: LLMMode) -> Literal["claude", "offline"]:
    if mode == "auto":
        return "claude" if claude_credentials_available() else "offline"
    if mode == "claude" and not claude_credentials_available():
        raise LLMUnavailableError(
            "Claude mode needs credentials: run `ant auth login` or set ANTHROPIC_API_KEY."
        )
    return mode


class ClaudeClient:
    """Structured outputs (``parse``) and tool-use turns (``create``) with shared safeguards."""

    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        if client is None:
            import anthropic  # local import keeps offline mode free of SDK start-up cost

            client = anthropic.Anthropic()
        self._client: Any = client
        self.model = settings.claude_model
        self.effort = settings.claude_effort
        self.max_tokens = settings.claude_max_tokens

    def _common(self) -> dict[str, Any]:
        common: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "output_config": {"effort": self.effort},
        }
        if self.model in SERVER_FALLBACK_MODELS:
            common |= {"betas": [FALLBACK_BETA], "fallbacks": "default"}
        return common

    def parse(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        output_format: type[T],
        cache: bool = False,
    ) -> T:
        kwargs: dict[str, Any] = {**self._common(), "system": system, "messages": messages}
        if cache:
            kwargs["cache_control"] = {"type": "ephemeral"}
        response = self._client.beta.messages.parse(output_format=output_format, **kwargs)
        self._check(response)
        parsed = response.parsed_output
        if parsed is None:
            raise LLMError("The model returned no structured output.")
        if not isinstance(parsed, output_format):
            raise LLMError(f"Expected {output_format.__name__}, got {type(parsed).__name__}")
        return parsed

    def create(
        self, *, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> Any:
        response = self._client.beta.messages.create(
            **self._common(),
            system=system,
            messages=messages,
            tools=tools,
            cache_control={"type": "ephemeral"},  # the agent loop re-sends a stable prefix
        )
        self._check(response)
        return response

    @staticmethod
    def _check(response: Any) -> None:
        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None) if details else None
            raise LLMRefusalError(f"Request declined (category: {category}).")
        if response.stop_reason == "max_tokens":
            raise LLMError("Response hit max_tokens; increase GROWTHPILOT_CLAUDE_MAX_TOKENS.")
        for entry in getattr(getattr(response, "usage", None), "iterations", None) or []:
            if getattr(entry, "type", None) == "fallback_message":
                logger.info("Request was served by fallback model %s", response.model)

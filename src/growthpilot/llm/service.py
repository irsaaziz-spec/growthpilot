"""Entry point used by the pipeline: fact sheet → brief → campaigns, in either mode.

If Claude is unavailable or a call fails, the run does not fail: it degrades to the
deterministic offline generator and records why, so scheduled runs stay green.
"""

from __future__ import annotations

import logging
from typing import Any

from growthpilot.config import LLMMode, Settings
from growthpilot.llm.brief import brief_offline, brief_with_claude
from growthpilot.llm.client import ClaudeClient, LLMError, resolve_mode
from growthpilot.llm.copywriter import campaign_offline, campaigns_with_claude
from growthpilot.llm.factsheet import build_fact_sheet

logger = logging.getLogger(__name__)


def generate_ai_outputs(
    results: dict[str, Any], settings: Settings, mode: LLMMode, *, client: Any | None = None
) -> dict[str, Any]:
    facts = build_fact_sheet(results)
    notes: list[str] = []
    try:
        resolved = resolve_mode(mode)
    except LLMError as exc:
        notes.append(str(exc))
        resolved = "offline"

    if resolved == "claude":
        try:
            claude = ClaudeClient(settings, client=client)
            brief, grounding = brief_with_claude(claude, facts)
            campaigns = campaigns_with_claude(claude, results["segments"])
            return {
                "mode": "claude",
                "model": settings.claude_model,
                "effort": settings.claude_effort,
                "fact_sheet": facts,
                "brief": brief.model_dump(),
                "grounding": grounding.as_dict(),
                "campaigns": campaigns,
                "notes": notes,
            }
        except Exception as exc:  # never let the AI layer break a scheduled run
            logger.warning("Claude generation failed, using offline mode: %s", exc)
            notes.append(f"Claude call failed ({type(exc).__name__}); offline fallback used.")

    brief, grounding = brief_offline(facts)
    return {
        "mode": "offline",
        "model": None,
        "effort": None,
        "fact_sheet": facts,
        "brief": brief.model_dump(),
        "grounding": grounding.as_dict(),
        "campaigns": [campaign_offline(seg) for seg in results["segments"]],
        "notes": notes
        or ["Offline mode: set ANTHROPIC_API_KEY (or run `ant auth login`) to use Claude."],
    }

"""Ask GrowthPilot: a tool-using analytics agent (manual Messages-API loop).

The loop is written out (rather than using the SDK tool runner) so every tool call
is validated, logged and capped: SQL goes through :class:`SafeSQL`, the number of
turns is bounded, and the full assistant content (including thinking blocks) is
appended unchanged so the conversation prefix stays valid across turns.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import polars as pl

from growthpilot.llm.client import ClaudeClient, LLMError
from growthpilot.llm.prompts import SQL_ANALYST_SYSTEM
from growthpilot.llm.schemas import AgentAnswer, AgentToolCall
from growthpilot.llm.sql import SafeSQL, UnsafeQueryError

logger = logging.getLogger(__name__)

TOOLS: list[dict[str, Any]] = [
    {
        "name": "run_sql",
        "description": (
            "Run one read-only DuckDB SELECT over the tables customers, segments, "
            "budget_curve and readout. Returns columns and up to 50 rows as JSON. Use "
            "aggregates (AVG, SUM, COUNT, GROUP BY) rather than pulling raw rows."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "A single SELECT statement."}
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_fact_sheet",
        "description": (
            "Return the fact sheet of the latest pipeline run: campaign effects with "
            "CIs, causal segments, targeting results, unit economics, bandit results."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
    },
]


def analyst_tables(results: dict[str, Any], customers: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """Flatten a run's results into the agent's relational view."""
    segments = pl.DataFrame(
        [
            {
                "code": s["code"],
                "rule": s["rule"],
                "share": s["share"],
                "recommended_campaign": s["recommended_arm"],
                "uplift_mens_email": s["uplift"]["mens_email"]["value"],
                "uplift_womens_email": s["uplift"]["womens_email"]["value"],
                "ci_low_best": s["uplift"][s["recommended_arm"]]["ci_low"],
                "ci_high_best": s["uplift"][s["recommended_arm"]]["ci_high"],
            }
            for s in results["segments"]
        ]
    )
    budget_curve = pl.DataFrame(
        [
            {
                "strategy": c["key"],
                "budget": p["budget"],
                "incremental_visits_per_1000": p["visit"]["value"] * 1000,
                "ci_low": p["visit"]["ci_low"] * 1000,
                "ci_high": p["visit"]["ci_high"] * 1000,
            }
            for c in results["policy"]["curves"]
            for p in c["points"]
        ]
    )
    readout = pl.DataFrame(
        [
            {
                "outcome": r["outcome"],
                "arm": r["arm"],
                "control_mean": r["control_mean"],
                "treated_mean": r["treated_mean"],
                "effect": r["effect"]["value"],
                "ci_low": r["effect"]["ci_low"],
                "ci_high": r["effect"]["ci_high"],
                "p_value_holm": r["p_value_holm"],
            }
            for r in results["readout"]
        ]
    )
    return {
        "customers": customers,
        "segments": segments,
        "budget_curve": budget_curve,
        "readout": readout,
    }


class AnalystAgent:
    def __init__(
        self,
        client: ClaudeClient,
        sql: SafeSQL,
        facts: dict[str, Any],
        *,
        max_turns: int = 10,
    ) -> None:
        self.client, self.sql, self.facts, self.max_turns = client, sql, facts, max_turns

    @classmethod
    def from_artifacts(
        cls, client: ClaudeClient, artifacts_dir: Path, *, max_turns: int = 10
    ) -> AnalystAgent:
        latest = artifacts_dir / "latest"
        results = json.loads((latest / "results.json").read_text())
        customers = pl.read_parquet(latest / "customers.parquet")
        sql = SafeSQL(analyst_tables(results, customers))
        return cls(client, sql, results["ai"]["fact_sheet"], max_turns=max_turns)

    def _run_tool(self, name: str, tool_input: dict[str, Any]) -> tuple[bool, str]:
        try:
            if name == "run_sql":
                query = tool_input.get("query")
                if not isinstance(query, str) or not query.strip():
                    return False, "Error: `query` must be a non-empty string."
                return True, json.dumps(self.sql.query(query))
            if name == "get_fact_sheet":
                return True, json.dumps(self.facts)
            return False, f"Error: unknown tool {name!r}."
        except UnsafeQueryError as exc:
            return False, f"Rejected: {exc}"
        except Exception as exc:  # surface SQL errors to the model so it can retry
            return False, f"Error: {type(exc).__name__}: {exc}"

    def ask(self, question: str) -> AgentAnswer:
        messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
        calls: list[AgentToolCall] = []
        for turn in range(1, self.max_turns + 1):
            response = self.client.create(system=SQL_ANALYST_SYSTEM, messages=messages, tools=TOOLS)
            # Append the full content (thinking blocks included) exactly as returned.
            messages.append({"role": "assistant", "content": response.content})
            if response.stop_reason == "pause_turn":
                continue
            tool_uses = [b for b in response.content if b.type == "tool_use"]
            if not tool_uses:
                answer = "\n".join(b.text for b in response.content if b.type == "text").strip()
                return AgentAnswer(
                    question=question,
                    answer=answer,
                    tool_calls=calls,
                    turns=turn,
                    model=str(getattr(response, "model", self.client.model)),
                )
            results = []
            for block in tool_uses:
                ok, payload = self._run_tool(block.name, dict(block.input))
                logger.info("tool %s ok=%s", block.name, ok)
                calls.append(
                    AgentToolCall(
                        tool=block.name, input=dict(block.input), ok=ok, preview=payload[:300]
                    )
                )
                result: dict[str, Any] = {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": payload,
                }
                if not ok:
                    result["is_error"] = True
                results.append(result)
            # All results go back in ONE user message (keeps parallel tool use working).
            messages.append({"role": "user", "content": results})
        raise LLMError(f"The agent did not finish within {self.max_turns} turns.")

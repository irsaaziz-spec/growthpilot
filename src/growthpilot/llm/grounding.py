"""Numeric grounding guardrail: every number the LLM writes must trace to the facts.

LLMs are fluent at inventing plausible statistics. Before a brief is published, we
extract each number from its text and check it against the fact sheet (allowing
for display rounding). Ungrounded numbers trigger one self-correction round; if any
remain, the brief is flagged in the dashboard instead of silently shipping.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

_NUMBER = re.compile(r"(?<![A-Za-z])[-−]?\$?\d[\d,]*(?:\.\d+)?")
#: Structural numbers that never need grounding (counts, months, "per 1,000").
_ALWAYS_OK = {float(i) for i in range(0, 13)} | {100.0, 1000.0}


@dataclass
class GroundingReport:
    checked: int = 0
    ungrounded: list[str] = field(default_factory=list)
    repaired: bool = False

    @property
    def passed(self) -> bool:
        return not self.ungrounded

    def as_dict(self) -> dict[str, Any]:
        return {
            "checked_numbers": self.checked,
            "ungrounded": self.ungrounded,
            "repaired": self.repaired,
            "passed": self.passed,
        }


def _parse(token: str) -> tuple[float, int]:
    cleaned = token.replace("−", "-").replace("$", "").replace(",", "")
    decimals = len(cleaned.split(".")[1]) if "." in cleaned else 0
    return float(cleaned), decimals


def _walk(obj: Any) -> Iterable[float]:
    if isinstance(obj, bool):
        return
    if isinstance(obj, int | float):
        yield float(obj)
    elif isinstance(obj, str):
        for tok in _NUMBER.findall(obj):
            yield _parse(tok)[0]
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk(k)
            yield from _walk(v)
    elif isinstance(obj, list | tuple):
        for v in obj:
            yield from _walk(v)


def fact_values(facts: dict[str, Any]) -> list[float]:
    values = set(_walk(facts))
    values |= {v * 100 for v in values if 0 < abs(v) <= 1}  # fractions quoted as percent
    return sorted(values)


def check_grounding(text: str, facts: dict[str, Any]) -> GroundingReport:
    """Return every number in ``text`` that does not match a fact (up to rounding)."""
    candidates = fact_values(facts)
    report = GroundingReport()
    for token in _NUMBER.findall(text):
        value, decimals = _parse(token)
        report.checked += 1
        if abs(value) in _ALWAYS_OK:
            continue
        tol = 0.5 * 10 ** (-decimals) + 1e-9
        if not any(abs(abs(value) - abs(c)) <= tol for c in candidates):
            report.ungrounded.append(token)
    report.ungrounded = sorted(set(report.ungrounded))
    return report


def text_of(model_json: dict[str, Any]) -> str:
    """Flatten a structured output to text for checking."""
    return json.dumps(model_json, ensure_ascii=False)

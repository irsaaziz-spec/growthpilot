"""Turning effect estimates into decisions: who gets which campaign, under a budget.

A *targeting strategy* produces two things for every customer:

* ``priority`` – how strongly we want to contact them (higher first), and
* ``best_arm`` – which campaign they should get if contacted.

:func:`budget_actions` then contacts the top ``budget`` fraction and leaves everyone
else untreated (arm 0). Evaluating a strategy across budgets gives the *budget
curve*, the core artefact a growth team uses to pick an operating point.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from growthpilot.data.features import FloatArray, IntArray
from growthpilot.data.hillstrom import ARM_KEYS


@dataclass(frozen=True)
class Strategy:
    key: str
    label: str
    description: str
    priority: FloatArray
    best_arm: IntArray


def budget_actions(strategy: Strategy, budget: float) -> IntArray:
    """Contact the top ``budget`` share by priority with their best arm; others get arm 0."""
    if not 0.0 <= budget <= 1.0:
        raise ValueError("budget must be within [0, 1]")
    n = len(strategy.priority)
    k = round(budget * n)
    actions = np.zeros(n, dtype=np.int64)
    if k:
        top = np.argsort(strategy.priority, kind="mergesort")[::-1][:k]
        actions[top] = strategy.best_arm[top]
    return actions


def uplift_strategy(effects: FloatArray, *, key: str, label: str, description: str) -> Strategy:
    """Rank by the best predicted uplift; send the campaign with the largest uplift."""
    return Strategy(
        key=key,
        label=label,
        description=description,
        priority=effects.max(axis=1),
        best_arm=effects.argmax(axis=1).astype(np.int64) + 1,
    )


def single_campaign_strategy(
    effects: FloatArray, arm: int, *, key: str, label: str, description: str
) -> Strategy:
    """Rank by uplift of one fixed campaign (targeting without personalisation)."""
    return Strategy(
        key=key,
        label=label,
        description=description,
        priority=effects[:, arm - 1],
        best_arm=np.full(effects.shape[0], arm, dtype=np.int64),
    )


def response_strategy(outcomes: FloatArray, *, key: str = "response") -> Strategy:
    """Classic propensity targeting: rank by P(visit | e-mailed), ignoring the baseline.

    ``outcomes`` is ``(n, n_arms)`` predicted outcomes μ_k(x). This is what most
    "AI marketing" tools do – and it spends budget on customers who would have
    visited anyway.
    """
    treated = outcomes[:, 1:]
    return Strategy(
        key=key,
        label="Response model",
        description="Classic targeting: highest predicted visit probability when e-mailed.",
        priority=treated.max(axis=1),
        best_arm=treated.argmax(axis=1).astype(np.int64) + 1,
    )


def random_strategy(n: int, arm: int, *, seed: int, key: str = "random") -> Strategy:
    rng = np.random.default_rng(seed)
    return Strategy(
        key=key,
        label="Random targeting",
        description="Random customers receive the best average campaign (no model).",
        priority=rng.random(n),
        best_arm=np.full(n, arm, dtype=np.int64),
    )


def blast_strategy(
    n: int, arm: int, *, label: str = "Best single campaign to everyone"
) -> Strategy:
    """One-size-fits-all: every customer gets the same campaign."""
    return Strategy(
        key=f"blast_{ARM_KEYS[arm]}",
        label=label,
        description="One-size-fits-all campaign to the whole base.",
        priority=np.zeros(n),
        best_arm=np.full(n, arm, dtype=np.int64),
    )


def profit_actions(
    effects: FloatArray, *, value_per_unit: float, cost_per_contact: float
) -> IntArray:
    """Unconstrained profit-maximising policy: contact iff value·τ̂_best > cost."""
    best = effects.argmax(axis=1).astype(np.int64) + 1
    gain = effects.max(axis=1) * value_per_unit - cost_per_contact
    return np.where(gain > 0, best, 0).astype(np.int64)

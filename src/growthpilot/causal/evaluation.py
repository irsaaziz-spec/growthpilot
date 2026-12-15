"""Experiment readouts, heterogeneity scans and policy evaluation with uncertainty."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
from scipy import stats

from growthpilot.causal.metrics import (
    Estimate,
    bootstrap_ci,
    dr_contributions,
    normal_ci,
    qini_coefficient,
    uplift_at_k,
)
from growthpilot.causal.policy import Strategy, budget_actions
from growthpilot.data.features import CausalData, FloatArray
from growthpilot.data.hillstrom import ARM_KEYS, ARM_LABELS, OUTCOMES

BUDGET_GRID: tuple[float, ...] = tuple(round(b, 2) for b in np.arange(0.0, 1.0001, 0.05))
REPORT_BUDGETS: tuple[float, ...] = (0.10, 0.25, 0.50, 1.00)

# --------------------------------------------------------------------------------------
# 1. Experiment readout: did the campaigns work at all?
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ArmEffect:
    outcome: str
    arm: str
    control_mean: float
    treated_mean: float
    effect: Estimate
    relative_lift: float
    p_value: float
    p_value_holm: float = float("nan")

    def as_dict(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome,
            "arm": self.arm,
            "control_mean": self.control_mean,
            "treated_mean": self.treated_mean,
            "effect": self.effect.as_dict(),
            "relative_lift": self.relative_lift,
            "p_value": self.p_value,
            "p_value_holm": self.p_value_holm,
        }


def _welch(treated: FloatArray, control: FloatArray) -> tuple[Estimate, float]:
    diff = float(treated.mean() - control.mean())
    se = float(np.sqrt(treated.var(ddof=1) / len(treated) + control.var(ddof=1) / len(control)))
    p = float(2 * stats.norm.sf(abs(diff) / se)) if se > 0 else 1.0
    return Estimate(diff, diff - 1.959964 * se, diff + 1.959964 * se), p


def experiment_readout(data: CausalData) -> list[ArmEffect]:
    """Difference in means for every outcome × campaign, Holm-corrected across all tests."""
    results: list[ArmEffect] = []
    for outcome in OUTCOMES:
        y = data.y[outcome]
        control = y[data.t == 0]
        for arm in range(1, data.n_arms):
            treated = y[data.t == arm]
            effect, p = _welch(treated, control)
            results.append(
                ArmEffect(
                    outcome=outcome,
                    arm=ARM_KEYS[arm],
                    control_mean=float(control.mean()),
                    treated_mean=float(treated.mean()),
                    effect=effect,
                    relative_lift=effect.value / float(control.mean()),
                    p_value=p,
                )
            )
    # Holm-Bonferroni step-down adjustment
    order = np.argsort([r.p_value for r in results])
    m, running = len(results), 0.0
    adjusted = [0.0] * m
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * results[idx].p_value))
        adjusted[idx] = running
    return [
        ArmEffect(**{**r.__dict__, "p_value_holm": adj})
        for r, adj in zip(results, adjusted, strict=True)
    ]


# --------------------------------------------------------------------------------------
# 2. Heterogeneity scan: for whom did they work? (model-free, straight from the RCT)
# --------------------------------------------------------------------------------------

SCAN_DIMENSIONS: dict[str, str] = {
    "purchase_profile": "Purchase profile",
    "recency_bucket": "Months since last purchase",
    "value_tier": "12-month spend",
    "channel": "Purchase channel",
    "newbie": "New customer",
    "zip_code": "Area type",
}


def heterogeneity_scan(frame: pl.DataFrame, *, outcome: str = "visit") -> list[dict[str, Any]]:
    """Per-segment ATEs with CIs, plus Cochran's Q test that the effect differs by segment."""
    out: list[dict[str, Any]] = []
    for dim, label in SCAN_DIMENSIONS.items():
        rows: list[dict[str, Any]] = []
        q_tests: dict[str, float] = {}
        per_arm: dict[int, list[tuple[float, float]]] = {1: [], 2: []}
        for key in sorted(frame[dim].unique().to_list(), key=str):
            seg = frame.filter(pl.col(dim) == key)
            y, t = seg[outcome].to_numpy().astype(float), seg["treatment"].to_numpy()
            row: dict[str, Any] = {
                "segment": str(key),
                "size": seg.height,
                "baseline": float(y[t == 0].mean()),
            }
            for arm in (1, 2):
                est, _ = _welch(y[t == arm], y[t == 0])
                se = (est.ci_high - est.ci_low) / (2 * 1.959964)
                per_arm[arm].append((est.value, se))
                row[ARM_KEYS[arm]] = est.as_dict()
            rows.append(row)
        for arm, ests in per_arm.items():
            vals = np.array([v for v, _ in ests])
            w = 1.0 / np.array([se for _, se in ests]) ** 2
            pooled = float((w * vals).sum() / w.sum())
            q = float((w * (vals - pooled) ** 2).sum())
            q_tests[ARM_KEYS[arm]] = float(stats.chi2.sf(q, df=len(ests) - 1))
        out.append({"dimension": dim, "label": label, "segments": rows, "q_test_p": q_tests})
    return out


# --------------------------------------------------------------------------------------
# 3. Learner leaderboard: how well does each model rank customers by uplift?
# --------------------------------------------------------------------------------------


def qini_by_arm(data: CausalData, effects: FloatArray, outcome: str = "visit") -> dict[str, float]:
    scores: dict[str, float] = {}
    for arm in range(1, data.n_arms):
        mask = (data.t == 0) | (data.t == arm)
        scores[ARM_KEYS[arm]] = qini_coefficient(
            data.y[outcome][mask], (data.t[mask] == arm).astype(np.int64), effects[mask, arm - 1]
        )
    return scores


def uplift_at_30_by_arm(
    data: CausalData, effects: FloatArray, outcome: str = "visit"
) -> dict[str, float]:
    scores: dict[str, float] = {}
    for arm in range(1, data.n_arms):
        mask = (data.t == 0) | (data.t == arm)
        scores[ARM_KEYS[arm]] = uplift_at_k(
            data.y[outcome][mask],
            (data.t[mask] == arm).astype(np.int64),
            effects[mask, arm - 1],
            k=0.3,
        )
    return scores


# --------------------------------------------------------------------------------------
# 4. Policy evaluation: what happens if we deploy a strategy at a given budget?
# --------------------------------------------------------------------------------------


@dataclass
class PolicyEvaluator:
    """Unbiased DR evaluation of any targeting policy on held-out randomised data.

    ``mu_hat[outcome]`` holds predicted outcomes under every arm, from models that
    never saw the evaluation customers.
    """

    data: CausalData
    mu_hat: dict[str, FloatArray]

    def __post_init__(self) -> None:
        self.propensity = self.data.propensities()
        zeros = np.zeros(len(self.data), dtype=np.int64)
        self._baseline = {o: self._contrib(o, zeros) for o in self.mu_hat}

    def _contrib(self, outcome: str, actions: Any) -> FloatArray:
        return dr_contributions(
            self.data.y[outcome], self.data.t, self.propensity, actions, self.mu_hat[outcome]
        )

    def incremental(self, outcome: str, actions: Any) -> FloatArray:
        """Per-customer DR terms of (policy − e-mail nobody); mean = incremental effect."""
        return self._contrib(outcome, actions) - self._baseline[outcome]

    def curve(self, strategy: Strategy, grid: tuple[float, ...] = BUDGET_GRID) -> dict[str, Any]:
        points: list[dict[str, Any]] = []
        for b in grid:
            actions = budget_actions(strategy, b)
            point: dict[str, Any] = {
                "budget": b,
                "arm_mix": {
                    ARM_KEYS[a]: float((actions == a).mean()) for a in range(self.data.n_arms)
                },
            }
            for outcome in self.mu_hat:
                point[outcome] = normal_ci(self.incremental(outcome, actions)).as_dict()
            points.append(point)
        return {
            "key": strategy.key,
            "label": strategy.label,
            "description": strategy.description,
            "points": points,
        }

    def area_under_curve(self, strategy: Strategy, outcome: str = "visit") -> FloatArray:
        """Per-customer terms averaged over all budgets (the policy's 'AUUC')."""
        return np.mean(
            [self.incremental(outcome, budget_actions(strategy, b)) for b in BUDGET_GRID], axis=0
        )

    def compare(
        self,
        a: Strategy,
        b: Strategy,
        *,
        budget: float | None,
        outcome: str = "visit",
        n_boot: int = 2000,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Paired bootstrap of (a − b); ``budget=None`` compares areas under the curves."""
        if budget is None:
            ta, tb = self.area_under_curve(a, outcome), self.area_under_curve(b, outcome)
        else:
            ta = self.incremental(outcome, budget_actions(a, budget))
            tb = self.incremental(outcome, budget_actions(b, budget))
        diff = bootstrap_ci(ta - tb, n_boot=n_boot, seed=seed)
        base = float(tb.mean())
        return {
            "a": a.key,
            "b": b.key,
            "budget": budget,
            "outcome": outcome,
            "a_value": float(ta.mean()),
            "b_value": base,
            "difference": diff.as_dict(),
            "relative": diff.value / base if base else float("nan"),
            "relative_ci": [diff.ci_low / base, diff.ci_high / base] if base else None,
            "significant": bool(diff.ci_low > 0 or diff.ci_high < 0),
        }


def arm_label(arm: int) -> str:
    return ARM_LABELS[arm]

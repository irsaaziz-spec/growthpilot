"""Honest causal segmentation: an interpretable targeting rulebook ("policy tree").

Individual-level uplift estimates are noisy. Growth teams also need rules they can
read, audit and brief creative teams on. We therefore:

1. **Distil** the champion CATE model into a shallow decision tree, whose leaves
   are customer segments with similar predicted effects.
2. Estimate every segment's effect for every campaign **honestly**, from
   cross-fitted doubly-robust scores (not from the model that drew the borders).
3. Contact segments in descending order of their best uplift until the budget is
   spent, using the individual estimate only to break ties inside a segment.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeRegressor

from growthpilot.causal.learners import OutcomeKind, TLearner
from growthpilot.causal.metrics import Estimate, normal_ci
from growthpilot.causal.policy import Strategy
from growthpilot.data.features import FEATURE_NAMES, FloatArray, IntArray
from growthpilot.data.hillstrom import ARM_KEYS, ARM_LABELS

SEGMENT_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def cross_fitted_dr_scores(
    X: FloatArray,
    t: IntArray,
    y: FloatArray,
    *,
    outcome: OutcomeKind = "binary",
    n_arms: int = 3,
    n_folds: int = 5,
    seed: int = 42,
) -> FloatArray:
    """Doubly-robust score Γ_i(a) for every unit and arm, shape ``(n, n_arms)``.

    ``mean(Γ[:, a] − Γ[:, 0])`` over any group is an unbiased estimate of that group's
    effect of arm ``a``; outcome models are cross-fitted so no unit scores itself.
    """
    n = X.shape[0]
    e = np.bincount(t, minlength=n_arms) / n
    mu = np.zeros((n, n_arms))
    folds = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for fit_idx, pred_idx in folds.split(X, t):
        model = TLearner(outcome=outcome, n_arms=n_arms, seed=seed)
        mu[pred_idx] = model.fit(X[fit_idx], t[fit_idx], y[fit_idx]).predict_outcomes(X[pred_idx])
    return np.column_stack([mu[:, a] + (t == a) * (y - mu[:, a]) / e[a] for a in range(n_arms)])


@dataclass(frozen=True)
class Condition:
    feature: str
    op: str  # "<=" or ">"
    threshold: float


@dataclass
class Segment:
    """One leaf of the policy tree, with honest per-campaign effect estimates."""

    leaf_id: int
    code: str
    conditions: list[Condition]
    size: int
    share: float
    baseline_rate: float
    uplift: dict[str, Estimate]
    best_arm: int
    priority: float = 0.0
    rank: int = 0
    profile: dict[str, Any] = field(default_factory=dict)

    @property
    def rule(self) -> str:
        return describe_conditions(self.conditions)

    @property
    def best_arm_key(self) -> str:
        return ARM_KEYS[self.best_arm]

    def as_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "rank": self.rank,
            "rule": self.rule,
            "conditions": [c.__dict__ for c in self.conditions],
            "size": self.size,
            "share": self.share,
            "baseline_visit_rate": self.baseline_rate,
            "uplift": {k: v.as_dict() for k, v in self.uplift.items()},
            "recommended_arm": self.best_arm_key,
            "recommended_label": ARM_LABELS[self.best_arm],
            "priority": self.priority,
            "profile": self.profile,
        }


class PolicyTree:
    """Shallow distilled tree whose leaves carry honest DR effect estimates."""

    def __init__(self, *, max_depth: int = 3, min_leaf_share: float = 0.03, seed: int = 42):
        self.max_depth = max_depth
        self.min_leaf_share = min_leaf_share
        self.seed = seed

    def fit(
        self,
        X: FloatArray,
        effects: FloatArray,
        dr_scores: FloatArray,
        *,
        baseline: FloatArray,
    ) -> PolicyTree:
        """Fit the tree on ``effects`` (model CATEs, n×K); estimate leaves from ``dr_scores``.

        ``dr_scores`` are cross-fitted Γ (n×(K+1)); ``baseline`` is the outcome under control.
        """
        min_leaf = max(50, int(self.min_leaf_share * X.shape[0]))
        self.tree_ = DecisionTreeRegressor(
            max_depth=self.max_depth, min_samples_leaf=min_leaf, random_state=self.seed
        ).fit(X, effects)
        leaf_of = self.tree_.apply(X)
        paths = self._leaf_paths()
        segments: list[Segment] = []
        for leaf_id in np.unique(leaf_of):
            mask = leaf_of == leaf_id
            gains = {
                ARM_KEYS[a]: normal_ci(dr_scores[mask, a] - dr_scores[mask, 0])
                for a in range(1, dr_scores.shape[1])
            }
            values = [gains[ARM_KEYS[a]].value for a in range(1, dr_scores.shape[1])]
            best = int(np.argmax(values)) + 1
            segments.append(
                Segment(
                    leaf_id=int(leaf_id),
                    code="",
                    conditions=paths[int(leaf_id)],
                    size=int(mask.sum()),
                    share=float(mask.mean()),
                    baseline_rate=float(baseline[mask].mean()),
                    uplift=gains,
                    best_arm=best,
                    priority=float(max(values)),
                    profile=_profile(X[mask]),
                )
            )
        segments.sort(key=lambda s: s.priority, reverse=True)
        for rank, seg in enumerate(segments):
            seg.rank, seg.code = rank + 1, f"Segment {SEGMENT_LETTERS[rank]}"
        self.segments_ = segments
        self._by_leaf = {s.leaf_id: s for s in segments}
        return self

    def segment_of(self, X: FloatArray) -> list[Segment]:
        return [self._by_leaf[int(leaf)] for leaf in self.tree_.apply(X)]

    def strategy(self, X: FloatArray, effects: FloatArray, *, key: str = "segments") -> Strategy:
        segs = self.segment_of(X)
        priority = np.array([s.priority for s in segs])
        # Inside a segment, prefer customers with the larger individual estimate.
        tie_break = effects.max(axis=1)
        span = float(np.ptp(tie_break)) or 1.0
        gaps = np.diff(np.unique(priority))
        min_gap = float(gaps.min()) if gaps.size else 1.0
        priority = priority + 0.49 * min_gap * (tie_break - float(np.min(tie_break))) / span
        return Strategy(
            key=key,
            label="GrowthPilot segments",
            description="Honest causal segments ranked by their best campaign's uplift.",
            priority=priority,
            best_arm=np.array([s.best_arm for s in segs], dtype=np.int64),
        )

    def _leaf_paths(self) -> dict[int, list[Condition]]:
        tree = self.tree_.tree_
        paths: dict[int, list[Condition]] = {}

        def walk(node: int, conds: list[Condition]) -> None:
            left, right = tree.children_left[node], tree.children_right[node]
            if left == right:  # leaf
                paths[node] = conds
                return
            name = FEATURE_NAMES[tree.feature[node]]
            thr = float(tree.threshold[node])
            walk(left, [*conds, Condition(name, "<=", thr)])
            walk(right, [*conds, Condition(name, ">", thr)])

        walk(0, [])
        return paths


def _profile(X: FloatArray) -> dict[str, float]:
    """Descriptive stats of a segment, used to brief the copywriter."""
    col = {name: X[:, i] for i, name in enumerate(FEATURE_NAMES)}
    return {
        "avg_recency_months": round(float(col["recency"].mean()), 1),
        "avg_12m_spend_usd": round(float(col["history"].mean()), 0),
        "share_buys_mens": round(float(col["mens"].mean()), 3),
        "share_buys_womens": round(float(col["womens"].mean()), 3),
        "share_new_customers": round(float(col["newbie"].mean()), 3),
        "share_web_channel": round(float(col["channel_web"].mean()), 3),
        "share_phone_channel": round(float(col["channel_phone"].mean()), 3),
        "share_urban": round(float(col["zip_urban"].mean()), 3),
        "share_rural": round(float(col["zip_rural"].mean()), 3),
    }


_BINARY_PHRASES: dict[str, tuple[str, str]] = {
    # feature: (phrase when 0, phrase when 1)
    "mens": ("no men's purchases", "buys men's"),
    "womens": ("no women's purchases", "buys women's"),
    "newbie": ("existing customer", "new customer"),
    "zip_rural": ("non-rural", "rural"),
    "zip_urban": ("non-urban", "urban"),
    "channel_phone": ("not phone channel", "phone channel"),
    "channel_web": ("not web channel", "web channel"),
}


def describe_conditions(conditions: list[Condition]) -> str:
    """Merge a tree path into a short human-readable rule."""
    if not conditions:
        return "all customers"
    parts: list[str] = []
    numeric: dict[str, list[float | None]] = {}
    for c in conditions:
        if c.feature in _BINARY_PHRASES:
            parts.append(_BINARY_PHRASES[c.feature][0 if c.op == "<=" else 1])
            continue
        lo_hi = numeric.setdefault(c.feature, [None, None])
        if c.op == ">":
            lo_hi[0] = c.threshold if lo_hi[0] is None else max(lo_hi[0], c.threshold)
        else:
            lo_hi[1] = c.threshold if lo_hi[1] is None else min(lo_hi[1], c.threshold)
    if "buys men's" in parts and "buys women's" in parts:
        parts = [p for p in parts if p not in ("buys men's", "buys women's")]
        parts.insert(0, "buys both lines")
    for feat, (lo, hi) in numeric.items():
        if feat == "recency":
            lo_m = None if lo is None else int(np.floor(lo)) + 1
            hi_m = None if hi is None else int(np.floor(hi))
            if lo_m is not None and hi_m is not None:
                parts.append(f"last purchase {lo_m}-{hi_m} months ago")
            elif hi_m is not None:
                parts.append(f"last purchase ≤{hi_m} months ago")
            else:
                parts.append(f"last purchase ≥{lo_m} months ago")
        elif feat == "history":
            if lo is not None and hi is not None:
                parts.append(f"12-month spend ${lo:,.0f}-${hi:,.0f}")
            elif hi is not None:
                parts.append(f"12-month spend ≤${hi:,.0f}")
            else:
                parts.append(f"12-month spend >${lo:,.0f}")
    return ", ".join(parts)

"""Does the result hold up? Re-run the whole protocol on many random splits.

The headline numbers come from one train/test split (seed 42), and a single split can
be lucky. This study repeats every decision-relevant step on fresh random splits:
model selection on a validation split, the honest policy tree, and doubly-robust
evaluation on held-out customers. It then reports the distribution of the gains.

Per-split confidence intervals use the normal approximation on paired per-customer
doubly-robust differences, which is cheaper than the pipeline's bootstrap and nearly
identical at this sample size.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterable
from typing import Any

import numpy as np

from growthpilot.causal.evaluation import PolicyEvaluator, qini_by_arm
from growthpilot.causal.learners import LEARNERS, TLearner, make_learner
from growthpilot.causal.metrics import normal_ci
from growthpilot.causal.policy import (
    Strategy,
    blast_strategy,
    budget_actions,
    random_strategy,
    response_strategy,
    uplift_strategy,
)
from growthpilot.causal.segments import PolicyTree, cross_fitted_dr_scores
from growthpilot.config import Settings
from growthpilot.data.features import FEATURE_NAMES, CausalData, FloatArray, split

logger = logging.getLogger(__name__)

BUDGETS: tuple[float, ...] = (0.10, 0.25, 0.50)
BASELINES: tuple[str, ...] = ("random", "response", "cate")
BASELINE_LABEL = {
    "random": "random targeting",
    "response": "a response model",
    "cate": "per-customer uplift ranking",
    "blast": "the best single campaign to everyone",
}


def _compare(a: FloatArray, b: FloatArray) -> dict[str, Any]:
    """Paired comparison of two strategies' per-customer DR terms (per 1,000 customers)."""
    diff = normal_ci((a - b) * 1000)
    base = float(b.mean() * 1000)
    return {
        "a_per_1000": float(a.mean() * 1000),
        "b_per_1000": base,
        "difference": diff.as_dict(),
        "relative": diff.value / base if base > 0 else float("nan"),
        "significant": bool(diff.ci_low > 0 or diff.ci_high < 0),
    }


def evaluate_split(
    data: CausalData,
    seed: int,
    settings: Settings,
    *,
    learners: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Run selection, segmentation and evaluation on one random split."""
    s, y = settings, settings.primary_outcome
    start = time.perf_counter()
    train, test = split(data, test_size=s.test_size, seed=seed)
    fit, val = split(train, test_size=s.validation_size, seed=seed + 1)

    val_qini: dict[str, float] = {}
    for name in learners or LEARNERS:
        effects = make_learner(name, seed=seed).fit(fit.X, fit.t, fit.y[y]).predict_effects(val.X)
        val_qini[name] = float(np.mean(list(qini_by_arm(val, effects, y).values())))
    champion_name = max(val_qini, key=val_qini.__getitem__)
    champion = make_learner(champion_name, seed=seed).fit(train.X, train.t, train.y[y])
    test_effects = champion.predict_effects(test.X)

    dr = cross_fitted_dr_scores(train.X, train.t, train.y[y], seed=seed)
    tree = PolicyTree(max_depth=3, min_leaf_share=0.03, seed=seed).fit(
        train.X, champion.predict_effects(train.X), dr, baseline=dr[:, 0]
    )
    mu = TLearner(seed=seed).fit(train.X, train.t, train.y[y]).predict_outcomes(test.X)
    evaluator = PolicyEvaluator(test, {y: mu})
    best_arm = int(np.argmax([mu[:, a].mean() for a in range(test.n_arms)]))
    strategies: dict[str, Strategy] = {
        "segments": tree.strategy(test.X, test_effects),
        "cate": uplift_strategy(
            test_effects, key="cate", label="Per-customer uplift", description=""
        ),
        "response": response_strategy(mu),
        "random": random_strategy(len(test), best_arm, seed=seed),
    }

    by_budget: dict[str, Any] = {}
    for b in BUDGETS:
        terms = {k: evaluator.incremental(y, budget_actions(st, b)) for k, st in strategies.items()}
        by_budget[f"{b:.2f}"] = {
            base: _compare(terms["segments"], terms[base]) for base in BASELINES
        }
    auc = {k: evaluator.area_under_curve(st, y) for k, st in strategies.items()}
    everyone = _compare(
        evaluator.incremental(y, budget_actions(strategies["segments"], 1.0)),
        evaluator.incremental(y, budget_actions(blast_strategy(len(test), best_arm), 1.0)),
    )
    importances = tree.tree_.feature_importances_
    return {
        "seed": seed,
        "champion": champion_name,
        "val_qini": val_qini,
        "n_segments": len(tree.segments_),
        "top_driver": FEATURE_NAMES[int(np.argmax(importances))],
        "budgets": by_budget,
        "all_budgets": {base: _compare(auc["segments"], auc[base]) for base in BASELINES},
        "email_everyone": everyone,
        "seconds": round(time.perf_counter() - start, 1),
    }


def _stats(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    return {
        "median": float(np.median(arr)),
        "p10": float(np.percentile(arr, 10)),
        "p90": float(np.percentile(arr, 90)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "share_positive": float((arr > 0).mean()),
    }


def summarise(splits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per comparison: distribution of the gain across splits."""
    rows: list[dict[str, Any]] = []

    def add(key: str, label: str, comps: list[dict[str, Any]]) -> None:
        rows.append(
            {
                "key": key,
                "label": label,
                "difference_per_1000": _stats([c["difference"]["value"] for c in comps]),
                "relative": _stats([c["relative"] for c in comps]),
                "share_significant_positive": float(
                    np.mean([c["significant"] and c["difference"]["value"] > 0 for c in comps])
                ),
                "share_significant_negative": float(
                    np.mean([c["significant"] and c["difference"]["value"] < 0 for c in comps])
                ),
                "values": [c["difference"]["value"] for c in comps],
            }
        )

    for base in BASELINES:
        for b in BUDGETS:
            add(
                f"{b:.2f}_{base}",
                f"{b:.0%} send vs {BASELINE_LABEL[base]}",
                [sp["budgets"][f"{b:.2f}"][base] for sp in splits],
            )
        add(
            f"all_{base}",
            f"All budgets vs {BASELINE_LABEL[base]}",
            [sp["all_budgets"][base] for sp in splits],
        )
    add(
        "everyone_blast",
        f"E-mail everyone vs {BASELINE_LABEL['blast']}",
        [sp["email_everyone"] for sp in splits],
    )
    return rows


def run_robustness(
    data: CausalData,
    settings: Settings,
    *,
    seeds: Iterable[int],
    reference_seed: int | None = None,
    learners: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Evaluate every seed; the reference split (the published one) is reported separately."""
    learner_names = tuple(learners or LEARNERS)
    splits = []
    for i, seed in enumerate(seeds, 1):
        result = evaluate_split(data, seed, settings, learners=learner_names)
        logger.info(
            "split %d (seed %d): champion %s, 10%% send vs random %+.1f per 1,000 (%.0fs)",
            i,
            seed,
            result["champion"],
            result["budgets"]["0.10"]["random"]["difference"]["value"],
            result["seconds"],
        )
        splits.append(result)
    reference = (
        evaluate_split(data, reference_seed, settings, learners=learner_names)
        if reference_seed is not None
        else None
    )
    champions = [sp["champion"] for sp in splits]
    return {
        "n_splits": len(splits),
        "protocol": (
            "For each seed: stratified 70/30 train/test split; champion learner chosen by "
            "validation Qini on a 25% hold-out of train; honest policy tree on train; "
            "doubly-robust evaluation on test; normal 95% CIs on paired differences."
        ),
        "learners": list(learner_names),
        "champion_counts": {name: champions.count(name) for name in sorted(set(champions))},
        "top_driver_counts": {
            d: [sp["top_driver"] for sp in splits].count(d)
            for d in sorted({sp["top_driver"] for sp in splits})
        },
        "summary": summarise(splits),
        "reference": reference,
        "splits": splits,
    }


def published_value(reference: dict[str, Any], key: str) -> float:
    """The published split's gain for a summary row key (e.g. ``0.10_random``)."""
    if key == "everyone_blast":
        return float(reference["email_everyone"]["difference"]["value"])
    scope, base = key.split("_", 1)
    block = reference["all_budgets"] if scope == "all" else reference["budgets"][scope]
    return float(block[base]["difference"]["value"])


def compact(report: dict[str, Any]) -> dict[str, Any]:
    """What a pipeline run carries: per-comparison distributions, no per-split detail."""
    n = report["n_splits"]
    ref = report.get("reference")
    rows = []
    for row in report["summary"]:
        d = row["difference_per_1000"]
        rows.append(
            {
                "key": row["key"],
                "label": row["label"],
                "median": d["median"],
                "p10": d["p10"],
                "p90": d["p90"],
                "median_relative": row["relative"]["median"],
                "splits_better": round(d["share_positive"] * n),
                "splits_significantly_better": round(row["share_significant_positive"] * n),
                "splits_significantly_worse": round(row["share_significant_negative"] * n),
                "published": published_value(ref, row["key"]) if ref else None,
                "values": row["values"],
            }
        )
    return {
        "n_splits": n,
        "protocol": report["protocol"],
        "champion_counts": report["champion_counts"],
        "rows": rows,
    }

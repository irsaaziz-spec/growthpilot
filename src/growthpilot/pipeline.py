"""The autopilot: one reproducible run from raw data to decisions, copy and a brief.

Stages
------
1. Ingest + data contract (checksum, schema, SRM, covariate balance)
2. Experiment readout and model-free heterogeneity scan (the RCT itself)
3. Uplift model selection on a validation split; test-set leaderboard
4. Honest causal segmentation (policy tree) on the champion
5. Policy evaluation on held-out customers (doubly-robust, with CIs)
6. Unit economics: profit-optimal plan
7. Always-on learning: Thompson sampling evaluated by replay
8. Monitoring (PSI drift) + champion/challenger governance
9. Claude: grounded growth brief + segment campaigns (or deterministic offline mode)
10. Export: dashboard JSON, charts, reports, model bundle
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from growthpilot import __version__
from growthpilot.causal.evaluation import (
    REPORT_BUDGETS,
    PolicyEvaluator,
    experiment_readout,
    heterogeneity_scan,
    qini_by_arm,
    uplift_at_30_by_arm,
)
from growthpilot.causal.learners import LEARNERS, OutcomeKind, TLearner, make_learner
from growthpilot.causal.metrics import normal_ci
from growthpilot.causal.policy import (
    Strategy,
    blast_strategy,
    random_strategy,
    response_strategy,
    uplift_strategy,
)
from growthpilot.causal.segments import PolicyTree, cross_fitted_dr_scores
from growthpilot.config import LLMMode, Settings, get_settings
from growthpilot.data.features import FEATURE_NAMES, CausalData, build_causal_data, split
from growthpilot.data.hillstrom import ARM_KEYS, ARM_LABELS, load_hillstrom, run_data_contract
from growthpilot.experiments.bandit import (
    FixedPolicy,
    ThompsonSampler,
    UniformRandom,
    context_ids,
    replay,
)
from growthpilot.monitoring.drift import drift_report
from growthpilot.registry import ModelBundle, promote_if_better

logger = logging.getLogger("growthpilot")

OUTCOME_KINDS: dict[str, OutcomeKind] = {
    "visit": "binary",
    "conversion": "binary",
    "spend": "continuous",
}


@contextmanager
def _step(name: str, timings: dict[str, float]) -> Iterator[None]:
    logger.info("▶ %s", name)
    start = time.perf_counter()
    yield
    timings[name] = round(time.perf_counter() - start, 2)
    logger.info("✔ %s (%.1fs)", name, timings[name])


def run_pipeline(
    settings: Settings | None = None, *, llm_mode: LLMMode | None = None, fast: bool = False
) -> dict[str, Any]:
    """Run the full autopilot and return the results document (also written to disk)."""
    s = settings or get_settings()
    mode = llm_mode or s.llm_mode
    n_boot = 300 if fast else s.bootstrap_samples
    n_replays = 4 if fast else s.bandit_replays
    run_id = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    timings: dict[str, float] = {}
    y_key = s.primary_outcome
    results: dict[str, Any] = {}

    with _step("Ingest + data contract", timings):
        raw = load_hillstrom(s.data_dir)
        contract = run_data_contract(raw)
        data = build_causal_data(raw)
        train, test = split(data, test_size=s.test_size, seed=s.seed)
        fit, val = split(train, test_size=s.validation_size, seed=s.seed + 1)

    with _step("Experiment readout + heterogeneity scan", timings):
        results["readout"] = [r.as_dict() for r in experiment_readout(data)]
        results["heterogeneity"] = heterogeneity_scan(data.frame, outcome="visit")

    with _step("Uplift model selection", timings):
        leaderboard, learners, test_effects = _select_models(s, fit, val, train, test, y_key)
        champion_name = max(leaderboard, key=lambda r: r["val_qini_mean"])["learner"]
        for row in leaderboard:
            row["champion"] = row["learner"] == champion_name
        champion = learners[champion_name]

    with _step("Outcome models for unbiased evaluation", timings):
        mu_test = {
            o: TLearner(outcome=k, seed=s.seed)
            .fit(train.X, train.t, train.y[o])
            .predict_outcomes(test.X)
            for o, k in OUTCOME_KINDS.items()
        }

    with _step("Honest causal segmentation", timings):
        dr_train = cross_fitted_dr_scores(train.X, train.t, train.y[y_key], seed=s.seed)
        tree = PolicyTree(max_depth=3, min_leaf_share=0.03, seed=s.seed).fit(
            train.X, champion.predict_effects(train.X), dr_train, baseline=dr_train[:, 0]
        )
        importances = dict(
            zip(FEATURE_NAMES, tree.tree_.feature_importances_.round(4).tolist(), strict=True)
        )

    with _step("Policy evaluation (doubly robust)", timings):
        evaluator = PolicyEvaluator(test, mu_test)
        best_avg_arm = int(np.argmax([mu_test[y_key][:, a].mean() for a in range(test.n_arms)]))
        strategies = _strategies(test, tree, test_effects[champion_name], mu_test, best_avg_arm, s)
        policy = _evaluate_policies(evaluator, strategies, test, best_avg_arm, n_boot, s.seed)
        policy["champion_learner"] = champion_name

    with _step("Unit economics", timings):
        policy["economics"] = _economics(s, train, test, tree, evaluator, best_avg_arm)

    with _step("Always-on learning (bandit replay)", timings):
        bandit = _bandit(data, s, n_replays)

    with _step("Monitoring + governance", timings):
        drift = drift_report(train.X, test.X, FEATURE_NAMES, threshold=s.drift_psi_threshold)
        champ_row = next(r for r in leaderboard if r["champion"])
        decision = promote_if_better(
            s.artifacts_dir,
            run_id=run_id,
            challenger_metrics={
                "test_qini_mean": champ_row["test_qini_mean"],
                "policy_auc_visits_per_1000": champ_row["policy_auc_visits_per_1000"],
            },
            tolerance=s.promotion_tolerance,
        )

    results.update(
        {
            "meta": {
                "project": "GrowthPilot",
                "version": __version__,
                "run_id": run_id,
                "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "dataset": {
                    "name": "MineThatData E-Mail Analytics Challenge (Hillstrom, 2008)",
                    "customers": len(data),
                    "train": len(train),
                    "test": len(test),
                    "arms": list(ARM_LABELS),
                    "primary_outcome": y_key,
                },
                "fast_mode": fast,
                "bandit_replays": n_replays,
                "bootstrap_samples": n_boot,
            },
            "data_contract": {
                "rows": contract.rows,
                "arm_counts": contract.arm_counts,
                "srm_p_value": contract.srm_p_value,
                "max_abs_smd": contract.max_abs_smd,
                "checks": contract.checks,
            },
            "leaderboard": leaderboard,
            "segments": [seg.as_dict() for seg in tree.segments_],
            "uplift_drivers": importances,
            "policy": policy,
            "bandit": bandit,
            "drift": drift,
            "governance": decision,
            "timings_seconds": timings,
        }
    )

    run_dir = s.artifacts_dir / "runs" / run_id
    with _step("Persist model + scored customers", timings):
        bundle = ModelBundle(
            learner=champion,
            policy_tree=tree,
            feature_names=FEATURE_NAMES,
            metadata={
                "run_id": run_id,
                "learner": champion_name,
                "primary_outcome": y_key,
                "break_even_uplift": policy["economics"]["break_even_uplift"],
                "trained_at": results["meta"]["generated_at"],
                "version": __version__,
            },
        )
        bundle.save(run_dir)
        if decision["promoted"]:
            bundle.save(s.artifacts_dir / "serving")
        _scored_customers(test, tree, test_effects[champion_name]).write_parquet(
            run_dir / "customers.parquet"
        )

    results["robustness"] = _robustness_summary(s)

    from growthpilot.llm.service import generate_ai_outputs  # heavy imports, lazy

    with _step("AI layer: growth brief + campaigns", timings):
        results["ai"] = generate_ai_outputs(results, s, mode)

    with _step("Export dashboard data, charts and reports", timings):
        _export(results, run_dir, s)

    logger.info("Run %s finished in %.1fs", run_id, sum(timings.values()))
    return results


# --------------------------------------------------------------------------------------
# Stage helpers
# --------------------------------------------------------------------------------------


def _select_models(
    s: Settings, fit: CausalData, val: CausalData, train: CausalData, test: CausalData, y: str
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    leaderboard: list[dict[str, Any]] = []
    learners: dict[str, Any] = {}
    effects: dict[str, Any] = {}
    test_mu = TLearner(seed=s.seed).fit(train.X, train.t, train.y[y]).predict_outcomes(test.X)
    evaluator = PolicyEvaluator(test, {y: test_mu})
    for name, cls in LEARNERS.items():
        start = time.perf_counter()
        val_effects = (
            make_learner(name, seed=s.seed).fit(fit.X, fit.t, fit.y[y]).predict_effects(val.X)
        )
        learner = make_learner(name, seed=s.seed).fit(train.X, train.t, train.y[y])
        eff = learner.predict_effects(test.X)
        val_q, test_q = qini_by_arm(val, val_effects, y), qini_by_arm(test, eff, y)
        strategy = uplift_strategy(eff, key=name, label=name, description=cls.description)
        leaderboard.append(
            {
                "learner": name,
                "description": cls.description,
                "val_qini": val_q,
                "val_qini_mean": float(np.mean(list(val_q.values()))),
                "test_qini": test_q,
                "test_qini_mean": float(np.mean(list(test_q.values()))),
                "test_uplift_at_30": uplift_at_30_by_arm(test, eff, y),
                "policy_auc_visits_per_1000": float(
                    evaluator.area_under_curve(strategy, y).mean() * 1000
                ),
                "seconds": round(time.perf_counter() - start, 2),
            }
        )
        learners[name], effects[name] = learner, eff
    return leaderboard, learners, effects


def _strategies(
    test: CausalData,
    tree: PolicyTree,
    effects: Any,
    mu_test: dict[str, Any],
    best_avg_arm: int,
    s: Settings,
) -> dict[str, Strategy]:
    return {
        "segments": tree.strategy(test.X, effects),
        "cate": uplift_strategy(
            effects,
            key="cate",
            label="Per-customer uplift",
            description="Customers ranked one by one by the champion's best predicted uplift.",
        ),
        "response": response_strategy(mu_test["visit"]),
        "random": random_strategy(len(test), best_avg_arm, seed=s.seed),
    }


def _blast(n: int, arm: int) -> Strategy:
    return blast_strategy(n, arm, label=f"Everyone gets the {ARM_LABELS[arm].lower()}")


def _evaluate_policies(
    evaluator: PolicyEvaluator,
    strategies: dict[str, Strategy],
    test: CausalData,
    best_avg_arm: int,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    n = len(test)
    curves = [evaluator.curve(st) for st in strategies.values()]
    blast = {
        ARM_KEYS[a]: {
            o: normal_ci(evaluator.incremental(o, np.full(n, a, dtype=np.int64))).as_dict()
            for o in evaluator.mu_hat
        }
        for a in range(1, test.n_arms)
    }
    seg = strategies["segments"]
    comparisons = [
        evaluator.compare(seg, strategies[other], budget=b, n_boot=n_boot, seed=seed)
        for other in ("random", "response", "cate")
        for b in (*REPORT_BUDGETS[:-1], None)
    ]
    comparisons.append(
        evaluator.compare(seg, _blast(n, best_avg_arm), budget=1.0, n_boot=n_boot, seed=seed)
    )
    for o in ("conversion", "spend"):
        comparisons.append(
            evaluator.compare(
                seg, _blast(n, best_avg_arm), budget=1.0, outcome=o, n_boot=n_boot, seed=seed
            )
        )
    return {
        "budgets": list(REPORT_BUDGETS),
        "best_single_campaign": ARM_KEYS[best_avg_arm],
        "curves": curves,
        "blast": blast,
        "comparisons": comparisons,
    }


def _economics(
    s: Settings,
    train: CausalData,
    test: CausalData,
    tree: PolicyTree,
    evaluator: PolicyEvaluator,
    best_avg_arm: int,
) -> dict[str, Any]:
    revenue_per_visit = float(train.y["spend"].sum() / train.y["visit"].sum())
    value_per_visit = s.gross_margin * revenue_per_visit
    break_even = s.cost_per_email / value_per_visit
    # Decide on training estimates only; evaluate on the held-out test set.
    segs = tree.segment_of(test.X)
    actions = np.array([g.best_arm if g.priority > break_even else 0 for g in segs], dtype=np.int64)
    blast = np.full(len(test), best_avg_arm, dtype=np.int64)

    def profit_terms(acts: Any) -> Any:
        emails = (acts > 0).astype(float)
        return value_per_visit * evaluator.incremental("visit", acts) - s.cost_per_email * emails

    def summary(acts: Any) -> dict[str, Any]:
        visits = evaluator.incremental("visit", acts)
        revenue = evaluator.incremental("spend", acts)
        emails = (acts > 0).astype(float)
        profit = profit_terms(acts)
        return {
            "email_share": float(emails.mean()),
            "incremental_visits_per_1000": normal_ci(visits * 1000).as_dict(),
            "incremental_revenue_per_1000": normal_ci(revenue * 1000).as_dict(),
            "profit_per_1000": normal_ci(profit * 1000).as_dict(),
        }

    return {
        "gross_margin": s.gross_margin,
        "revenue_per_visit": revenue_per_visit,
        "value_per_visit": value_per_visit,
        "cost_per_email": s.cost_per_email,
        "break_even_uplift": break_even,
        "segments_contacted": [g.code for g in tree.segments_ if g.priority > break_even],
        "profit_optimal": summary(actions),
        "blast_best_campaign": summary(blast),
        # Paired on the same held-out customers, so the CI is for the difference itself.
        "profit_gain_vs_blast_per_1000": normal_ci(
            (profit_terms(actions) - profit_terms(blast)) * 1000
        ).as_dict(),
    }


def _bandit(data: CausalData, s: Settings, n_replays: int) -> dict[str, Any]:
    cost = s.cost_per_email / (
        s.gross_margin * float(data.y["spend"].sum() / data.y["visit"].sum())
    )
    profiles = data.frame["purchase_profile"].to_list()
    ctx, names = context_ids(profiles, ["all"] * len(profiles))
    y, t = data.y["visit"], data.t
    # Hindsight references: the best fixed choices *after* seeing all the data.
    best_overall = int(np.argmax([y[t == a].mean() - cost * (a > 0) for a in range(data.n_arms)]))
    best_by_ctx = np.array(
        [
            int(np.argmax([y[(ctx == c) & (t == a)].mean() - cost * (a > 0) for a in range(3)]))
            for c in range(len(names))
        ],
        dtype=np.int64,
    )
    n_ctx = len(names)
    policies: list[tuple[str, Any, Any]] = [
        ("ab_test", lambda: UniformRandom(data.n_arms), ctx),
        (
            "ts_global",
            lambda: ThompsonSampler(1, data.n_arms, cost, name="Thompson sampling"),
            np.zeros_like(ctx),
        ),
        (
            "ts_contextual",
            lambda: ThompsonSampler(n_ctx, data.n_arms, cost, name="Contextual Thompson sampling"),
            ctx,
        ),
        (
            "hindsight_best_campaign",
            lambda: FixedPolicy(
                np.full(n_ctx, best_overall, dtype=np.int64),
                name=f"Hindsight: {ARM_LABELS[best_overall]} to all",
            ),
            ctx,
        ),
        (
            "hindsight_best_by_profile",
            lambda: FixedPolicy(best_by_ctx, name="Hindsight: best campaign per profile"),
            ctx,
        ),
    ]
    out = []
    for key, factory, contexts in policies:
        res = replay(factory, contexts, t, y, contact_cost=cost, n_replays=n_replays, seed=s.seed)
        out.append({"key": key, **res.as_dict()})
    by_key = {p["key"]: p for p in out}
    gap = by_key["hindsight_best_campaign"]["final"] - by_key["ab_test"]["final"]
    recovered = (by_key["ts_global"]["final"] - by_key["ab_test"]["final"]) / gap if gap else 0.0
    return {
        "reward": "visit − contact cost × e-mailed (cost expressed in visits)",
        "contact_cost_in_visits": cost,
        "stream_size": len(data),
        "contexts": names,
        "policies": out,
        "regret_recovered_vs_ab_test": recovered,
    }


def _robustness_summary(s: Settings) -> dict[str, Any] | None:
    """Attach the latest repeated-split study (``growthpilot robustness``), if one exists."""
    from growthpilot.robustness import compact

    path = s.reports_dir / "robustness.json"
    if not path.exists():
        return None
    summary: dict[str, Any] = compact(json.loads(path.read_text()))
    return summary


def _scored_customers(test: CausalData, tree: PolicyTree, effects: Any) -> pl.DataFrame:
    segs = tree.segment_of(test.X)
    return test.frame.select(
        "customer_id",
        "recency",
        "history",
        "mens",
        "womens",
        "newbie",
        "zip_code",
        "channel",
        "purchase_profile",
        "recency_bucket",
        "value_tier",
        pl.col("segment").alias("logged_campaign"),
        "visit",
        "conversion",
        "spend",
    ).with_columns(
        pl.Series("uplift_mens_email", effects[:, 0]),
        pl.Series("uplift_womens_email", effects[:, 1]),
        pl.Series("segment_code", [g.code for g in segs]),
        pl.Series("recommended_campaign", [ARM_KEYS[g.best_arm] for g in segs]),
    )


def _export(results: dict[str, Any], run_dir: Path, s: Settings) -> None:
    from growthpilot.reporting.charts import render_all
    from growthpilot.reporting.markdown import brief_markdown

    payload = json.dumps(results, indent=2, default=_json_default)
    (run_dir / "results.json").write_text(payload)
    latest = s.artifacts_dir / "latest"
    if latest.exists():
        shutil.rmtree(latest)
    shutil.copytree(run_dir, latest)

    s.dashboard_data_dir.mkdir(parents=True, exist_ok=True)
    (s.dashboard_data_dir / "growthpilot.json").write_text(payload)
    s.reports_dir.mkdir(parents=True, exist_ok=True)
    (s.reports_dir / "growth_brief.md").write_text(brief_markdown(results))
    render_all(results, s.docs_images_dir)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Not JSON serialisable: {type(obj)}")

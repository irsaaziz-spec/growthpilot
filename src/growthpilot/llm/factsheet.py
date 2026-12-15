"""Compile the run's results into a compact *fact sheet* in human units.

The fact sheet is the only source of numbers the LLM may use. Ratios and
percentages are pre-computed here (in code) so the model never does arithmetic,
and :mod:`growthpilot.llm.grounding` verifies every number it writes.
"""

from __future__ import annotations

from typing import Any

from growthpilot.data.hillstrom import ARM_KEYS, ARM_LABELS

LABEL = dict(zip(ARM_KEYS, ARM_LABELS, strict=True))


def _r(x: float, nd: int = 1) -> float:
    """Round for display; whole numbers come back as ``int`` so they print without '.0'."""
    return round(float(x)) if nd == 0 else round(float(x), nd)


def _ci(est: dict[str, float], scale: float = 1.0, nd: int = 1) -> list[float]:
    return [_r(est["ci_low"] * scale, nd), _r(est["ci_high"] * scale, nd)]


def _curve_point(results: dict[str, Any], key: str, budget: float) -> dict[str, Any]:
    curve = next(c for c in results["policy"]["curves"] if c["key"] == key)
    return next(p for p in curve["points"] if abs(p["budget"] - budget) < 1e-9)


def build_fact_sheet(results: dict[str, Any]) -> dict[str, Any]:
    meta, policy = results["meta"], results["policy"]
    fs: dict[str, Any] = {
        "dataset": {
            "name": meta["dataset"]["name"],
            "customers": meta["dataset"]["customers"],
            "holdout_customers": meta["dataset"]["test"],
            "design": "randomised: 1/3 men's e-mail, 1/3 women's e-mail, 1/3 no e-mail",
            "window": "two weeks after the send",
        },
        "data_quality": {
            "sample_ratio_mismatch_p": _r(results["data_contract"]["srm_p_value"], 2),
            "max_covariate_imbalance_smd": _r(results["data_contract"]["max_abs_smd"], 3),
            "all_checks_passed": all(results["data_contract"]["checks"].values()),
        },
    }

    # 1) Campaign effects (the experiment readout)
    effects: dict[str, Any] = {}
    for row in results["readout"]:
        arm, outcome = row["arm"], row["outcome"]
        if outcome == "spend":
            entry = {
                "control_usd_per_customer": _r(row["control_mean"], 2),
                "treated_usd_per_customer": _r(row["treated_mean"], 2),
                "lift_usd_per_customer": _r(row["effect"]["value"], 2),
                "lift_ci_usd": _ci(row["effect"], 1, 2),
            }
        else:
            entry = {
                "control_rate_pct": _r(row["control_mean"] * 100, 2),
                "treated_rate_pct": _r(row["treated_mean"] * 100, 2),
                "lift_pp": _r(row["effect"]["value"] * 100, 2),
                "lift_ci_pp": _ci(row["effect"], 100, 2),
            }
        entry["relative_lift_pct"] = _r(row["relative_lift"] * 100, 1)
        entry["significant_after_holm"] = row["p_value_holm"] < 0.05
        effects.setdefault(LABEL[arm], {})[outcome] = entry
    fs["campaign_effects"] = effects

    # 2) Heterogeneity (model-free, per segment)
    findings = []
    for dim in results["heterogeneity"]:
        for arm in ("mens_email", "womens_email"):
            p = dim["q_test_p"][arm]
            if p < 0.01:
                findings.append(
                    {
                        "dimension": dim["label"],
                        "campaign": LABEL[arm],
                        "heterogeneity_p": float(f"{p:.2g}"),
                        "visit_lift_pp_by_segment": {
                            seg["segment"]: _r(seg[arm]["value"] * 100, 2)
                            for seg in dim["segments"]
                        },
                    }
                )
    fs["effect_differs_by_segment"] = findings

    # 3) Models
    champion = next(r for r in results["leaderboard"] if r["champion"])
    fs["models"] = {
        "champion": champion["learner"],
        "selection": "highest validation Qini (test set untouched until final evaluation)",
        "leaderboard": [
            {
                "learner": r["learner"],
                "validation_qini": _r(r["val_qini_mean"], 3),
                "test_qini": _r(r["test_qini_mean"], 3),
            }
            for r in results["leaderboard"]
        ],
        "top_uplift_drivers": [
            k for k, v in sorted(results["uplift_drivers"].items(), key=lambda kv: -kv[1]) if v > 0
        ][:4],
    }

    # 4) Segments (the rulebook)
    fs["segments"] = [
        {
            "code": s["code"],
            "rule": s["rule"],
            "share_of_customers_pct": _r(s["share"] * 100, 1),
            "recommended_campaign": s["recommended_label"],
            "visit_lift_pp": {
                LABEL[arm]: _r(est["value"] * 100, 1) for arm, est in s["uplift"].items()
            },
            "best_lift_ci_pp": _ci(s["uplift"][s["recommended_arm"]], 100, 1),
            "baseline_visit_rate_pct": _r(s["baseline_visit_rate"] * 100, 1),
        }
        for s in results["segments"]
    ]

    # 5) Targeting under a contact budget (held-out, doubly robust)
    targeting = []
    for budget in policy["budgets"][:-1]:
        seg = _curve_point(results, "segments", budget)["visit"]
        rnd = _curve_point(results, "random", budget)["visit"]
        resp = _curve_point(results, "response", budget)["visit"]
        target: dict[str, Any] = {
            "budget_pct_of_customers": round(budget * 100),
            "growthpilot_incremental_visits_per_1000_customers": _r(seg["value"] * 1000),
            "random_targeting": _r(rnd["value"] * 1000),
            "response_model_targeting": _r(resp["value"] * 1000),
            "growthpilot_visits_per_1000_emails": _r(seg["value"] * 1000 / budget, 0),
            "random_visits_per_1000_emails": _r(rnd["value"] * 1000 / budget, 0),
        }
        if rnd["value"] > 0:
            target["efficiency_multiple_vs_random"] = _r(seg["value"] / rnd["value"], 2)
        for comp in policy["comparisons"]:
            if (
                comp["budget"] == budget
                and comp["outcome"] == "visit"
                and comp["b"]
                in (
                    "random",
                    "response",
                )
            ):
                target[f"gain_vs_{comp['b']}_pct"] = _r(comp["relative"] * 100, 1)
                target[f"gain_vs_{comp['b']}_ci_pct"] = [
                    _r(v * 100, 1) for v in comp["relative_ci"]
                ]
                target[f"gain_vs_{comp['b']}_significant"] = comp["significant"]
        targeting.append(target)
    fs["targeting_under_budget"] = targeting

    auc = {
        c["b"]: c for c in policy["comparisons"] if c["budget"] is None and c["outcome"] == "visit"
    }
    fs["targeting_all_budgets"] = {
        "description": "average over contact budgets from 0% to 100%",
        **{
            f"gain_vs_{k}_pct": _r(v["relative"] * 100, 1)
            for k, v in auc.items()
            if v["relative"] == v["relative"]
        },
        **{f"gain_vs_{k}_significant": v["significant"] for k, v in auc.items()},
    }

    personal = [c for c in policy["comparisons"] if c["budget"] == 1.0]
    fs["personalisation_when_emailing_everyone"] = {
        c["outcome"]: {
            "growthpilot_vs_best_single_campaign_per_1000": _r(
                c["difference"]["value"] * 1000, 1 if c["outcome"] != "conversion" else 2
            ),
            "ci_per_1000": _ci(c["difference"], 1000, 1 if c["outcome"] != "conversion" else 2),
            "significant": c["significant"],
        }
        for c in personal
    }

    econ = policy["economics"]
    opt, blast = econ["profit_optimal"], econ["blast_best_campaign"]
    fs["unit_economics"] = {
        "gross_margin_pct": _r(econ["gross_margin"] * 100, 0),
        "revenue_per_visit_usd": _r(econ["revenue_per_visit"], 2),
        "value_per_visit_usd": _r(econ["value_per_visit"], 2),
        "cost_per_email_usd": _r(econ["cost_per_email"], 2),
        "break_even_visit_lift_pp": _r(econ["break_even_uplift"] * 100, 1),
        "segments_worth_emailing": econ["segments_contacted"],
        "profit_optimal_email_share_pct": _r(opt["email_share"] * 100, 1),
        "profit_per_1000_customers_usd": {
            "growthpilot_plan": _r(opt["profit_per_1000"]["value"], 0),
            "growthpilot_plan_ci": _ci(opt["profit_per_1000"], 1, 0),
            "best_single_campaign_to_all": _r(blast["profit_per_1000"]["value"], 0),
            "growthpilot_gain": _r(econ["profit_gain_vs_blast_per_1000"]["value"], 0),
            "growthpilot_gain_ci": _ci(econ["profit_gain_vs_blast_per_1000"], 1, 0),
            "growthpilot_gain_significant": econ["profit_gain_vs_blast_per_1000"]["ci_low"] > 0,
        },
    }

    # 6) Always-on learning
    bandit = results["bandit"]
    fs["always_on_learning"] = {
        "method": "Thompson sampling evaluated by unbiased replay on the real experiment log",
        "net_visits_per_1000_decisions": {
            p["name"]: _r(p["final"] * 1000, 1) for p in bandit["policies"]
        },
        "share_of_ab_test_opportunity_cost_recovered_pct": _r(
            bandit["regret_recovered_vs_ab_test"] * 100, 0
        ),
    }

    rob = results.get("robustness")
    if rob:
        n = rob["n_splits"]
        by_key = {r["key"]: r for r in rob["rows"]}
        keys = ("0.10_random", "0.25_random", "all_random", "0.10_response", "0.50_response")
        rows = [by_key[k] for k in (*keys, "everyone_blast") if k in by_key]
        fs["robustness_across_random_splits"] = {
            "what": (
                f"model selection, segmentation and evaluation re-run on {n} fresh random "
                "train/test splits"
            ),
            "n_splits": n,
            "comparisons": [
                {
                    "comparison": r["label"],
                    "median_gain_visits_per_1000": _r(r["median"], 1),
                    "median_relative_gain_pct": _r(r["median_relative"] * 100, 0),
                    "splits_where_growthpilot_better": r["splits_better"],
                    "splits_significantly_better": r["splits_significantly_better"],
                    "splits_significantly_worse": r["splits_significantly_worse"],
                    "this_run_gain_visits_per_1000": _r(r["published"], 1)
                    if r["published"] is not None
                    else None,
                }
                for r in rows
            ],
        }

    fs["monitoring"] = {
        "max_feature_drift_psi": _r(results["drift"]["max_psi"], 3),
        "drift_status": results["drift"]["status"],
        "model_promoted": results["governance"]["promoted"],
        "governance_note": results["governance"]["reason"],
    }
    return fs

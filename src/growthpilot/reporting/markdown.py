"""Render a run as a Markdown growth brief (written to ``reports/`` on every run)."""

from __future__ import annotations

from typing import Any

from growthpilot.data.hillstrom import ARM_KEYS, ARM_LABELS

LABEL = dict(zip(ARM_KEYS, ARM_LABELS, strict=True))
OUTCOME_NAME = {"visit": "Site visit", "conversion": "Purchase", "spend": "Spend"}


def _cell(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _table(header: list[str], rows: list[list[Any]], align: str | None = None) -> list[str]:
    spec = align or "l" * len(header)
    rule = ["---:" if a == "r" else "---" for a in spec]
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join(rule) + " |"]
    out += ["| " + " | ".join(_cell(c) for c in row) + " |" for row in rows]
    return [*out, ""]


def _pct(x: float, nd: int = 1) -> str:
    return f"{x * 100:.{nd}f}%"


def _pp(est: dict[str, float], nd: int = 1) -> str:
    return (
        f"{est['value'] * 100:+.{nd}f} pp "
        f"[{est['ci_low'] * 100:+.{nd}f}, {est['ci_high'] * 100:+.{nd}f}]"
    )


def _per_1000(est: dict[str, float], nd: int = 1) -> str:
    return f"{est['value'] * 1000:.{nd}f}"


def _curve_value(results: dict[str, Any], key: str, budget: float) -> dict[str, float]:
    curve = next(c for c in results["policy"]["curves"] if c["key"] == key)
    point = next(p for p in curve["points"] if abs(p["budget"] - budget) < 1e-9)
    value: dict[str, float] = point["visit"]
    return value


def _ai_badge(ai: dict[str, Any]) -> str:
    if ai["mode"] == "claude":
        return f"Claude (`{ai['model']}`, effort `{ai['effort']}`)"
    return "deterministic offline writer (no API key configured)"


def _grounding_badge(grounding: dict[str, Any]) -> str:
    if grounding["passed"]:
        repaired = " after one self-correction" if grounding.get("repaired") else ""
        return (
            f"✅ all {grounding['checked_numbers']} numbers trace to the run's fact sheet{repaired}"
        )
    return f"⚠️ unverified numbers: {', '.join(grounding['ungrounded'])}"


def brief_markdown(results: dict[str, Any]) -> str:
    meta, ai = results["meta"], results["ai"]
    brief = ai["brief"]
    out: list[str] = [
        "# GrowthPilot growth brief",
        "",
        f"**Run** `{meta['run_id']}` · **generated** {meta['generated_at']} · "
        f"**written by** {_ai_badge(ai)}",
        f"**Numeric grounding:** {_grounding_badge(ai['grounding'])}",
        "",
        f"> **{brief['headline']}**",
        "",
        brief["summary"],
        "",
        "## Key metrics",
        "",
    ]
    out += _table(
        ["Metric", "Value", "Context"],
        [[m["label"], m["value"], m["context"]] for m in brief["key_metrics"]],
    )

    out += ["## Recommendations", ""]
    for i, rec in enumerate(brief["recommendations"], 1):
        out += [
            f"### {i}. {rec['title']}",
            "",
            f"- **Action:** {rec['action']}",
            f"- **Evidence:** {rec['rationale']}",
            f"- **Expected impact:** {rec['expected_impact']}",
            f"- **Confidence:** {rec['confidence']}",
            "",
        ]

    out += ["## Risks and caveats", "", *[f"- {r}" for r in brief["risks"]], ""]
    out += ["## Next experiments", ""]
    out += _table(
        ["Hypothesis", "Design", "Success metric"],
        [[e["hypothesis"], e["design"], e["success_metric"]] for e in brief["next_experiments"]],
    )

    econ = results["policy"]["economics"]
    out += [
        "## Segment playbook",
        "",
        "Honest segment effects: the policy tree draws the borders on training customers and "
        "each segment's lift is re-estimated from cross-fitted doubly-robust scores. "
        f"Break-even lift: **{econ['break_even_uplift'] * 100:.1f} pp** "
        f"(e-mail cost ${econ['cost_per_email']:.2f} ÷ value of a visit "
        f"${econ['value_per_visit']:.2f}).",
        "",
    ]
    out += _table(
        ["Segment", "Who", "Share", "Send", "Visit lift [95% CI]", "Visits without e-mail"],
        [
            [
                s["code"],
                s["rule"],
                _pct(s["share"]),
                s["recommended_label"],
                _pp(s["uplift"][s["recommended_arm"]]),
                _pct(s["baseline_visit_rate"]),
            ]
            for s in results["segments"]
        ],
        "llrlrr",
    )

    out += ["## Campaign copy", ""]
    for camp in ai["campaigns"]:
        lint = "✅ passed" if not camp["lint_issues"] else "⚠️ " + "; ".join(camp["lint_issues"])
        out += [
            f"### {camp['segment_code']}: {camp['persona']} → {camp['campaign_label']}",
            "",
            f"*{camp['strategy']}* (source: {camp['source']}; brand and compliance lint: {lint})",
            "",
        ]
        out += _table(
            ["Angle", "Subject line", "Preheader"],
            [[v["angle"], v["subject"], v["preheader"]] for v in camp["variants"]],
        )
        out += [f"> {camp['body']}", ">", f"> **[{camp['cta']}]**", ""]

    out += ["## Appendix: the evidence behind this brief", "", "### Experiment readout", ""]
    out += _table(
        ["Outcome", "Campaign", "No e-mail", "E-mailed", "Lift [95% CI]", "Holm p"],
        [
            [
                OUTCOME_NAME[r["outcome"]],
                LABEL[r["arm"]],
                f"${r['control_mean']:.2f}"
                if r["outcome"] == "spend"
                else _pct(r["control_mean"], 2),
                f"${r['treated_mean']:.2f}"
                if r["outcome"] == "spend"
                else _pct(r["treated_mean"], 2),
                (
                    f"{r['effect']['value']:+.3f} [{r['effect']['ci_low']:+.3f}, "
                    f"{r['effect']['ci_high']:+.3f}] USD"
                    if r["outcome"] == "spend"
                    else _pp(r["effect"], 2)
                ),
                f"{r['p_value_holm']:.2g}",
            ]
            for r in results["readout"]
        ],
        "llrrrr",
    )

    budgets = results["policy"]["budgets"]
    rows = []
    for b in budgets:
        comp = next(
            (
                c
                for c in results["policy"]["comparisons"]
                if c["b"] == "random" and c["budget"] == b and c["outcome"] == "visit"
            ),
            None,
        )
        gain = "n/a"
        if comp is not None and comp["relative_ci"] is not None:
            lo, hi = comp["relative_ci"]
            gain = f"{comp['relative'] * 100:+.0f}% [{lo * 100:+.0f}%, {hi * 100:+.0f}%]"
        rows.append(
            [
                f"{b:.0%}",
                _per_1000(_curve_value(results, "segments", b)),
                _per_1000(_curve_value(results, "cate", b)),
                _per_1000(_curve_value(results, "response", b)),
                _per_1000(_curve_value(results, "random", b)),
                gain,
            ]
        )
    out += [
        "### Incremental visits per 1,000 held-out customers, by contact budget",
        "",
    ]
    out += _table(
        [
            "Budget",
            "GrowthPilot segments",
            "Per-customer uplift",
            "Response model",
            "Random",
            "GrowthPilot vs random [95% CI]",
        ],
        rows,
        "lrrrrr",
    )

    bandit = results["bandit"]
    out += ["### Always-on learning (replay on the experiment log)", ""]
    out += _table(
        ["Policy", "Net visits per 1,000 decisions", "5th–95th percentile"],
        [
            [
                p["name"],
                f"{p['final'] * 1000:.1f}",
                f"{p['final_low'] * 1000:.1f} – {p['final_high'] * 1000:.1f}",
            ]
            for p in bandit["policies"]
        ],
        "lrr",
    )

    rob = results.get("robustness")
    if rob:
        n = rob["n_splits"]
        out += [
            f"### Robustness across {n} random splits",
            "",
            "The whole protocol re-run on fresh random train/test splits "
            "([full report](robustness.md)). Gains are extra visits per 1,000 customers.",
            "",
        ]
        out += _table(
            ["Comparison", "Median gain [p10, p90]", "Better in", "Significant in", "This run"],
            [
                [
                    r["label"],
                    f"{r['median']:+.1f} [{r['p10']:+.1f}, {r['p90']:+.1f}]",
                    f"{r['splits_better']}/{n}",
                    f"{r['splits_significantly_better']}/{n}",
                    "" if r["published"] is None else f"{r['published']:+.1f}",
                ]
                for r in rob["rows"]
            ],
            "lrrrr",
        )

    out += ["### Uplift model leaderboard", ""]
    out += _table(
        ["Learner", "Validation Qini", "Test Qini", "Policy AUC (visits / 1,000)", "Champion"],
        [
            [
                r["learner"],
                f"{r['val_qini_mean']:.4f}",
                f"{r['test_qini_mean']:.4f}",
                f"{r['policy_auc_visits_per_1000']:.1f}",
                "✓" if r["champion"] else "",
            ]
            for r in results["leaderboard"]
        ],
        "lrrrl",
    )
    out += [
        "---",
        "",
        f"*Generated by GrowthPilot {meta['version']} from "
        f"`artifacts/runs/{meta['run_id']}/results.json`. Data: {meta['dataset']['name']}.*",
        "",
    ]
    return "\n".join(out)


def robustness_markdown(report: dict[str, Any]) -> str:
    """The repeated-split study as a Markdown report."""
    n = report["n_splits"]
    ref = report.get("reference")
    rows = []
    for r in report["summary"]:
        d, rel = r["difference_per_1000"], r["relative"]
        published = ""
        if ref is not None:
            key = r["key"]
            if key == "everyone_blast":
                published = f"{ref['email_everyone']['difference']['value']:+.1f}"
            else:
                scope, base = key.split("_", 1)
                block = ref["all_budgets"] if scope == "all" else ref["budgets"][scope]
                published = f"{block[base]['difference']['value']:+.1f}"
        rows.append(
            [
                r["label"],
                f"{d['median']:+.1f} [{d['p10']:+.1f}, {d['p90']:+.1f}]",
                f"{rel['median'] * 100:+.0f}%",
                f"{round(d['share_positive'] * n)}/{n}",
                f"{round(r['share_significant_positive'] * n)}/{n}",
                f"{round(r['share_significant_negative'] * n)}/{n}",
                published,
            ]
        )
    champions = ", ".join(f"{k} {v}×" for k, v in report["champion_counts"].items())
    drivers = ", ".join(f"{k} {v}×" for k, v in report["top_driver_counts"].items())
    out = [
        "# Robustness: GrowthPilot across random splits",
        "",
        f"The published results come from one train/test split (seed 42). This study repeats "
        f"the whole protocol on **{n} fresh random splits**. {report['protocol']}",
        "",
        "Gains are extra visits per 1,000 held-out customers (GrowthPilot segments minus the "
        "baseline). The range is the 10th to 90th percentile across splits.",
        "",
    ]
    out += _table(
        [
            "Comparison",
            "Median gain [p10, p90]",
            "Median relative",
            "Above 0",
            "Significantly better",
            "Significantly worse",
            "Published split",
        ],
        rows,
        "lrrrrrr",
    )
    out += [
        f"Champion learner chosen on validation data: {champions}. Top segment driver: {drivers}.",
        "",
        "![Robustness across splits](../docs/images/robustness.png)",
        "",
    ]
    return "\n".join(out)

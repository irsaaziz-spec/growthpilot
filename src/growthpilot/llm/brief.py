"""The weekly growth brief: Claude (grounded) or deterministic offline narrative."""

from __future__ import annotations

import json
from typing import Any

from growthpilot.llm.client import ClaudeClient
from growthpilot.llm.grounding import GroundingReport, check_grounding, text_of
from growthpilot.llm.prompts import ANALYST_BRIEF_SYSTEM
from growthpilot.llm.schemas import ExperimentIdea, GrowthBrief, KeyMetric, Recommendation

MENS, WOMENS = "Men's e-mail", "Women's e-mail"


def _facts_message(facts: dict[str, Any]) -> str:
    return (
        "FACT SHEET (JSON):\n```json\n"
        + json.dumps(facts, indent=1, ensure_ascii=False)
        + "\n```\n\nWrite this week's growth brief."
    )


def brief_with_claude(
    client: ClaudeClient, facts: dict[str, Any]
) -> tuple[GrowthBrief, GroundingReport]:
    """Draft → numeric grounding check → at most one self-correction round."""
    messages = [{"role": "user", "content": _facts_message(facts)}]
    brief = client.parse(system=ANALYST_BRIEF_SYSTEM, messages=messages, output_format=GrowthBrief)
    report = check_grounding(text_of(brief.model_dump()), facts)
    if report.passed:
        return brief, report

    repair = (
        _facts_message(facts)
        + "\n\nA previous draft used numbers that are NOT in the fact sheet: "
        + ", ".join(report.ungrounded)
        + ".\nRewrite the brief so that every number comes from the fact sheet. "
        "Here is the draft to fix:\n```json\n" + brief.model_dump_json(indent=1) + "\n```"
    )
    brief = client.parse(
        system=ANALYST_BRIEF_SYSTEM,
        messages=[{"role": "user", "content": repair}],
        output_format=GrowthBrief,
    )
    report = check_grounding(text_of(brief.model_dump()), facts)
    report.repaired = True
    return brief, report


# --------------------------------------------------------------------------------------
# Offline: a deterministic, fact-driven narrative (same schema, same guardrail)
# --------------------------------------------------------------------------------------


def _fmt_ci(ci: list[float], unit: str = "") -> str:
    return f"95% CI {ci[0]}{unit} to {ci[1]}{unit}"


def brief_offline(facts: dict[str, Any]) -> tuple[GrowthBrief, GroundingReport]:
    eff = facts["campaign_effects"]
    mv, wv = eff[MENS]["visit"], eff[WOMENS]["visit"]
    mc, ms = eff[MENS]["conversion"], eff[MENS]["spend"]
    targeting = facts["targeting_under_budget"]
    first = targeting[0]
    econ = facts["unit_economics"]
    learning = facts["always_on_learning"]
    segments = facts["segments"]
    womens_segments = [s["code"] for s in segments if s["recommended_campaign"] == WOMENS]
    hetero = next(
        (
            f
            for f in facts["effect_differs_by_segment"]
            if f["campaign"] == WOMENS and f["dimension"] == "Purchase profile"
        ),
        None,
    )
    personal = facts["personalisation_when_emailing_everyone"]["visit"]
    profit = econ["profit_per_1000_customers_usd"]

    headline = (
        f"{MENS} lifts site visits by {mv['lift_pp']}pp (+{mv['relative_lift_pct']}%); "
        f"GrowthPilot's top-{first['budget_pct_of_customers']}% targeting earns "
        f"{first['growthpilot_visits_per_1000_emails']} visits per 1,000 e-mails vs "
        f"{first['random_visits_per_1000_emails']} for random sends."
    )
    summary_parts = [
        f"The randomised test on {facts['dataset']['customers']:,} customers is clean "
        f"(SRM p = {facts['data_quality']['sample_ratio_mismatch_p']}) and both campaigns "
        f"work: the {MENS.lower()} adds {mv['lift_pp']}pp visits and "
        f"{mc['lift_pp']}pp conversions, the {WOMENS.lower()} adds {wv['lift_pp']}pp visits.",
    ]
    if hetero:
        by = hetero["visit_lift_pp_by_segment"]
        summary_parts.append(
            f"The {WOMENS.lower()} only works for some customers: "
            f"{by.get('womens_only')}pp visit lift for women's-line buyers but "
            f"{by.get('mens_only')}pp for men's-only buyers."
        )
    summary_parts.append(
        f"Under current unit economics (break-even lift {econ['break_even_visit_lift_pp']}pp), "
        f"the profit-optimal plan e-mails {econ['profit_optimal_email_share_pct']}% of "
        f"customers with the campaign each segment responds to best."
    )
    summary_parts.append(
        "Always-on Thompson sampling recovered "
        f"{learning['share_of_ab_test_opportunity_cost_recovered_pct']}% of the opportunity "
        "cost of a classic A/B/n test on the same log."
    )

    key_metrics = [
        KeyMetric(
            label=f"{MENS}: visit lift",
            value=f"+{mv['lift_pp']}pp (+{mv['relative_lift_pct']}%)",
            context=_fmt_ci(mv["lift_ci_pp"], "pp") + "; significant after Holm correction.",
        ),
        KeyMetric(
            label=f"{MENS}: revenue per customer",
            value=f"+${ms['lift_usd_per_customer']} (+{ms['relative_lift_pct']}%)",
            context=_fmt_ci(ms["lift_ci_usd"]) + " USD over the two-week window.",
        ),
        KeyMetric(
            label=f"{WOMENS}: visit lift",
            value=f"+{wv['lift_pp']}pp (+{wv['relative_lift_pct']}%)",
            context=_fmt_ci(wv["lift_ci_pp"], "pp") + "; effect concentrated in women's buyers.",
        ),
        KeyMetric(
            label=f"Targeting efficiency at a {first['budget_pct_of_customers']}% budget",
            value=f"{first['growthpilot_visits_per_1000_emails']} visits per 1,000 e-mails",
            context=(
                f"vs {first['random_visits_per_1000_emails']} for random targeting "
                f"(gain {first.get('gain_vs_random_pct')}%, "
                + (
                    "significant)."
                    if first.get("gain_vs_random_significant")
                    else "not yet significant)."
                )
            ),
        ),
        KeyMetric(
            label="Profit per 1,000 customers",
            value=f"${profit['growthpilot_plan']} vs ${profit['best_single_campaign_to_all']}",
            context=(
                f"GrowthPilot plan vs the best single campaign to everyone: "
                f"+${profit['growthpilot_gain']} (95% CI ${profit['growthpilot_gain_ci'][0]} to "
                f"${profit['growthpilot_gain_ci'][1]})"
                + ("." if profit["growthpilot_gain_significant"] else "; not significant.")
            ),
        ),
        KeyMetric(
            label="Experimentation cost recovered by the bandit",
            value=f"{learning['share_of_ab_test_opportunity_cost_recovered_pct']}%",
            context="Replay on the real experiment log, versus a uniform A/B/n split.",
        ),
    ]

    recs = [
        Recommendation(
            title="Route each segment to the campaign that moves it",
            action=(
                f"Send the {WOMENS.lower()} to {', '.join(womens_segments) or 'no segment'} "
                f"and the {MENS.lower()} to every other segment worth e-mailing."
            ),
            rationale=(
                "Segment-level uplift estimates are cross-fitted and honest; the "
                f"{WOMENS.lower()} barely moves men's-only buyers."
            ),
            expected_impact=(
                f"{personal['growthpilot_vs_best_single_campaign_per_1000']} extra visits per "
                f"1,000 customers vs the best single campaign "
                f"({_fmt_ci(personal['ci_per_1000'])}"
                + (")." if personal["significant"] else "; not yet significant).")
            ),
            confidence="high" if personal["significant"] else "medium",
        ),
        Recommendation(
            title="If capacity is capped, spend it on the top segments first",
            action=(
                f"For a {first['budget_pct_of_customers']}% send, contact segments in rank "
                f"order starting with {segments[0]['code']} ({segments[0]['rule']})."
            ),
            rationale=(
                f"{segments[0]['code']} shows the largest honest lift "
                f"({segments[0]['visit_lift_pp'][segments[0]['recommended_campaign']]}pp)."
            ),
            expected_impact=(
                f"{first['growthpilot_incremental_visits_per_1000_customers']} incremental "
                f"visits per 1,000 customers vs {first['random_targeting']} random and "
                f"{first['response_model_targeting']} with a response model."
            ),
            confidence="high" if first.get("gain_vs_random_significant") else "medium",
        ),
        Recommendation(
            title="Make testing always-on",
            action=(
                "Ship every campaign with three subject-line variants and let Thompson "
                "sampling allocate traffic instead of a fixed A/B split."
            ),
            rationale=(
                f"On the replayed log it recovered "
                f"{learning['share_of_ab_test_opportunity_cost_recovered_pct']}% of the "
                "visits a uniform test leaves on the table."
            ),
            expected_impact="Fewer wasted sends while tests run; winners found automatically.",
            confidence="medium",
        ),
    ]
    risks = [
        "Revenue and conversion gains from personalisation are smaller and noisier than "
        "visit gains; treat them as directional until a dedicated holdout confirms them.",
        "The experiment is a single two-week send; effects can decay with novelty and "
        "seasonality, so re-validate before scaling.",
        f"Feature drift is {facts['monitoring']['drift_status']} "
        f"(max PSI {facts['monitoring']['max_feature_drift_psi']}); retrain if new "
        "customers look different.",
    ]
    experiments = [
        ExperimentIdea(
            hypothesis=(
                "Segment routing beats the best single campaign on revenue, not just visits."
            ),
            design=(
                "Randomise customers 50/50 between GrowthPilot routing and the best single "
                "campaign; run two sends; analyse with CUPED on 12-month spend."
            ),
            success_metric="Incremental revenue per 1,000 customers (primary), visits (secondary).",
        ),
        ExperimentIdea(
            hypothesis="Low-lift segments can be e-mailed less often without losing visits.",
            design=(
                f"In segments near the {econ['break_even_visit_lift_pp']}pp break-even, "
                "randomise weekly vs fortnightly sends for four weeks."
            ),
            success_metric="Net visits per 1,000 e-mails, unsubscribe rate as guardrail.",
        ),
    ]
    brief = GrowthBrief(
        headline=headline,
        summary=" ".join(summary_parts),
        key_metrics=key_metrics,
        recommendations=recs,
        risks=risks,
        next_experiments=experiments,
    )
    report = check_grounding(text_of(brief.model_dump()), facts)
    return brief, report

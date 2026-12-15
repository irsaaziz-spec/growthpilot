"""Segment-level campaign copy with brand/compliance guardrails.

Claude writes one e-mail per causal segment (structured output: persona, strategy,
three subject-line variants for the bandit, body, CTA). A rule-based linter then
enforces hard constraints; violations trigger one repair round. Offline mode uses
a deterministic template bank driven by the same segment facts.
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from growthpilot.llm.client import ClaudeClient
from growthpilot.llm.prompts import COPYWRITER_SYSTEM
from growthpilot.llm.schemas import CampaignCopy, SubjectVariant

BANNED = re.compile(
    r"\b(discount|sale|% off|free shipping|coupon|promo|deal|last chance|act now|hurry|"
    r"ends tonight|limited time|guarantee[d]?|urgent|only today)\b",
    re.IGNORECASE,
)
SHOUTING = re.compile(r"\b[A-Z]{4,}\b")
MONEY_OR_STATS = re.compile(r"[$€£]\s?\d|\d+\s?%")
FOOTER = (
    "You're receiving this because you shopped with us in the last 12 months. "
    "{{unsubscribe_link}} · {{preferences_link}} · {{postal_address}}"
)


def lint_campaign(copy: CampaignCopy) -> list[str]:
    """Hard brand/compliance rules. Returns human-readable violations."""
    issues: list[str] = []
    if len(copy.variants) != 3:
        issues.append(f"need exactly 3 subject variants, got {len(copy.variants)}")
    if len({v.angle for v in copy.variants}) != len(copy.variants):
        issues.append("subject variants must use distinct angles")
    for v in copy.variants:
        if len(v.subject) > 60:
            issues.append(f"subject too long ({len(v.subject)} chars): {v.subject!r}")
        if len(v.preheader) > 90:
            issues.append(f"preheader too long ({len(v.preheader)} chars)")
    words = len(copy.body.split())
    if not 40 <= words <= 140:
        issues.append(f"body has {words} words (target 60-120)")
    if len(copy.cta.split()) > 4:
        issues.append(f"CTA longer than 4 words: {copy.cta!r}")
    text = " ".join([copy.body, copy.cta, *[v.subject + " " + v.preheader for v in copy.variants]])
    for pattern, label in (
        (BANNED, "banned offer/urgency language"),
        (SHOUTING, "ALL-CAPS word"),
        (MONEY_OR_STATS, "price or statistic"),
    ):
        hits = sorted({m.group(0) for m in pattern.finditer(text)})
        if hits:
            issues.append(f"{label}: {', '.join(hits)}")
    return issues


def _segment_brief(segment: dict[str, Any]) -> str:
    return json.dumps(
        {
            "segment": segment["code"],
            "rule": segment["rule"],
            "share_of_customers": round(segment["share"], 3),
            "campaign_to_send": segment["recommended_label"],
            "visit_uplift_of_this_campaign_pp": round(
                segment["uplift"][segment["recommended_arm"]]["value"] * 100, 1
            ),
            "baseline_visit_rate_pct": round(segment["baseline_visit_rate"] * 100, 1),
            "profile": segment["profile"],
        },
        indent=1,
    )


def _campaign_record(segment: dict[str, Any], copy: CampaignCopy, source: str) -> dict[str, Any]:
    return {
        "segment_code": segment["code"],
        "rule": segment["rule"],
        "campaign": segment["recommended_arm"],
        "campaign_label": segment["recommended_label"],
        "source": source,
        **copy.model_dump(),
        "footer": FOOTER,
        "lint_issues": lint_campaign(copy),
    }


def campaign_with_claude(client: ClaudeClient, segment: dict[str, Any]) -> dict[str, Any]:
    prompt = "Write the e-mail for this segment.\n```json\n" + _segment_brief(segment) + "\n```"
    copy = client.parse(
        system=COPYWRITER_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
        output_format=CampaignCopy,
        cache=True,
    )
    issues = lint_campaign(copy)
    if issues:
        repair = (
            prompt
            + "\n\nYour previous draft broke these rules: "
            + "; ".join(issues)
            + "\nRewrite it to comply. Previous draft:\n```json\n"
            + copy.model_dump_json(indent=1)
            + "\n```"
        )
        copy = client.parse(
            system=COPYWRITER_SYSTEM,
            messages=[{"role": "user", "content": repair}],
            output_format=CampaignCopy,
            cache=True,
        )
    return _campaign_record(segment, copy, "claude")


def campaigns_with_claude(
    client: ClaudeClient, segments: list[dict[str, Any]], *, workers: int = 4
) -> list[dict[str, Any]]:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda seg: campaign_with_claude(client, seg), segments))


# --------------------------------------------------------------------------------------
# Offline template bank
# --------------------------------------------------------------------------------------


def _persona(profile: dict[str, float]) -> tuple[str, str, str]:
    mens, womens = profile["share_buys_mens"], profile["share_buys_womens"]
    line = (
        "cross-category"
        if mens > 0.5 and womens > 0.5
        else ("women's-line" if womens > 0.5 else "men's-line")
    )
    recency = profile["avg_recency_months"]
    stage = "recent" if recency <= 4 else ("lapsing" if recency >= 7 else "steady")
    value = "high-value" if profile["avg_12m_spend_usd"] >= 350 else "core"
    return line, stage, value


def campaign_offline(segment: dict[str, Any]) -> dict[str, Any]:
    line, stage, value = _persona(segment["profile"])
    mens = segment["recommended_arm"] == "mens_email"
    dept = "men's" if mens else "women's"
    persona = f"{value.capitalize()} {stage} {line} shoppers".replace("Core ", "")
    persona = persona[0].upper() + persona[1:]

    other_line = (line == "women's-line" and mens) or (line == "men's-line" and not mens)
    if other_line:
        # They respond to the other department's e-mail: lead with a gifting angle.
        angle = f"Gifting: they shop the other line, so lead with {dept} pieces to give."
        benefit = SubjectVariant(
            subject=f"Gift ideas from the new {dept} edit",
            preheader="Thoughtful picks for someone on your list.",
            angle="benefit",
        )
    elif line == "cross-category":
        angle = "Outfit pairing across both lines, led by the " + dept + " edit."
        benefit = SubjectVariant(
            subject=f"New {dept} pieces that pair with what you own",
            preheader="Easy combinations from this season's arrivals.",
            angle="benefit",
        )
    elif stage == "lapsing":
        angle = f"What's new in {dept} since their last visit."
        benefit = SubjectVariant(
            subject=f"A lot has changed in {dept} since you last looked",
            preheader="Fresh fits and fabrics, picked for the season.",
            angle="benefit",
        )
    else:
        angle = f"Curated {dept} arrivals for an engaged customer."
        benefit = SubjectVariant(
            subject=f"The new {dept} edit is here",
            preheader="Considered pieces in the fits you come back for.",
            angle="benefit",
        )
    variants = [
        benefit,
        SubjectVariant(
            subject=f"Something new just landed in {dept}",
            preheader="Take a first look before everyone else does.",
            angle="curiosity",
        ),
        SubjectVariant(
            subject=f"Picked for you: this season in {dept}",
            preheader="A short edit based on the styles you shop most.",
            angle="relevance",
        ),
    ]
    opener = {
        "recent": "Thanks for shopping with us recently.",
        "lapsing": "It's been a little while, so we wanted to show you what's new.",
        "steady": "Your favourite styles have some new company.",
    }[stage]
    pairing = (
        " Many of the new pieces are designed to work across both lines, so building a "
        "complete look is simple."
        if line == "cross-category"
        else ""
    )
    if other_line:
        variants[1:] = [
            SubjectVariant(
                subject="Shopping for someone else? Start here",
                preheader=f"A short {dept} edit that makes choosing easy.",
                angle="curiosity",
            ),
            SubjectVariant(
                subject=f"New in {dept}, picked to give",
                preheader="Easy-to-love pieces for the people you shop for.",
                angle="relevance",
            ),
        ]
        body = (
            f"{opener} This time we put together something a little different: a short "
            f"edit of new {dept} arrivals that make easy, thoughtful gifts. Every piece was "
            "chosen to be simple to choose and easy to love, from soft knits to everyday "
            "layers that work with almost any wardrobe. Browse the edit, save a few "
            "favourites, and find something for the people on your list. We think it will "
            "make choosing the right piece feel easy."
        )
        cta = f"Shop {dept} gifts"
    else:
        body = (
            f"{opener} Our {dept} collection has just been refreshed with new fits, fabrics "
            f"and colours for the season ahead.{pairing} Everything in this edit was chosen "
            "to be easy to wear and easy to style, from weekday staples to weekend layers. "
            "Take a few minutes to browse the arrivals and save the pieces you love. We "
            "think you will find something that feels made for you."
        )
        cta = f"Shop new {dept}"
    copy = CampaignCopy(persona=persona, strategy=angle, variants=variants, body=body, cta=cta)
    return _campaign_record(segment, copy, "offline-template")

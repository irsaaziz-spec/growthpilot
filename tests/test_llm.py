"""The Claude layer: guardrails, structured outputs, repair rounds and the agent loop."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from growthpilot.config import Settings
from growthpilot.llm.analyst import TOOLS, AnalystAgent, analyst_tables
from growthpilot.llm.brief import brief_offline, brief_with_claude
from growthpilot.llm.client import (
    FALLBACK_BETA,
    ClaudeClient,
    LLMError,
    LLMRefusalError,
    LLMUnavailableError,
    resolve_mode,
)
from growthpilot.llm.copywriter import campaign_offline, campaign_with_claude, lint_campaign
from growthpilot.llm.factsheet import build_fact_sheet
from growthpilot.llm.grounding import check_grounding, text_of
from growthpilot.llm.schemas import CampaignCopy, GrowthBrief, SubjectVariant
from growthpilot.llm.service import generate_ai_outputs
from growthpilot.llm.sql import SafeSQL, UnsafeQueryError
from tests.fakes import FakeAnthropic, message, parsed, text_block, thinking_block, tool_use

RESULTS = Path(__file__).parent / "fixtures" / "results_no_ai.json"


@pytest.fixture(scope="module")
def results() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(RESULTS.read_text())
    return data


@pytest.fixture(scope="module")
def facts(results: dict[str, Any]) -> dict[str, Any]:
    return build_fact_sheet(results)


@pytest.fixture
def settings() -> Settings:
    return Settings(claude_effort="high")


@pytest.fixture(autouse=True)
def _no_real_credentials(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))


# ---------------------------------------------------------------- grounding guardrail


def test_grounding_accepts_fact_numbers_with_display_rounding(facts: dict[str, Any]) -> None:
    lift = facts["campaign_effects"]["Men's e-mail"]["visit"]["lift_pp"]
    text = f"The men's e-mail lifts visits by {lift}pp ({round(lift, 1)}pp rounded) in 2 weeks."
    report = check_grounding(text, facts)
    assert report.passed, report.ungrounded


def test_grounding_flags_invented_numbers(facts: dict[str, Any]) -> None:
    report = check_grounding("Revenue rose 37.3% and churn fell to 4.27%.", facts)
    assert not report.passed
    assert {"37.3", "4.27"} <= set(report.ungrounded)


def test_offline_brief_is_fully_grounded(facts: dict[str, Any]) -> None:
    brief, report = brief_offline(facts)
    assert report.passed, report.ungrounded
    assert report.checked > 20
    assert 4 <= len(brief.key_metrics) <= 6
    assert brief.recommendations
    assert brief.risks
    assert brief.next_experiments


def test_offline_brief_reports_what_did_not_replicate(facts: dict[str, Any]) -> None:
    assert "robustness_across_random_splits" in facts
    brief, report = brief_offline(facts)
    assert report.passed, report.ungrounded
    assert "random splits" in brief.headline
    routing = next(r for r in brief.recommendations if r.title.startswith("Route each segment"))
    assert routing.confidence == "low"
    assert "unproven" in routing.expected_impact
    assert any("did not replicate" in risk for risk in brief.risks)


def test_offline_brief_without_a_robustness_study(results: dict[str, Any]) -> None:
    plain = build_fact_sheet({**results, "robustness": None})
    assert "robustness_across_random_splits" not in plain
    brief, report = brief_offline(plain)
    assert report.passed, report.ungrounded
    assert "random splits" not in brief.headline


# ---------------------------------------------------------------- client safeguards


def test_client_sends_effort_fallbacks_and_checks_refusals(settings: Settings) -> None:
    fake = FakeAnthropic([parsed(None, stop_reason="refusal")])
    client = ClaudeClient(settings, client=fake)
    with pytest.raises(LLMRefusalError, match="cyber"):
        client.parse(
            system="s", messages=[{"role": "user", "content": "x"}], output_format=GrowthBrief
        )
    call = fake.calls[0]
    assert call["model"] == "claude-opus-5-5"
    assert call["output_config"] == {"effort": "high"}
    assert call["fallbacks"] == "default"
    assert call["betas"] == [FALLBACK_BETA]
    assert "thinking" not in call
    assert "temperature" not in call


def test_client_omits_fallbacks_for_models_without_them() -> None:
    fake = FakeAnthropic([parsed(None, stop_reason="refusal")])
    client = ClaudeClient(Settings(claude_model="claude-haiku-5-5"), client=fake)
    with pytest.raises(LLMRefusalError):
        client.parse(
            system="s", messages=[{"role": "user", "content": "x"}], output_format=GrowthBrief
        )
    assert "fallbacks" not in fake.calls[0]
    assert "betas" not in fake.calls[0]


def test_client_rejects_truncated_output(settings: Settings) -> None:
    fake = FakeAnthropic([parsed(None, stop_reason="max_tokens")])
    with pytest.raises(LLMError, match="max_tokens"):
        ClaudeClient(settings, client=fake).parse(
            system="s", messages=[{"role": "user", "content": "x"}], output_format=GrowthBrief
        )


def test_mode_resolution_without_credentials() -> None:
    assert resolve_mode("auto") == "offline"
    assert resolve_mode("offline") == "offline"
    with pytest.raises(LLMUnavailableError, match="ant auth login"):
        resolve_mode("claude")


# ---------------------------------------------------------------- growth brief


def test_brief_repairs_ungrounded_numbers(settings: Settings, facts: dict[str, Any]) -> None:
    good, _ = brief_offline(facts)
    bad = good.model_copy(update={"headline": "Visits jumped 99.7% thanks to AI."})
    fake = FakeAnthropic([parsed(bad), parsed(good)])
    brief, report = brief_with_claude(ClaudeClient(settings, client=fake), facts)
    assert brief.headline == good.headline
    assert report.passed
    assert report.repaired
    repair_prompt = fake.calls[1]["messages"][0]["content"]
    assert "99.7" in repair_prompt  # the model is told exactly which numbers were invented


def test_brief_keeps_first_draft_when_grounded(settings: Settings, facts: dict[str, Any]) -> None:
    good, _ = brief_offline(facts)
    fake = FakeAnthropic([parsed(good)])
    _, report = brief_with_claude(ClaudeClient(settings, client=fake), facts)
    assert report.passed
    assert not report.repaired
    assert len(fake.calls) == 1


def test_service_falls_back_to_offline_when_claude_fails(
    settings: Settings, results: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")
    fake = FakeAnthropic([RuntimeError("network down")])
    out = generate_ai_outputs(results, settings, "auto", client=fake)
    assert out["mode"] == "offline"
    assert any("RuntimeError" in note for note in out["notes"])
    assert out["grounding"]["passed"]
    assert len(out["campaigns"]) == len(results["segments"])


def test_service_uses_claude_when_available(
    settings: Settings,
    results: dict[str, Any],
    facts: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")
    good, _ = brief_offline(facts)
    copies = [
        parsed(
            CampaignCopy(
                **{k: v for k, v in campaign_offline(seg).items() if k in CampaignCopy.model_fields}
            )
        )
        for seg in results["segments"]
    ]
    fake = FakeAnthropic([parsed(good), *copies])
    out = generate_ai_outputs(results, settings, "claude", client=fake)
    assert out["mode"] == "claude"
    assert out["model"] == "claude-opus-5-5"
    assert all(c["source"] == "claude" and not c["lint_issues"] for c in out["campaigns"])


# ---------------------------------------------------------------- copywriter guardrails


def _copy(**overrides: Any) -> CampaignCopy:
    base = CampaignCopy(
        persona="Lapsing women's-line shoppers",
        strategy="What's new since their last visit.",
        variants=[
            SubjectVariant(
                subject="A lot has changed in women's", preheader="Fresh fits.", angle="benefit"
            ),
            SubjectVariant(
                subject="Something new just landed", preheader="Take a look.", angle="curiosity"
            ),
            SubjectVariant(
                subject="Picked for you this season", preheader="Your styles.", angle="relevance"
            ),
        ],
        body=" ".join(["word"] * 80),
        cta="Shop new women's",
    )
    return base.model_copy(update=overrides)


def test_lint_passes_clean_copy() -> None:
    assert lint_campaign(_copy()) == []


@pytest.mark.parametrize(
    ("overrides", "issue"),
    [
        ({"body": "Huge SALE today, 20% off everything. " + "word " * 60}, "banned"),
        ({"body": "Only $49 for a NEW look. " + "word " * 60}, "price or statistic"),
        ({"body": "This is AMAZING. " + "word " * 60}, "ALL-CAPS"),
        ({"cta": "Click here to shop the new collection"}, "CTA longer"),
        ({"body": "Too short."}, "words"),
    ],
)
def test_lint_catches_violations(overrides: dict[str, Any], issue: str) -> None:
    assert any(issue in msg for msg in lint_campaign(_copy(**overrides)))


def test_offline_campaigns_pass_lint_for_every_segment(results: dict[str, Any]) -> None:
    for seg in results["segments"]:
        record = campaign_offline(seg)
        assert record["lint_issues"] == [], (seg["code"], record["lint_issues"])
        assert record["campaign"] == seg["recommended_arm"]


def test_copywriter_repairs_lint_violations(settings: Settings, results: dict[str, Any]) -> None:
    seg = results["segments"][0]
    bad = _copy(body="Act now! " + "word " * 70)
    fake = FakeAnthropic([parsed(bad), parsed(_copy())])
    record = campaign_with_claude(ClaudeClient(settings, client=fake), seg)
    assert record["lint_issues"] == []
    assert "act now" in fake.calls[1]["messages"][0]["content"].lower()


# ---------------------------------------------------------------- SQL sandbox


@pytest.fixture(scope="module")
def sql() -> SafeSQL:
    frame = pl.DataFrame({"segment": ["A", "A", "B"], "uplift": [0.1, 0.2, 0.05]})
    return SafeSQL({"customers": frame}, max_rows=2)


def test_safe_sql_runs_selects_and_caps_rows(sql: SafeSQL) -> None:
    out = sql.query("SELECT segment, AVG(uplift) AS u FROM customers GROUP BY 1 ORDER BY 1")
    assert out["columns"] == ["segment", "u"]
    assert out["rows"][0] == ["A", pytest.approx(0.15)]
    capped = sql.query("WITH c AS (SELECT * FROM customers) SELECT * FROM c")
    assert capped["row_count"] == 2
    assert capped["truncated"]


@pytest.mark.parametrize(
    "query",
    [
        "DROP TABLE customers",
        "SELECT 1; SELECT 2",
        "COPY customers TO 'out.csv'",
        "ATTACH 'x.db'",
        "INSTALL httpfs",
        "SET enable_external_access = true",
        "PRAGMA database_list",
    ],
)
def test_safe_sql_rejects_non_select(sql: SafeSQL, query: str) -> None:
    with pytest.raises(UnsafeQueryError):
        sql.query(query)


def test_safe_sql_blocks_file_access_inside_select(sql: SafeSQL) -> None:
    with pytest.raises(Exception, match=r"(?i)permission|disabled|external"):
        sql.query("SELECT * FROM read_csv('/etc/passwd')")


# ---------------------------------------------------------------- analyst agent loop


def _agent(
    results: dict[str, Any], facts: dict[str, Any], fake: FakeAnthropic, settings: Settings
) -> AnalystAgent:
    customers = pl.DataFrame(
        {"segment_code": ["Segment A"] * 3, "uplift_mens_email": [0.1, 0.12, 0.08]}
    )
    return AnalystAgent(
        ClaudeClient(settings, client=fake),
        SafeSQL(analyst_tables(results, customers)),
        facts,
        max_turns=4,
    )


def test_agent_runs_tools_and_answers(
    results: dict[str, Any], facts: dict[str, Any], settings: Settings
) -> None:
    fake = FakeAnthropic(
        [
            message(
                [
                    thinking_block(),
                    tool_use("t1", "run_sql", {"query": "SELECT COUNT(*) AS n FROM customers"}),
                    tool_use("t2", "get_fact_sheet", {}),
                ],
                stop_reason="tool_use",
            ),
            message([text_block("There are **3** customers in Segment A.")]),
        ]
    )
    answer = _agent(results, facts, fake, settings).ask("How many customers?")
    assert "3" in answer.answer
    assert answer.turns == 2
    assert [c.tool for c in answer.tool_calls] == ["run_sql", "get_fact_sheet"]
    second = fake.calls[1]["messages"]
    # Full assistant content (thinking included) is replayed unchanged ...
    assert second[1]["role"] == "assistant"
    assert second[1]["content"][0].type == "thinking"
    # ... and both tool results come back in ONE user message.
    assert [r["tool_use_id"] for r in second[2]["content"]] == ["t1", "t2"]
    assert fake.calls[0]["tools"] == TOOLS
    assert all(tool["strict"] for tool in TOOLS)


def test_agent_reports_rejected_sql_to_the_model(
    results: dict[str, Any], facts: dict[str, Any], settings: Settings
) -> None:
    fake = FakeAnthropic(
        [
            message(
                [tool_use("t1", "run_sql", {"query": "DROP TABLE customers"})],
                stop_reason="tool_use",
            ),
            message([text_block("I can only read data.")]),
        ]
    )
    answer = _agent(results, facts, fake, settings).ask("Delete everything")
    result = fake.calls[1]["messages"][2]["content"][0]
    assert result["is_error"]
    assert "Rejected" in result["content"]
    assert not answer.tool_calls[0].ok


def test_agent_stops_after_max_turns(
    results: dict[str, Any], facts: dict[str, Any], settings: Settings
) -> None:
    loop = [
        message([tool_use(f"t{i}", "get_fact_sheet", {})], stop_reason="tool_use") for i in range(4)
    ]
    with pytest.raises(LLMError, match="4 turns"):
        _agent(results, facts, FakeAnthropic(loop), settings).ask("Loop forever")


def test_fact_sheet_is_compact_and_serialisable(facts: dict[str, Any]) -> None:
    payload = text_of(facts)
    assert len(payload) < 20_000
    assert {"campaign_effects", "segments", "targeting_under_budget", "unit_economics"} <= set(
        facts
    )

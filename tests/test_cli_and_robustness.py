"""Command line entry points and the repeated-split robustness study."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from growthpilot import __version__
from growthpilot.cli import app
from growthpilot.config import Settings, get_settings
from growthpilot.data.features import CausalData
from growthpilot.reporting.charts import render_robustness
from growthpilot.reporting.markdown import robustness_markdown
from growthpilot.robustness import run_robustness

runner = CliRunner()
RESULTS = Path(__file__).parent / "fixtures" / "results_no_ai.json"


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point every output directory at a temp dir and make sure no credentials leak in."""
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    for name in ("artifacts_dir", "reports_dir", "dashboard_data_dir", "docs_images_dir"):
        monkeypatch.setenv(f"GROWTHPILOT_{name.upper()}", str(tmp_path / name))
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


def test_help_lists_every_command() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in ("run", "ask", "brief", "robustness", "serve", "download", "version"):
        assert command in result.output


def test_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_brief_regenerates_the_ai_layer_offline(workdir: Path) -> None:
    latest = workdir / "artifacts_dir" / "latest"
    latest.mkdir(parents=True)
    (latest / "results.json").write_text(RESULTS.read_text())
    result = runner.invoke(app, ["brief", "--llm", "offline"])
    assert result.exit_code == 0, result.output
    refreshed = json.loads((latest / "results.json").read_text())
    assert refreshed["ai"]["mode"] == "offline"
    assert refreshed["ai"]["grounding"]["passed"]
    assert (workdir / "reports_dir" / "growth_brief.md").exists()
    assert (workdir / "dashboard_data_dir" / "growthpilot.json").exists()


def test_brief_and_ask_need_a_previous_run(workdir: Path) -> None:
    assert runner.invoke(app, ["brief"]).exit_code == 1
    assert runner.invoke(app, ["ask", "Which segment first?"]).exit_code == 1


def test_ask_explains_how_to_sign_in(workdir: Path) -> None:
    latest = workdir / "artifacts_dir" / "latest"
    latest.mkdir(parents=True)
    (latest / "results.json").write_text(RESULTS.read_text())
    result = runner.invoke(app, ["ask", "Which segment first?"])
    assert result.exit_code == 1
    assert "ant auth login" in result.output


def test_invalid_options_are_rejected(workdir: Path) -> None:
    assert runner.invoke(app, ["run", "--llm", "gpt"]).exit_code != 0
    assert runner.invoke(app, ["robustness", "--splits", "1"]).exit_code != 0


def test_robustness_study_on_synthetic_data(synthetic_data: CausalData, tmp_path: Path) -> None:
    report = run_robustness(
        synthetic_data, Settings(), seeds=[1, 2, 3], reference_seed=7, learners=["T-Learner"]
    )
    assert report["n_splits"] == 3
    assert report["champion_counts"] == {"T-Learner": 3}
    keys = {row["key"] for row in report["summary"]}
    assert {"0.10_random", "all_response", "everyone_blast"} <= keys
    for row in report["summary"]:
        stats = row["difference_per_1000"]
        assert stats["min"] <= stats["median"] <= stats["max"]
        assert len(row["values"]) == 3
    # On synthetic data the women's e-mail only works for women's-line buyers, so routing
    # by segment must beat sending one campaign to everyone in every split.
    everyone = next(r for r in report["summary"] if r["key"] == "everyone_blast")
    assert everyone["difference_per_1000"]["share_positive"] == 1.0
    markdown = robustness_markdown(report)
    assert "3 fresh random splits" in markdown
    paths = render_robustness(report, tmp_path)
    assert [p.name for p in paths] == ["robustness.png", "robustness-dark.png"]

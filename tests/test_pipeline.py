"""End to end on the real dataset: every stage runs and every export is written."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from growthpilot.config import Settings
from growthpilot.pipeline import run_pipeline

DATA_DIR = Path(os.environ.get("GROWTHPILOT_TEST_DATA_DIR", "data"))

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], Settings]:
    out = tmp_path_factory.mktemp("run")
    settings = Settings(
        data_dir=DATA_DIR,  # downloaded (and checksum-verified) if missing
        artifacts_dir=out / "artifacts",
        dashboard_data_dir=out / "dashboard",
        docs_images_dir=out / "images",
        reports_dir=out / "reports",
        bootstrap_samples=200,
    )
    return run_pipeline(settings, llm_mode="offline", fast=True), settings


def test_run_produces_every_section(run: tuple[dict[str, Any], Settings]) -> None:
    results, _ = run
    expected = {
        "meta",
        "data_contract",
        "readout",
        "heterogeneity",
        "leaderboard",
        "segments",
        "uplift_drivers",
        "policy",
        "bandit",
        "drift",
        "governance",
        "ai",
        "timings_seconds",
    }
    assert expected <= set(results)
    assert results["meta"]["dataset"]["customers"] == 64_000
    assert all(results["data_contract"]["checks"].values())
    assert sum(r["champion"] for r in results["leaderboard"]) == 1


def test_campaign_effects_match_the_published_experiment(
    run: tuple[dict[str, Any], Settings],
) -> None:
    results, _ = run
    visit = {r["arm"]: r for r in results["readout"] if r["outcome"] == "visit"}
    # Hillstrom (2008): visit rate 10.6% control, 18.3% men's e-mail, 15.1% women's e-mail.
    assert visit["mens_email"]["control_mean"] == pytest.approx(0.106, abs=0.001)
    assert visit["mens_email"]["treated_mean"] == pytest.approx(0.183, abs=0.001)
    assert visit["womens_email"]["treated_mean"] == pytest.approx(0.151, abs=0.001)


def test_targeting_beats_random_at_a_small_budget(run: tuple[dict[str, Any], Settings]) -> None:
    results, _ = run
    comp = next(
        c
        for c in results["policy"]["comparisons"]
        if c["b"] == "random" and c["budget"] == 0.1 and c["outcome"] == "visit"
    )
    assert comp["difference"]["value"] > 0


def test_exports_are_written(run: tuple[dict[str, Any], Settings]) -> None:
    results, s = run
    run_dir = s.artifacts_dir / "runs" / results["meta"]["run_id"]
    for path in (
        run_dir / "results.json",
        run_dir / "model.joblib",
        run_dir / "customers.parquet",
        s.artifacts_dir / "serving" / "model.joblib",
        s.artifacts_dir / "latest" / "results.json",
        s.dashboard_data_dir / "growthpilot.json",
        s.reports_dir / "growth_brief.md",
        s.docs_images_dir / "budget_curve.png",
        s.docs_images_dir / "budget_curve-dark.png",
        s.docs_images_dir / "segments.png",
    ):
        assert path.exists(), path
    assert results["ai"]["grounding"]["passed"]
    assert "GrowthPilot growth brief" in (s.reports_dir / "growth_brief.md").read_text()

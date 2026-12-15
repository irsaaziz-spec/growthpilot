"""Charts are re-rendered only when the numbers they show change."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from growthpilot.reporting.charts import render_all

RESULTS = Path(__file__).parent / "fixtures" / "results_no_ai.json"


def _mtimes(paths: list[Path]) -> list[int]:
    return [p.stat().st_mtime_ns for p in paths]


def test_unchanged_numbers_keep_the_existing_images(tmp_path: Path) -> None:
    results: dict[str, Any] = json.loads(RESULTS.read_text())
    paths = render_all(results, tmp_path)
    assert len(paths) == 10
    assert all(p.exists() and p.stat().st_size > 10_000 for p in paths)
    assert (tmp_path / ".charts.sha256").exists()
    first = _mtimes(paths)

    # A new run id, timestamps and timings do not change what the charts show.
    rerun = copy.deepcopy(results)
    rerun["meta"]["run_id"] = "another-run"
    rerun["timings_seconds"] = {"anything": 1.0}
    assert _mtimes(render_all(rerun, tmp_path)) == first

    # A changed number does, and so does force=True.
    moved = copy.deepcopy(results)
    moved["bandit"]["regret_recovered_vs_ab_test"] = 0.5
    assert _mtimes(render_all(moved, tmp_path)) != first
    second = _mtimes(paths)
    assert _mtimes(render_all(moved, tmp_path, force=True)) != second

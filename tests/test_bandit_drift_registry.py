"""Online learning (replay), drift monitoring and champion/challenger governance."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from growthpilot.experiments.bandit import (
    FixedPolicy,
    ThompsonSampler,
    UniformRandom,
    context_ids,
    replay,
)
from growthpilot.monitoring.drift import drift_report, psi
from growthpilot.registry import champion_run_id, promote_if_better


def _uniform_log(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = rng.integers(0, 3, n)
    rates = np.array([0.10, 0.18, 0.14])
    y = (rng.random(n) < rates[t]).astype(float)
    return t, y


def test_replay_of_a_fixed_policy_is_unbiased() -> None:
    t, y = _uniform_log(30_000, 0)
    ctx = np.zeros_like(t)
    res = replay(
        lambda: FixedPolicy(np.array([1])), ctx, t, y, contact_cost=0.0, n_replays=2, seed=0
    )
    assert res.final == pytest.approx(0.18, abs=0.01)
    assert res.arm_share[1] == pytest.approx(1.0)


def test_thompson_sampling_learns_the_best_arm_and_beats_uniform() -> None:
    t, y = _uniform_log(30_000, 1)
    ctx = np.zeros_like(t)
    kw = {"contact_cost": 0.02, "n_replays": 3, "seed": 0}
    ts = replay(lambda: ThompsonSampler(1, 3, 0.02), ctx, t, y, **kw)
    ab = replay(lambda: UniformRandom(3), ctx, t, y, **kw)
    assert ts.final > ab.final + 0.02
    assert int(np.argmax(ts.arm_share)) == 1
    assert ts.band_low[-1] <= ts.mean_reward[-1] <= ts.band_high[-1]


def test_context_ids_are_dense_and_stable() -> None:
    ids, names = context_ids(["a", "b", "a"], ["x", "x", "y"])
    assert names == ["a | x", "a | y", "b | x"]
    np.testing.assert_array_equal(ids, [0, 2, 1])


def test_psi_detects_shift_but_not_noise() -> None:
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 20_000)
    assert psi(ref, rng.normal(0, 1, 20_000)) < 0.01
    assert psi(ref, rng.normal(1.0, 1, 20_000)) > 0.2
    binary = (rng.random(5000) < 0.3).astype(float)
    assert psi(binary, binary) == pytest.approx(0.0, abs=1e-9)
    report = drift_report(
        np.column_stack([ref, ref]), np.column_stack([ref, ref + 2]), ("a", "b"), threshold=0.2
    )
    assert report["status"] == "drift"
    assert report["max_feature"] == "b"


def test_champion_challenger_gate(tmp_path: Path) -> None:
    first = promote_if_better(
        tmp_path, run_id="r1", challenger_metrics={"test_qini_mean": 0.040}, tolerance=0.02
    )
    assert first["promoted"]
    worse = promote_if_better(
        tmp_path, run_id="r2", challenger_metrics={"test_qini_mean": 0.030}, tolerance=0.02
    )
    assert not worse["promoted"]
    assert champion_run_id(tmp_path) == "r1"
    close = promote_if_better(
        tmp_path, run_id="r3", challenger_metrics={"test_qini_mean": 0.0395}, tolerance=0.02
    )
    assert close["promoted"]
    assert champion_run_id(tmp_path) == "r3"
    history = json.loads((tmp_path / "registry.json").read_text())["history"]
    assert [h["run_id"] for h in history] == ["r1", "r2", "r3"]

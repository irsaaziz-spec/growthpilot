"""Uplift metrics match scikit-uplift; off-policy estimators are unbiased."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from growthpilot.causal.metrics import (
    bootstrap_ci,
    dr_contributions,
    ipw_contributions,
    normal_ci,
    qini_coefficient,
    uplift_at_k,
)

FIXTURE = Path(__file__).parent / "fixtures" / "sklift_reference_cases.json"


@pytest.fixture(scope="module")
def sklift_cases() -> list[dict]:
    return json.loads(FIXTURE.read_text())


def test_qini_matches_scikit_uplift(sklift_cases: list[dict]) -> None:
    for case in sklift_cases:
        y, w, s = (np.asarray(case[k], dtype=float) for k in ("y", "w", "s"))
        got = qini_coefficient(y, w.astype(np.int64), s)
        assert got == pytest.approx(case["sklift_qini"], abs=1e-9)


def test_uplift_at_k_matches_scikit_uplift(sklift_cases: list[dict]) -> None:
    for case in sklift_cases:
        y, w, s = (np.asarray(case[k], dtype=float) for k in ("y", "w", "s"))
        got = uplift_at_k(y, w.astype(np.int64), s, k=0.3)
        assert got == pytest.approx(case["sklift_uplift_at_30"], abs=1e-9)


def test_qini_is_zero_for_random_and_positive_for_oracle() -> None:
    rng = np.random.default_rng(1)
    n = 40_000
    x = rng.random(n)
    w = rng.integers(0, 2, n)
    y = (rng.random(n) < 0.1 + 0.2 * x * w).astype(float)
    random_score = qini_coefficient(y, w, rng.random(n))
    oracle_score = qini_coefficient(y, w, x)
    assert abs(random_score) < 0.04
    assert oracle_score > 0.08
    assert oracle_score > random_score + 0.05


def test_uplift_at_k_rejects_bad_k() -> None:
    with pytest.raises(ValueError, match="k must be"):
        uplift_at_k(np.ones(4), np.array([0, 1, 0, 1]), np.arange(4.0), k=0)


def _simulate(n: int, seed: int) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    x = rng.random(n)
    t = rng.integers(0, 3, n)
    p = np.column_stack([0.1 + 0 * x, 0.1 + 0.1 * x, 0.1 + 0.2 * (x > 0.5)])
    y = (rng.random(n) < p[np.arange(n), t]).astype(float)
    return x, t, y, p


def test_ipw_and_dr_are_unbiased_for_a_known_policy() -> None:
    # Policy: arm 2 if x > 0.5 else arm 1 -> true value E[p(x, pi(x))]
    estimates_ipw, estimates_dr = [], []
    for seed in range(30):
        x, t, y, p = _simulate(6000, seed)
        actions = np.where(x > 0.5, 2, 1)
        truth = p[np.arange(len(x)), actions].mean()
        e = np.bincount(t, minlength=3) / len(t)
        mu_bad = np.full((len(x), 3), 0.5)  # deliberately wrong outcome model
        estimates_ipw.append(ipw_contributions(y, t, e, actions).mean() - truth)
        estimates_dr.append(dr_contributions(y, t, e, actions, mu_bad).mean() - truth)
    # Mean error across replications is ~0 (unbiased) even with a wrong outcome model:
    # it stays within 3.5 standard errors of zero.
    for errors in (np.array(estimates_ipw), np.array(estimates_dr)):
        assert abs(errors.mean()) < 3.5 * errors.std(ddof=1) / np.sqrt(len(errors))


def test_dr_with_good_outcome_model_has_lower_variance() -> None:
    x, t, y, p = _simulate(20_000, 7)
    e = np.bincount(t, minlength=3) / len(t)
    actions = np.where(x > 0.5, 2, 1)
    ipw = ipw_contributions(y, t, e, actions)
    dr = dr_contributions(y, t, e, actions, p)  # oracle outcome model
    assert dr.std() < ipw.std()
    assert abs(dr.mean() - ipw.mean()) < 0.01


def test_confidence_intervals_cover_the_mean() -> None:
    rng = np.random.default_rng(3)
    values = rng.normal(1.0, 2.0, 5000)
    normal = normal_ci(values)
    boot = bootstrap_ci(values, n_boot=400, seed=1)
    for est in (normal, boot):
        assert est.ci_low < values.mean() < est.ci_high
        assert est.ci_low < 1.0 < est.ci_high
    assert boot.ci_high - boot.ci_low == pytest.approx(normal.ci_high - normal.ci_low, rel=0.15)

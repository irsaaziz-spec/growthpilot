"""Uplift-ranking metrics and unbiased off-policy evaluation for randomised data.

Ranking quality (binary treatment vs. control):

* :func:`qini_curve` / :func:`uplift_curve` – cumulative incremental outcomes when
  targeting customers in descending score order.
* :func:`qini_coefficient` – area between the model's Qini curve and random
  targeting, normalised by the perfect model (scikit-uplift compatible).
* :func:`uplift_at_k` – observed treated-minus-control rate in the top *k* %.

Policy value (any number of arms): :func:`dr_contributions` /
:func:`ipw_contributions` return one unbiased per-customer term whose mean is the
expected outcome if the policy had been deployed (Dudík et al., 2011).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from growthpilot.data.features import FloatArray, IntArray


def _curve_points(
    y: FloatArray, treated: IntArray, score: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
    """Cumulative counts evaluated at each *distinct* score threshold (ties grouped)."""
    order = np.argsort(score, kind="mergesort")[::-1]
    y_s = y[order].astype(np.float64)
    w_s = treated[order].astype(np.float64)
    s_s = score[order]
    thresholds = np.r_[np.where(np.diff(s_s))[0], s_s.size - 1]
    n_all = (thresholds + 1).astype(np.float64)
    n_t = np.cumsum(w_s)[thresholds]
    y_t = np.cumsum(y_s * w_s)[thresholds]
    y_c = np.cumsum(y_s * (1.0 - w_s))[thresholds]
    return n_all, n_t, n_all - n_t, y_t, y_c


def _with_origin(x: FloatArray, v: FloatArray) -> tuple[FloatArray, FloatArray]:
    if x.size == 0 or x[0] != 0 or v[0] != 0:
        return np.r_[0.0, x], np.r_[0.0, v]
    return x, v


def qini_curve(
    y: FloatArray, treated: IntArray, score: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Qini curve: ``Q(k) = Y_t(k) − Y_c(k)·N_t(k)/N_c(k)`` over the top-k customers."""
    n_all, n_t, n_c, y_t, y_c = _curve_points(y, treated, score)
    ratio = np.divide(n_t, n_c, out=np.zeros_like(n_t), where=n_c != 0)
    return _with_origin(n_all, y_t - y_c * ratio)


def uplift_curve(
    y: FloatArray, treated: IntArray, score: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Uplift curve: ``(rate_t(k) − rate_c(k)) · k`` over the top-k customers."""
    n_all, n_t, n_c, y_t, y_c = _curve_points(y, treated, score)
    rate_t = np.divide(y_t, n_t, out=np.zeros_like(y_t), where=n_t != 0)
    rate_c = np.divide(y_c, n_c, out=np.zeros_like(y_c), where=n_c != 0)
    return _with_origin(n_all, (rate_t - rate_c) * n_all)


def perfect_qini_curve(y: FloatArray, treated: IntArray) -> tuple[FloatArray, FloatArray]:
    """Best achievable Qini curve (scikit-uplift's definition, negative effects allowed):
    treated responders first, control responders last."""
    w = treated.astype(np.float64)
    return qini_curve(y, treated, y * w - y * (1.0 - w))


def qini_coefficient(y: FloatArray, treated: IntArray, score: FloatArray) -> float:
    """Normalised area between the Qini curve and random targeting (0 = random, 1 = perfect).

    Numerically identical to ``sklift.metrics.qini_auc_score`` for binary outcomes.
    """
    x, q = qini_curve(y, treated, score)
    px, pq = perfect_qini_curve(y, treated)
    baseline = float(np.trapezoid([0.0, pq[-1]], [0.0, px[-1]]))
    perfect = float(np.trapezoid(pq, px)) - baseline
    actual = float(np.trapezoid(q, x)) - baseline
    return actual / perfect if perfect != 0 else 0.0


def uplift_at_k(y: FloatArray, treated: IntArray, score: FloatArray, k: float = 0.3) -> float:
    """Observed uplift (treated rate − control rate) among the top ``k`` fraction by score."""
    if not 0.0 < k <= 1.0:
        raise ValueError("k must be in (0, 1]")
    order = np.argsort(score, kind="mergesort")[::-1]  # same tie order as scikit-uplift
    top = order[: max(1, int(k * len(y)))]
    yt, wt = y[top], treated[top].astype(bool)
    if wt.all() or (~wt).all():
        return float("nan")
    return float(yt[wt].mean() - yt[~wt].mean())


# --------------------------------------------------------------------------------------
# Off-policy evaluation
# --------------------------------------------------------------------------------------


def ipw_contributions(
    y: FloatArray, t: IntArray, propensity: FloatArray, actions: IntArray
) -> FloatArray:
    """Inverse-propensity terms: ``1[T=π(X)]·Y / e_T``. Their mean is unbiased."""
    return np.asarray((t == actions) * y / propensity[t], dtype=np.float64)


def dr_contributions(
    y: FloatArray, t: IntArray, propensity: FloatArray, actions: IntArray, mu_hat: FloatArray
) -> FloatArray:
    """Doubly-robust terms: ``μ̂_π(X) + 1[T=π(X)]·(Y − μ̂_T(X)) / e_T``.

    ``mu_hat`` (shape ``(n, n_arms)``) must come from models trained on *other* data.
    With known propensities the mean is unbiased whatever the quality of ``mu_hat``;
    better outcome models simply give tighter confidence intervals than plain IPW.
    """
    rows = np.arange(len(y))
    terms = mu_hat[rows, actions] + (t == actions) * (y - mu_hat[rows, t]) / propensity[t]
    return np.asarray(terms, dtype=np.float64)


@dataclass(frozen=True)
class Estimate:
    value: float
    ci_low: float
    ci_high: float

    def as_dict(self) -> dict[str, float]:
        return {"value": self.value, "ci_low": self.ci_low, "ci_high": self.ci_high}


def normal_ci(contributions: FloatArray, z: float = 1.959964) -> Estimate:
    mean = float(contributions.mean())
    se = float(contributions.std(ddof=1) / np.sqrt(len(contributions)))
    return Estimate(mean, mean - z * se, mean + z * se)


def bootstrap_ci(
    contributions: FloatArray,
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
    chunk: int = 200,
) -> Estimate:
    """Percentile bootstrap CI of the mean (chunked to keep memory flat)."""
    rng = np.random.default_rng(seed)
    n = len(contributions)
    means = np.empty(n_boot)
    for start in range(0, n_boot, chunk):
        size = min(chunk, n_boot - start)
        idx = rng.integers(0, n, size=(size, n))
        means[start : start + size] = contributions[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return Estimate(float(contributions.mean()), float(lo), float(hi))

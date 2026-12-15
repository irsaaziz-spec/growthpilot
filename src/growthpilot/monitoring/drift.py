"""Population Stability Index (PSI) drift monitoring between two customer batches.

PSI = Σ (p_i − q_i) · ln(p_i / q_i) over quantile bins of the reference batch.
Rule of thumb: < 0.1 stable, 0.1–0.2 moderate shift, > 0.2 significant shift.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from growthpilot.data.features import FloatArray


def psi(reference: FloatArray, current: FloatArray, *, bins: int = 10, eps: float = 1e-6) -> float:
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if edges.size < 3:  # (near-)binary feature: compare category shares directly
        values = np.union1d(np.unique(reference), np.unique(current))
        p = np.array([(reference == v).mean() for v in values])
        q = np.array([(current == v).mean() for v in values])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
        p = np.histogram(reference, edges)[0] / len(reference)
        q = np.histogram(current, edges)[0] / len(current)
    p, q = np.clip(p, eps, None), np.clip(q, eps, None)
    return float(np.sum((q - p) * np.log(q / p)))


def drift_report(
    reference: FloatArray,
    current: FloatArray,
    feature_names: tuple[str, ...],
    *,
    threshold: float = 0.2,
) -> dict[str, Any]:
    scores = {name: psi(reference[:, i], current[:, i]) for i, name in enumerate(feature_names)}
    worst = max(scores, key=lambda k: scores[k])
    return {
        "metric": "PSI",
        "threshold": threshold,
        "features": scores,
        "max_feature": worst,
        "max_psi": scores[worst],
        "status": "drift" if scores[worst] > threshold else "stable",
    }

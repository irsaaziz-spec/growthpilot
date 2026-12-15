"""Shared fixtures: a small synthetic RCT shaped like Hillstrom, with known effects."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from growthpilot.data.features import CausalData, build_causal_data
from growthpilot.data.hillstrom import ARMS

#: Small-sample settings for the effect models (the production ones assume 30K+ rows).
FAST_EFFECT_PARAMS = {"min_child_samples": 100, "num_leaves": 4, "n_estimators": 80}
FAST_OUTCOME_PARAMS = {"n_estimators": 120, "min_child_samples": 50}


def true_visit_effects(df: pl.DataFrame) -> np.ndarray:
    """Ground truth used by :func:`make_synthetic_rct`, shape ``(n, 2)``."""
    womens = df["womens"].to_numpy()
    return np.column_stack([np.full(df.height, 0.08), 0.12 * womens])


def make_synthetic_rct(n: int = 6000, seed: int = 0) -> pl.DataFrame:
    """Hillstrom-shaped randomised experiment with known heterogeneous effects.

    * baseline visit rate 10% (+5 pp if the last purchase was within 4 months)
    * men's e-mail: +8 pp for everyone
    * women's e-mail: +12 pp for women's-line buyers, no effect for anyone else
    """
    rng = np.random.default_rng(seed)
    recency = rng.integers(1, 13, n)
    history = np.round(rng.gamma(2.0, 120.0, n) + 29.99, 2)
    profile = rng.choice(3, n, p=[0.45, 0.45, 0.10])  # mens only, womens only, both
    mens = (profile != 1).astype(np.int64)
    womens = (profile != 0).astype(np.int64)
    t = rng.integers(0, 3, n)
    base = 0.10 + 0.05 * (recency <= 4)
    effect = np.where(t == 1, 0.08, np.where(t == 2, 0.12 * womens, 0.0))
    visit = (rng.random(n) < base + effect).astype(np.int64)
    conversion = (visit * (rng.random(n) < 0.08)).astype(np.int64)
    spend = np.where(conversion == 1, np.round(rng.gamma(3.0, 40.0, n) + 1.0, 2), 0.0)
    df = pl.DataFrame(
        {
            "recency": recency.astype(np.int64),
            "history_segment": np.where(history < 100, "1) $0 - $100", "2) $100 - $200"),
            "history": history,
            "mens": mens,
            "womens": womens,
            "zip_code": rng.choice(["Urban", "Surburban", "Rural"], n),
            "newbie": rng.integers(0, 2, n).astype(np.int64),
            "channel": rng.choice(["Phone", "Web", "Multichannel"], n),
            "segment": np.array(ARMS)[t],
            "visit": visit,
            "conversion": conversion,
            "spend": spend,
        }
    )
    return df.with_row_index("customer_id").with_columns(pl.Series("treatment", t.astype(np.int64)))


@pytest.fixture(scope="session")
def synthetic_df() -> pl.DataFrame:
    return make_synthetic_rct()


@pytest.fixture(scope="session")
def synthetic_data(synthetic_df: pl.DataFrame) -> CausalData:
    return build_causal_data(synthetic_df)

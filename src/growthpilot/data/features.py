"""Feature engineering shared by training, batch scoring and the online API.

One function (:func:`feature_frame`) turns raw customer attributes into the model
matrix, so training/serving skew is impossible by construction.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray
from sklearn.model_selection import train_test_split

from growthpilot.data.hillstrom import OUTCOMES

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

#: Raw customer attributes required to score a customer (no outcomes, no treatment).
RAW_ATTRIBUTES: tuple[str, ...] = (
    "recency",
    "history",
    "mens",
    "womens",
    "newbie",
    "zip_code",
    "channel",
)

FEATURE_NAMES: tuple[str, ...] = (
    "recency",
    "history",
    "mens",
    "womens",
    "newbie",
    "zip_rural",
    "zip_urban",
    "channel_phone",
    "channel_web",
)


def feature_frame(df: pl.DataFrame) -> pl.DataFrame:
    """Raw attributes → numeric model features (one-hot for the small categoricals)."""
    return df.select(
        pl.col("recency").cast(pl.Float64),
        pl.col("history").cast(pl.Float64),
        pl.col("mens").cast(pl.Float64),
        pl.col("womens").cast(pl.Float64),
        pl.col("newbie").cast(pl.Float64),
        (pl.col("zip_code") == "Rural").cast(pl.Float64).alias("zip_rural"),
        (pl.col("zip_code") == "Urban").cast(pl.Float64).alias("zip_urban"),
        (pl.col("channel") == "Phone").cast(pl.Float64).alias("channel_phone"),
        (pl.col("channel") == "Web").cast(pl.Float64).alias("channel_web"),
    )


def feature_matrix(df: pl.DataFrame) -> FloatArray:
    return feature_frame(df).to_numpy().astype(np.float64)


def features_from_records(records: Sequence[Mapping[str, Any]]) -> FloatArray:
    """Build the model matrix from API payloads (list of attribute dicts)."""
    frame = pl.DataFrame(
        [{k: r[k] for k in RAW_ATTRIBUTES} for r in records],
        schema={
            "recency": pl.Int64,
            "history": pl.Float64,
            "mens": pl.Int64,
            "womens": pl.Int64,
            "newbie": pl.Int64,
            "zip_code": pl.String,
            "channel": pl.String,
        },
    )
    return feature_matrix(frame)


def add_segments(df: pl.DataFrame) -> pl.DataFrame:
    """Human-readable segments used for insights, the bandit context and campaigns."""
    return df.with_columns(
        pl.when((pl.col("mens") == 1) & (pl.col("womens") == 1))
        .then(pl.lit("both"))
        .when(pl.col("mens") == 1)
        .then(pl.lit("mens_only"))
        .otherwise(pl.lit("womens_only"))
        .alias("purchase_profile"),
        pl.when(pl.col("recency") <= 3)
        .then(pl.lit("1-3m"))
        .when(pl.col("recency") <= 6)
        .then(pl.lit("4-6m"))
        .when(pl.col("recency") <= 9)
        .then(pl.lit("7-9m"))
        .otherwise(pl.lit("10-12m"))
        .alias("recency_bucket"),
        pl.when(pl.col("history") < 100)
        .then(pl.lit("<$100"))
        .when(pl.col("history") < 350)
        .then(pl.lit("$100-350"))
        .otherwise(pl.lit("$350+"))
        .alias("value_tier"),
    )


@dataclass(frozen=True)
class CausalData:
    """A randomised experiment: features ``X``, treatment codes ``t`` and outcomes ``y``."""

    X: FloatArray
    t: IntArray
    y: dict[str, FloatArray]
    frame: pl.DataFrame
    n_arms: int = 3

    def __len__(self) -> int:
        return int(self.t.shape[0])

    def subset(self, idx: IntArray) -> CausalData:
        return CausalData(
            X=self.X[idx],
            t=self.t[idx],
            y={k: v[idx] for k, v in self.y.items()},
            frame=self.frame[idx.tolist()],
            n_arms=self.n_arms,
        )

    def propensities(self) -> FloatArray:
        """Empirical assignment probabilities (the design is known: ~1/3 each)."""
        counts = np.bincount(self.t, minlength=self.n_arms).astype(np.float64)
        return np.asarray(counts / counts.sum(), dtype=np.float64)


def build_causal_data(df: pl.DataFrame) -> CausalData:
    frame = add_segments(df)
    return CausalData(
        X=feature_matrix(frame),
        t=frame["treatment"].to_numpy().astype(np.int64),
        y={o: frame[o].to_numpy().astype(np.float64) for o in OUTCOMES},
        frame=frame,
    )


def split(
    data: CausalData, *, test_size: float, seed: int
) -> tuple[CausalData, CausalData]:
    """Stratified (treatment × visit) split so both halves stay balanced RCTs."""
    strata = data.t * 2 + data.y["visit"].astype(np.int64)
    idx = np.arange(len(data))
    train_idx, test_idx = train_test_split(
        idx, test_size=test_size, random_state=seed, stratify=strata
    )
    return data.subset(np.sort(train_idx)), data.subset(np.sort(test_idx))

"""The data contract rejects broken experiments before any model sees them."""

from __future__ import annotations

import polars as pl
import pytest

from growthpilot.data.features import add_segments, feature_matrix, features_from_records
from growthpilot.data.hillstrom import DataValidationError, run_data_contract, validate_schema
from tests.conftest import make_synthetic_rct


def _raw(df: pl.DataFrame) -> pl.DataFrame:
    return df.drop("customer_id", "treatment")


def test_valid_experiment_passes(synthetic_df: pl.DataFrame) -> None:
    validate_schema(_raw(synthetic_df))
    report = run_data_contract(synthetic_df)
    assert report.passed
    assert report.srm_p_value > 0.001
    assert sum(report.arm_counts.values()) == synthetic_df.height


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("recency", 13, "recency in 1..12"),
        ("zip_code", "Mars", "known zip_code"),
        ("segment", "SMS", "known segment"),
    ],
)
def test_domain_violations_are_caught(
    synthetic_df: pl.DataFrame, column: str, value: object, message: str
) -> None:
    broken = _raw(synthetic_df).with_columns(
        pl.when(pl.int_range(pl.len()) == 0)
        .then(pl.lit(value))
        .otherwise(pl.col(column))
        .alias(column)
    )
    with pytest.raises(DataValidationError, match=message):
        validate_schema(broken)


def test_conversion_without_visit_is_caught(synthetic_df: pl.DataFrame) -> None:
    broken = _raw(synthetic_df).with_columns(pl.lit(1, dtype=pl.Int64).alias("conversion"))
    with pytest.raises(DataValidationError, match="conversion implies visit"):
        validate_schema(broken)


def test_sample_ratio_mismatch_is_caught() -> None:
    df = make_synthetic_rct(9000, seed=5)
    skewed = pl.concat([df, df.filter(pl.col("treatment") == 1).head(800)])
    with pytest.raises(DataValidationError, match="no_sample_ratio_mismatch"):
        run_data_contract(skewed)


def test_serving_features_match_training_features(synthetic_df: pl.DataFrame) -> None:
    head = synthetic_df.head(20)
    records = head.select(
        "recency", "history", "mens", "womens", "newbie", "zip_code", "channel"
    ).to_dicts()
    assert (features_from_records(records) == feature_matrix(head)).all()
    segs = add_segments(head)
    assert set(segs["purchase_profile"].unique()) <= {"both", "mens_only", "womens_only"}

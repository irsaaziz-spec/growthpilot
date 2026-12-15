"""MineThatData E-Mail Analytics Challenge (Kevin Hillstrom, 2008).

64,000 customers who purchased within the last 12 months were randomly split into
three equal arms: a men's merchandise e-mail, a women's merchandise e-mail, or no
e-mail. Outcomes were tracked for the following two weeks. Because assignment was
randomised, every causal number in this project is identified without modelling
assumptions about confounding: the data is a real randomised controlled trial.

This module downloads the file, verifies its checksum and enforces a *data contract*
(schema, domains, sample-ratio mismatch and covariate balance) before anything
downstream is allowed to trust it.
"""

from __future__ import annotations

import hashlib
import logging
import shutil
import tempfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats

logger = logging.getLogger(__name__)

HILLSTROM_URL = "https://hillstorm1.s3.us-east-2.amazonaws.com/hillstorm_no_indices.csv.gz"
HILLSTROM_SHA256 = "bab6578f60db5d792f1c2372c502f029152a5249cf5ea84390f3b7f885d7234f"
HILLSTROM_FILENAME = "hillstrom.csv.gz"

#: Treatment arms; the position is the integer treatment code used everywhere.
ARMS: tuple[str, ...] = ("No E-Mail", "Mens E-Mail", "Womens E-Mail")
ARM_KEYS: tuple[str, ...] = ("control", "mens_email", "womens_email")
ARM_LABELS: tuple[str, ...] = ("No e-mail", "Men's e-mail", "Women's e-mail")
OUTCOMES: tuple[str, ...] = ("visit", "conversion", "spend")

EXPECTED_SCHEMA: dict[str, type[pl.DataType]] = {
    "recency": pl.Int64,
    "history_segment": pl.String,
    "history": pl.Float64,
    "mens": pl.Int64,
    "womens": pl.Int64,
    "zip_code": pl.String,
    "newbie": pl.Int64,
    "channel": pl.String,
    "segment": pl.String,
    "visit": pl.Int64,
    "conversion": pl.Int64,
    "spend": pl.Float64,
}
ZIP_CODES = ("Rural", "Surburban", "Urban")  # sic: the source spells it "Surburban"
CHANNELS = ("Multichannel", "Phone", "Web")
BALANCE_COVARIATES = ("recency", "history", "mens", "womens", "newbie")


class DataValidationError(ValueError):
    """Raised when the dataset violates the data contract."""


@dataclass
class DataContractReport:
    """Result of the data contract checks; exported to the dashboard."""

    rows: int
    arm_counts: dict[str, int]
    srm_p_value: float
    max_abs_smd: float
    checks: dict[str, bool] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(self.checks.values())


def download_hillstrom(data_dir: Path, *, force: bool = False) -> Path:
    """Download the dataset once (atomically) and verify its SHA-256 checksum."""
    data_dir.mkdir(parents=True, exist_ok=True)
    dest = data_dir / HILLSTROM_FILENAME
    if dest.exists() and not force:
        _verify_checksum(dest)
        return dest

    logger.info("Downloading Hillstrom dataset from %s", HILLSTROM_URL)
    with tempfile.NamedTemporaryFile(dir=data_dir, delete=False, suffix=".part") as tmp:
        tmp_path = Path(tmp.name)
        with urllib.request.urlopen(HILLSTROM_URL, timeout=120) as response:  # noqa: S310
            shutil.copyfileobj(response, tmp)
    try:
        _verify_checksum(tmp_path)
    except DataValidationError:
        tmp_path.unlink(missing_ok=True)
        raise
    tmp_path.replace(dest)
    return dest


def _verify_checksum(path: Path) -> None:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != HILLSTROM_SHA256:
        raise DataValidationError(
            f"Checksum mismatch for {path.name}: expected {HILLSTROM_SHA256[:12]}…, "
            f"got {digest[:12]}…. Delete the file and download again."
        )


def load_hillstrom(data_dir: Path) -> pl.DataFrame:
    """Return the validated dataset with a stable ``customer_id`` and integer ``treatment``."""
    path = download_hillstrom(data_dir)
    df = pl.read_csv(path)
    validate_schema(df)
    return df.with_row_index("customer_id").with_columns(
        pl.col("segment")
        .replace_strict({arm: code for code, arm in enumerate(ARMS)}, return_dtype=pl.Int64)
        .alias("treatment")
    )


def validate_schema(df: pl.DataFrame) -> None:
    """Hard failures: wrong columns/types, nulls, or values outside their domain."""
    missing = set(EXPECTED_SCHEMA) - set(df.columns)
    if missing:
        raise DataValidationError(f"Missing columns: {sorted(missing)}")
    for col, dtype in EXPECTED_SCHEMA.items():
        if df.schema[col] != dtype:
            raise DataValidationError(f"Column {col!r} has dtype {df.schema[col]}, want {dtype}")
    nulls = {c: n for c, n in zip(df.columns, df.null_count().row(0), strict=True) if n}
    if nulls:
        raise DataValidationError(f"Null values found: {nulls}")

    rules: dict[str, pl.Expr] = {
        "recency in 1..12": pl.col("recency").is_between(1, 12),
        "history >= 0": pl.col("history") >= 0,
        "spend >= 0": pl.col("spend") >= 0,
        "binary flags": pl.all_horizontal(
            pl.col(c).is_in([0, 1]) for c in ("mens", "womens", "newbie", "visit", "conversion")
        ),
        "known zip_code": pl.col("zip_code").is_in(ZIP_CODES),
        "known channel": pl.col("channel").is_in(CHANNELS),
        "known segment": pl.col("segment").is_in(ARMS),
        "conversion implies visit": (pl.col("conversion") <= pl.col("visit")),
        "spend > 0 iff conversion": (pl.col("spend") > 0) == (pl.col("conversion") == 1),
    }
    violations = {
        name: int(df.select((~expr).sum()).item()) for name, expr in rules.items()
    }
    violations = {name: n for name, n in violations.items() if n}
    if violations:
        raise DataValidationError(f"Domain rule violations (rows): {violations}")


def run_data_contract(df: pl.DataFrame, *, srm_alpha: float = 0.001) -> DataContractReport:
    """Experiment-validity checks every growth team should run before trusting a test.

    * **Sample-ratio mismatch (SRM):** a chi-square test that arms received the
      intended 1/3 shares. A tiny p-value means broken randomisation or logging.
    * **Covariate balance:** standardised mean differences of pre-treatment covariates
      between each e-mail arm and control (|SMD| < 0.1 is the usual bar).
    """
    counts = df.group_by("treatment").len().sort("treatment")["len"].to_list()
    expected = np.full(len(ARMS), df.height / len(ARMS))
    srm_p = float(stats.chisquare(counts, expected).pvalue)

    smds: list[float] = []
    control = df.filter(pl.col("treatment") == 0)
    for arm in (1, 2):
        treated = df.filter(pl.col("treatment") == arm)
        for cov in BALANCE_COVARIATES:
            a = treated[cov].to_numpy().astype(float)
            b = control[cov].to_numpy().astype(float)
            pooled_sd = float(np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)) or 1.0
            smds.append(abs(a.mean() - b.mean()) / pooled_sd)
    max_smd = float(max(smds))

    report = DataContractReport(
        rows=df.height,
        arm_counts={ARM_KEYS[i]: int(c) for i, c in enumerate(counts)},
        srm_p_value=srm_p,
        max_abs_smd=max_smd,
        checks={
            "schema_and_domains": True,  # validate_schema() raises otherwise
            "no_sample_ratio_mismatch": srm_p > srm_alpha,
            "covariates_balanced": max_smd < 0.1,
        },
    )
    if not report.passed:
        raise DataValidationError(f"Data contract failed: {report}")
    return report

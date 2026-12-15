"""Model bundle persistence and champion/challenger governance.

A retrain only replaces the serving model if the challenger is not meaningfully
worse than the current champion on held-out Qini; otherwise the previous champion
stays live and the run is flagged for review. Every decision is appended to
``registry.json`` so the history is auditable.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib

from growthpilot.causal.learners import UpliftLearner
from growthpilot.causal.segments import PolicyTree

logger = logging.getLogger(__name__)

BUNDLE_NAME = "model.joblib"
REGISTRY_NAME = "registry.json"


@dataclass
class ModelBundle:
    """Everything the API needs to score a customer, versioned together."""

    learner: UpliftLearner
    policy_tree: PolicyTree
    feature_names: tuple[str, ...]
    metadata: dict[str, Any]

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / BUNDLE_NAME
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(directory: Path) -> ModelBundle:
        """Load a bundle. Only load bundles this project produced: joblib uses pickle."""
        bundle = joblib.load(directory / BUNDLE_NAME)
        if not isinstance(bundle, ModelBundle):
            raise TypeError(f"{directory / BUNDLE_NAME} is not a GrowthPilot model bundle")
        return bundle


def _read_registry(root: Path) -> dict[str, Any]:
    path = root / REGISTRY_NAME
    if path.exists():
        data: dict[str, Any] = json.loads(path.read_text())
        return data
    return {"champion": None, "history": []}


def promote_if_better(
    root: Path, *, run_id: str, challenger_metrics: dict[str, float], tolerance: float
) -> dict[str, Any]:
    """Champion/challenger gate on held-out Qini. Returns the decision record."""
    registry = _read_registry(root)
    champion = registry.get("champion")
    challenger_qini = challenger_metrics["test_qini_mean"]
    if champion is None:
        promoted, reason = True, "No champion yet: first model is promoted."
    else:
        bar = champion["metrics"]["test_qini_mean"] * (1 - tolerance)
        promoted = challenger_qini >= bar
        reason = (
            f"Challenger Qini {challenger_qini:.4f} vs champion "
            f"{champion['metrics']['test_qini_mean']:.4f} (bar {bar:.4f})."
        )
    record = {
        "run_id": run_id,
        "decided_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "promoted": promoted,
        "reason": reason,
        "metrics": challenger_metrics,
        "previous_champion": champion["run_id"] if champion else None,
    }
    if promoted:
        registry["champion"] = {"run_id": run_id, "metrics": challenger_metrics}
    registry["history"] = [*registry.get("history", []), record][-50:]
    root.mkdir(parents=True, exist_ok=True)
    (root / REGISTRY_NAME).write_text(json.dumps(registry, indent=2))
    logger.info("Champion/challenger: %s", reason)
    return record


def champion_run_id(root: Path) -> str | None:
    champion = _read_registry(root).get("champion")
    return None if champion is None else str(champion["run_id"])

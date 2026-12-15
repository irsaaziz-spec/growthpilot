"""Decision API contract, using a small model trained on synthetic data."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from growthpilot.api.app import create_app
from growthpilot.causal.learners import make_learner
from growthpilot.causal.segments import PolicyTree, cross_fitted_dr_scores
from growthpilot.config import Settings
from growthpilot.data.features import FEATURE_NAMES, CausalData
from growthpilot.registry import ModelBundle
from tests.conftest import FAST_EFFECT_PARAMS, FAST_OUTCOME_PARAMS

CUSTOMER = {
    "customer_id": "c-1",
    "recency": 2,
    "history": 310.5,
    "mens": 0,
    "womens": 1,
    "newbie": 0,
    "zip_code": "Urban",
    "channel": "Web",
}


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory: pytest.TempPathFactory, synthetic_data: CausalData) -> Path:
    root = tmp_path_factory.mktemp("artifacts")
    X, t, y = synthetic_data.X, synthetic_data.t, synthetic_data.y["visit"]
    learner = make_learner(
        "T-Learner", seed=0, outcome_params=FAST_OUTCOME_PARAMS, effect_params=FAST_EFFECT_PARAMS
    ).fit(X, t, y)
    gamma = cross_fitted_dr_scores(X, t, y, n_folds=3, seed=0)
    tree = PolicyTree(max_depth=2, min_leaf_share=0.05, seed=0).fit(
        X, learner.predict_effects(X), gamma, baseline=gamma[:, 0]
    )
    ModelBundle(
        learner=learner,
        policy_tree=tree,
        feature_names=FEATURE_NAMES,
        metadata={"run_id": "test-run", "learner": "T-Learner", "break_even_uplift": 0.04},
    ).save(root / "serving")
    latest = root / "latest"
    latest.mkdir()
    results: dict[str, Any] = {
        "meta": {"run_id": "test-run"},
        "ai": {
            "mode": "offline",
            "brief": {"headline": "h"},
            "grounding": {"passed": True},
            "campaigns": [{"segment_code": "Segment A"}],
        },
    }
    (latest / "results.json").write_text(json.dumps(results))
    return root


@pytest.fixture
def client(artifacts: Path) -> TestClient:
    return TestClient(create_app(Settings(artifacts_dir=artifacts)))


def test_health_reports_the_loaded_model(client: TestClient) -> None:
    with client:
        body = client.get("/health").json()
    assert body["model_loaded"]
    assert body["model_run_id"] == "test-run"


def test_decide_returns_an_explained_decision(client: TestClient) -> None:
    with client:
        response = client.post("/v1/decide", json=CUSTOMER)
    assert response.status_code == 200
    body = response.json()
    assert body["customer_id"] == "c-1"
    assert body["action"] in {"mens_email", "womens_email", "no_email"}
    assert set(body["individual_uplift"]) == {"mens_email", "womens_email"}
    lift = body["segment_visit_lift"]
    assert lift["ci_low"] <= lift["value"] <= lift["ci_high"]
    assert body["segment"] in body["reason"]
    assert "break-even" in body["reason"]


def test_batch_decisions_and_counts(client: TestClient) -> None:
    men_only = {**CUSTOMER, "mens": 1, "womens": 0, "customer_id": "c-2"}
    with client:
        response = client.post("/v1/decide/batch", json={"customers": [CUSTOMER, men_only]})
    body = response.json()
    assert [d["customer_id"] for d in body["decisions"]] == ["c-1", "c-2"]
    assert sum(body["action_counts"].values()) == 2
    # The synthetic women's e-mail does nothing for men's-only buyers.
    assert body["decisions"][1]["action"] != "womens_email"


@pytest.mark.parametrize(
    "patch",
    [{"recency": 0}, {"history": -1}, {"mens": 2}, {"zip_code": "Mars"}, {"channel": None}],
)
def test_invalid_customers_are_rejected(client: TestClient, patch: dict[str, Any]) -> None:
    with client:
        assert client.post("/v1/decide", json={**CUSTOMER, **patch}).status_code == 422


def test_policy_campaigns_and_brief_endpoints(client: TestClient) -> None:
    with client:
        policy = client.get("/v1/policy").json()
        campaigns = client.get("/v1/campaigns").json()
        brief = client.get("/v1/brief").json()
    assert policy["segments"]
    assert all("rule" in s and "action" in s for s in policy["segments"])
    assert campaigns["campaigns"][0]["segment_code"] == "Segment A"
    assert brief["grounding"]["passed"]


def test_without_a_model_the_api_returns_503(tmp_path: Path) -> None:
    with TestClient(create_app(Settings(artifacts_dir=tmp_path))) as client:
        assert client.get("/health").json()["model_loaded"] is False
        assert client.post("/v1/decide", json=CUSTOMER).status_code == 503
        assert client.get("/v1/campaigns").status_code == 404


def test_model_promoted_after_startup_is_picked_up(artifacts: Path, tmp_path: Path) -> None:
    with TestClient(create_app(Settings(artifacts_dir=tmp_path))) as client:
        assert client.post("/v1/decide", json=CUSTOMER).status_code == 503
        shutil.copytree(artifacts / "serving", tmp_path / "serving")
        assert client.post("/v1/decide", json=CUSTOMER).status_code == 200

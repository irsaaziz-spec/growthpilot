"""Decision API: which e-mail (if any) each customer should get, and why.

Serves the promoted model bundle from ``artifacts/serving``. Every decision comes
with the customer's segment, the segment's honest effect estimate with its 95% CI,
the per-customer model estimate, and a plain-language reason.

Run with ``growthpilot serve`` (or ``uvicorn growthpilot.api.app:app``).
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from growthpilot import __version__
from growthpilot.config import Settings, get_settings
from growthpilot.data.features import features_from_records
from growthpilot.data.hillstrom import ARM_KEYS, ARM_LABELS
from growthpilot.registry import ModelBundle

Action = Literal["no_email", "mens_email", "womens_email"]
ACTION_LABEL: dict[str, str] = {
    ("no_email" if key == "control" else key): label
    for key, label in zip(ARM_KEYS, ARM_LABELS, strict=True)
}


class Customer(BaseModel):
    """The seven attributes the model uses; outcomes and past treatment are not needed."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "customer_id": "c-1024",
                    "recency": 2,
                    "history": 310.5,
                    "mens": 1,
                    "womens": 1,
                    "newbie": 0,
                    "zip_code": "Urban",
                    "channel": "Web",
                }
            ]
        }
    )

    customer_id: str | None = Field(None, max_length=128, description="Echoed back unchanged")
    recency: int = Field(ge=1, le=12, description="Months since the last purchase")
    history: float = Field(ge=0, le=100_000, description="Spend in the past 12 months, USD")
    mens: Literal[0, 1] = Field(description="Bought men's merchandise in the past year")
    womens: Literal[0, 1] = Field(description="Bought women's merchandise in the past year")
    newbie: Literal[0, 1] = Field(description="Became a customer in the past 12 months")
    zip_code: Literal["Urban", "Suburban", "Rural"]
    channel: Literal["Phone", "Web", "Multichannel"]


class Effect(BaseModel):
    value: float
    ci_low: float
    ci_high: float


class Decision(BaseModel):
    customer_id: str | None
    action: Action
    action_label: str
    segment: str
    segment_rule: str
    segment_rank: int
    segment_visit_lift: Effect = Field(
        description="Honest visit-rate lift of the recommended campaign for this segment"
    )
    individual_uplift: dict[str, float] = Field(
        description="Champion model's per-customer visit-rate lift for each campaign"
    )
    break_even_uplift: float
    reason: str


class BatchRequest(BaseModel):
    customers: list[Customer] = Field(min_length=1, max_length=10_000)


class BatchResponse(BaseModel):
    model_run_id: str
    decisions: list[Decision]
    action_counts: dict[str, int]


class ModelStore:
    """Loads the serving bundle once; ``None`` until a model has been promoted."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.bundle: ModelBundle | None = None

    def load(self) -> ModelBundle | None:
        if (self.directory / "model.joblib").exists():
            self.bundle = ModelBundle.load(self.directory)
        return self.bundle


def _latest_results(settings: Settings) -> dict[str, Any]:
    path = settings.artifacts_dir / "latest" / "results.json"
    if not path.exists():
        raise HTTPException(404, "No pipeline run found. Run `growthpilot run` first.")
    data: dict[str, Any] = json.loads(path.read_text())
    return data


def decide(bundle: ModelBundle, customers: list[Customer]) -> list[Decision]:
    """Score customers with the segment policy and the profit break-even rule."""
    X = features_from_records([c.model_dump() for c in customers])
    effects = bundle.learner.predict_effects(X)
    segments = bundle.policy_tree.segment_of(X)
    break_even = float(bundle.metadata["break_even_uplift"])
    decisions: list[Decision] = []
    for customer, seg, eff in zip(customers, segments, effects, strict=True):
        best = ARM_KEYS[seg.best_arm]
        est = seg.uplift[best]
        send = seg.priority > break_even
        action: Action = best if send else "no_email"  # type: ignore[assignment]
        verdict = "above" if send else "below"
        reason = (
            f"{seg.code} ({seg.rule}): the {ACTION_LABEL[best].lower()} lifts visits by "
            f"{est.value * 100:.1f} pp (95% CI {est.ci_low * 100:.1f} to "
            f"{est.ci_high * 100:.1f}), {verdict} the {break_even * 100:.1f} pp break-even."
        )
        decisions.append(
            Decision(
                customer_id=customer.customer_id,
                action=action,
                action_label=ACTION_LABEL[action],
                segment=seg.code,
                segment_rule=seg.rule,
                segment_rank=seg.rank,
                segment_visit_lift=Effect(**est.as_dict()),
                individual_uplift={
                    ARM_KEYS[a + 1]: round(float(eff[a]), 5) for a in range(len(eff))
                },
                break_even_uplift=break_even,
                reason=reason,
            )
        )
    return decisions


def get_bundle(request: Request) -> ModelBundle:
    store: ModelStore = request.app.state.store
    bundle = store.bundle or store.load()
    if bundle is None:
        raise HTTPException(503, "No promoted model yet. Run `growthpilot run` first.")
    return bundle


BundleDep = Annotated[ModelBundle, Depends(get_bundle)]


def create_app(settings: Settings | None = None) -> FastAPI:
    s = settings or get_settings()
    store = ModelStore(s.artifacts_dir / "serving")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        store.load()
        yield

    app = FastAPI(
        title="GrowthPilot decision API",
        version=__version__,
        description=(
            "Causal targeting decisions: which campaign each customer should receive, "
            "with honest segment-level effect estimates and a plain-language reason."
        ),
        lifespan=lifespan,
    )
    app.state.store = store

    @app.get("/health")
    def health(request: Request) -> dict[str, Any]:
        bundle = request.app.state.store.bundle
        return {
            "status": "ok",
            "version": __version__,
            "model_loaded": bundle is not None,
            "model_run_id": bundle.metadata["run_id"] if bundle else None,
            "learner": bundle.metadata["learner"] if bundle else None,
        }

    @app.post("/v1/decide", response_model=Decision)
    def decide_one(customer: Customer, bundle: BundleDep) -> Decision:
        """Decide for one customer."""
        return decide(bundle, [customer])[0]

    @app.post("/v1/decide/batch", response_model=BatchResponse)
    def decide_batch(payload: BatchRequest, bundle: BundleDep) -> BatchResponse:
        """Decide for up to 10,000 customers at once."""
        decisions = decide(bundle, payload.customers)
        return BatchResponse(
            model_run_id=str(bundle.metadata["run_id"]),
            decisions=decisions,
            action_counts=dict(Counter(d.action for d in decisions)),
        )

    @app.get("/v1/policy")
    def policy(bundle: BundleDep) -> dict[str, Any]:
        """The targeting rulebook: every segment, its rule and its honest effects."""
        break_even = float(bundle.metadata["break_even_uplift"])
        return {
            "model": bundle.metadata,
            "break_even_uplift": break_even,
            "segments": [
                {
                    **seg.as_dict(),
                    "action": ARM_KEYS[seg.best_arm] if seg.priority > break_even else "no_email",
                }
                for seg in bundle.policy_tree.segments_
            ],
        }

    @app.get("/v1/campaigns")
    def campaigns() -> dict[str, Any]:
        """The latest run's e-mail copy for every segment (Claude or offline writer)."""
        results = _latest_results(s)
        return {
            "run_id": results["meta"]["run_id"],
            "mode": results["ai"]["mode"],
            "campaigns": results["ai"]["campaigns"],
        }

    @app.get("/v1/brief")
    def brief() -> dict[str, Any]:
        """The latest growth brief with its numeric-grounding report."""
        results = _latest_results(s)
        return {
            "run_id": results["meta"]["run_id"],
            "mode": results["ai"]["mode"],
            "brief": results["ai"]["brief"],
            "grounding": results["ai"]["grounding"],
        }

    return app


app = create_app()

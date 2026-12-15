"""Runtime configuration, overridable through ``GROWTHPILOT_*`` environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMMode = Literal["auto", "claude", "offline"]
Effort = Literal["low", "medium", "high", "xhigh", "max"]


class Settings(BaseSettings):
    """All knobs in one place. Defaults reproduce the published results."""

    model_config = SettingsConfigDict(env_prefix="GROWTHPILOT_", env_file=".env", extra="ignore")

    # Paths
    data_dir: Path = Path("data")
    artifacts_dir: Path = Path("artifacts")
    dashboard_data_dir: Path = Path("dashboard/public/data")
    docs_images_dir: Path = Path("docs/images")
    reports_dir: Path = Path("reports")

    # Experiment design
    seed: int = 42
    test_size: float = Field(0.30, gt=0.0, lt=1.0)
    validation_size: float = Field(0.25, gt=0.0, lt=1.0)
    bootstrap_samples: int = Field(2000, ge=100)
    primary_outcome: Literal["visit", "conversion", "spend"] = "visit"

    # Unit economics. Value of a visit = gross margin x measured revenue per visit.
    gross_margin: float = Field(0.35, gt=0.0, le=1.0)
    cost_per_email: float = Field(
        0.10, ge=0.0, description="All-in USD cost per e-mail (delivery, creative, list fatigue)"
    )

    # Online learning (bandit) settings
    bandit_replays: int = Field(20, ge=1)

    # Model governance
    promotion_tolerance: float = Field(
        0.02, ge=0.0, description="Challenger may be at most this much worse (relative) on Qini"
    )
    drift_psi_threshold: float = 0.20

    # Claude
    # Free by default: Claude (a paid API) runs only when asked for ("claude" or "auto").
    llm_mode: LLMMode = "offline"
    claude_model: str = "claude-opus-5-5"
    claude_effort: Effort = "medium"
    claude_max_tokens: int = 16000
    agent_max_turns: int = Field(10, ge=1, le=30)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()

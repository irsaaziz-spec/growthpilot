"""Structured outputs: the exact shapes Claude must return (validated by the SDK)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class KeyMetric(BaseModel):
    label: str = Field(description="Short metric name, e.g. 'Men's e-mail visit lift'")
    value: str = Field(description="The value exactly as given in the fact sheet, with units")
    context: str = Field(description="One sentence: why it matters / how sure we are")


class Recommendation(BaseModel):
    title: str
    action: str = Field(description="What to do this week, concretely (segments, campaigns)")
    rationale: str = Field(description="The evidence from the fact sheet")
    expected_impact: str = Field(description="Quantified with fact-sheet numbers, incl. CI")
    confidence: Literal["high", "medium", "low"]


class ExperimentIdea(BaseModel):
    hypothesis: str
    design: str = Field(description="Arms, audience, randomisation unit, duration")
    success_metric: str


class GrowthBrief(BaseModel):
    headline: str = Field(description="One-line takeaway for the CMO")
    summary: str = Field(description="3-4 sentence executive summary")
    key_metrics: list[KeyMetric] = Field(description="4-6 metrics")
    recommendations: list[Recommendation] = Field(description="3-4 recommendations")
    risks: list[str] = Field(description="2-4 caveats or risks, plainly stated")
    next_experiments: list[ExperimentIdea] = Field(description="2-3 experiments")


class SubjectVariant(BaseModel):
    subject: str = Field(description="At most 60 characters")
    preheader: str = Field(description="At most 90 characters")
    angle: Literal["benefit", "curiosity", "relevance"]


class CampaignCopy(BaseModel):
    persona: str = Field(description="2-4 word human name for the segment")
    strategy: str = Field(description="One sentence: the creative angle and why it fits")
    variants: list[SubjectVariant] = Field(description="Exactly 3 variants for an A/B/n test")
    body: str = Field(description="60-120 words, plain text, no offers or prices")
    cta: str = Field(description="At most 4 words")


class AgentToolCall(BaseModel):
    tool: str
    input: dict[str, object]
    ok: bool
    preview: str


class AgentAnswer(BaseModel):
    question: str
    answer: str
    tool_calls: list[AgentToolCall]
    turns: int
    model: str

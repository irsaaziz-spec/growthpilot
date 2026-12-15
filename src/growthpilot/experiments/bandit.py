"""Always-on experimentation: contextual Thompson sampling, evaluated by *replay*.

A batch uplift model needs a big randomised test first. A bandit learns while it
operates: each decision samples a plausible effect for every campaign from its
posterior, picks the best net of contact cost, and updates on the outcome.

We evaluate it offline without a simulator using the replay method (Li et al.,
WSDM 2011). Because the logged campaigns were assigned uniformly at random, walking
through the log and keeping only the events where the bandit's choice matches the
logged arm yields an unbiased estimate of the bandit's online reward.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from growthpilot.data.features import FloatArray, IntArray


class OnlinePolicy(Protocol):
    name: str

    def choose(self, context: int, rng: np.random.Generator) -> int: ...

    def update(self, context: int, arm: int, reward: float) -> None: ...


@dataclass
class ThompsonSampler:
    """Beta-Bernoulli Thompson sampling per context; reward = visit − cost·[e-mailed]."""

    n_contexts: int
    n_arms: int
    contact_cost: float
    name: str = "Contextual Thompson sampling"
    alpha: FloatArray = field(init=False)
    beta: FloatArray = field(init=False)

    def __post_init__(self) -> None:
        self.alpha = np.ones((self.n_contexts, self.n_arms))
        self.beta = np.ones((self.n_contexts, self.n_arms))
        self._cost = np.r_[0.0, np.full(self.n_arms - 1, self.contact_cost)]

    def choose(self, context: int, rng: np.random.Generator) -> int:
        sampled = rng.beta(self.alpha[context], self.beta[context])
        return int(np.argmax(sampled - self._cost))

    def update(self, context: int, arm: int, reward: float) -> None:
        # `reward` here is the raw binary outcome (visit); cost is a known constant.
        self.alpha[context, arm] += reward
        self.beta[context, arm] += 1.0 - reward

    def posterior_means(self) -> FloatArray:
        return self.alpha / (self.alpha + self.beta)


@dataclass
class FixedPolicy:
    """Static lookup ``context -> arm`` (e.g. the offline policy tree, or one campaign)."""

    arms_by_context: IntArray
    name: str = "Fixed policy"

    def choose(self, context: int, rng: np.random.Generator) -> int:
        return int(self.arms_by_context[context])

    def update(self, context: int, arm: int, reward: float) -> None:
        return None


@dataclass
class UniformRandom:
    n_arms: int
    name: str = "Uniform random (A/B/n)"

    def choose(self, context: int, rng: np.random.Generator) -> int:
        return int(rng.integers(self.n_arms))

    def update(self, context: int, arm: int, reward: float) -> None:
        return None


@dataclass
class ReplayResult:
    name: str
    checkpoints: list[int]
    mean_reward: list[float]
    band_low: list[float]
    band_high: list[float]
    final: float
    final_low: float
    final_high: float
    accepted: float
    arm_share: list[float]

    def as_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def replay(
    make_policy: Callable[[], OnlinePolicy],
    contexts: IntArray,
    logged_arms: IntArray,
    outcomes: FloatArray,
    *,
    contact_cost: float,
    n_replays: int = 20,
    n_checkpoints: int = 40,
    seed: int = 0,
) -> ReplayResult:
    """Unbiased replay evaluation repeated over random orderings of the log."""
    n = len(outcomes)
    n_arms = int(np.max(logged_arms)) + 1
    max_accept = int(0.95 * n / n_arms)  # every replay reaches this many matches
    checkpoints = np.unique(np.geomspace(50, max_accept, n_checkpoints).astype(int))
    curves = np.full((n_replays, len(checkpoints)), np.nan)
    finals, accepted, shares = [], [], np.zeros(n_arms)
    name = make_policy().name
    for r in range(n_replays):
        rng = np.random.default_rng(seed + r)
        policy = make_policy()
        order = rng.permutation(n)
        rewards: list[float] = []
        cp = 0
        for i in order:
            ctx, logged = int(contexts[i]), int(logged_arms[i])
            arm = policy.choose(ctx, rng)
            if arm != logged:
                continue  # replay: only matching events are observed
            visit = float(outcomes[i])
            policy.update(ctx, arm, visit)
            rewards.append(visit - contact_cost * (arm > 0))
            shares[arm] += 1
            if cp < len(checkpoints) and len(rewards) == checkpoints[cp]:
                curves[r, cp] = np.mean(rewards)
                cp += 1
        finals.append(float(np.mean(rewards)))
        accepted.append(len(rewards))
    mean_curve = np.nanmean(curves, axis=0)
    low, high = np.nanpercentile(curves, [10, 90], axis=0)
    f = np.array(finals)
    return ReplayResult(
        name=name,
        checkpoints=checkpoints.tolist(),
        mean_reward=mean_curve.tolist(),
        band_low=low.tolist(),
        band_high=high.tolist(),
        final=float(f.mean()),
        final_low=float(np.percentile(f, 5)),
        final_high=float(np.percentile(f, 95)),
        accepted=float(np.mean(accepted)),
        arm_share=(shares / shares.sum()).tolist(),
    )


def context_ids(
    purchase_profile: list[str], recency_bucket: list[str]
) -> tuple[IntArray, list[str]]:
    """Map (purchase profile × recency bucket) to dense integer contexts."""
    labels = [f"{p} | {r}" for p, r in zip(purchase_profile, recency_bucket, strict=True)]
    names = sorted(set(labels))
    index = {name: i for i, name in enumerate(names)}
    return np.array([index[s] for s in labels], dtype=np.int64), names

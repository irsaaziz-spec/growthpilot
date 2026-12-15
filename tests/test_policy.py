"""Budget allocation and the honest policy tree."""

from __future__ import annotations

import numpy as np
import pytest

from growthpilot.causal.learners import TLearner
from growthpilot.causal.policy import Strategy, budget_actions, random_strategy, response_strategy
from growthpilot.causal.segments import (
    Condition,
    PolicyTree,
    cross_fitted_dr_scores,
    describe_conditions,
)
from growthpilot.data.features import CausalData
from tests.conftest import FAST_OUTCOME_PARAMS, true_visit_effects


def _strategy(priority: list[float], best: list[int]) -> Strategy:
    return Strategy("s", "S", "", np.array(priority), np.array(best, dtype=np.int64))


def test_budget_actions_contacts_the_top_share_with_their_best_arm() -> None:
    st = _strategy([0.1, 0.9, 0.5, 0.3], [1, 2, 1, 2])
    np.testing.assert_array_equal(budget_actions(st, 0.0), [0, 0, 0, 0])
    np.testing.assert_array_equal(budget_actions(st, 0.5), [0, 2, 1, 0])
    np.testing.assert_array_equal(budget_actions(st, 1.0), [1, 2, 1, 2])
    with pytest.raises(ValueError, match="budget"):
        budget_actions(st, 1.5)


def test_response_and_random_strategies() -> None:
    mu = np.array([[0.1, 0.3, 0.2], [0.5, 0.4, 0.6]])
    resp = response_strategy(mu)
    np.testing.assert_allclose(resp.priority, [0.3, 0.6])
    np.testing.assert_array_equal(resp.best_arm, [1, 2])
    rnd = random_strategy(100, 1, seed=0)
    assert set(rnd.best_arm.tolist()) == {1}
    assert len(np.unique(rnd.priority)) == 100


def test_cross_fitted_scores_are_unbiased_by_group(synthetic_data: CausalData) -> None:
    gamma = cross_fitted_dr_scores(
        synthetic_data.X, synthetic_data.t, synthetic_data.y["visit"], n_folds=3, seed=0
    )
    womens = synthetic_data.frame["womens"].to_numpy() == 1
    lift_w = (gamma[womens, 2] - gamma[womens, 0]).mean()
    lift_m = (gamma[~womens, 2] - gamma[~womens, 0]).mean()
    assert lift_w == pytest.approx(0.12, abs=0.035)
    assert lift_m == pytest.approx(0.0, abs=0.035)


def test_policy_tree_segments_partition_customers_and_route_correctly(
    synthetic_data: CausalData,
) -> None:
    X, t, y = synthetic_data.X, synthetic_data.t, synthetic_data.y["visit"]
    gamma = cross_fitted_dr_scores(X, t, y, n_folds=3, seed=0)
    effects = true_visit_effects(synthetic_data.frame)
    tree = PolicyTree(max_depth=2, min_leaf_share=0.05, seed=0).fit(
        X, effects, gamma, baseline=gamma[:, 0]
    )
    segments = tree.segment_of(X)
    assert sum(s.size for s in tree.segments_) == len(synthetic_data)
    assert [s.rank for s in tree.segments_] == list(range(1, len(tree.segments_) + 1))
    priorities = [s.priority for s in tree.segments_]
    assert priorities == sorted(priorities, reverse=True)
    womens = synthetic_data.frame["womens"].to_numpy() == 1
    # Men's-only buyers should be routed to the men's e-mail (the women's one does nothing).
    routed = np.array([s.best_arm for s in segments])
    assert (routed[~womens] == 1).mean() > 0.9
    strategy = tree.strategy(X, effects)
    assert strategy.priority.shape == (len(synthetic_data),)
    for seg in tree.segments_:
        est = seg.uplift["womens_email"]
        assert est.ci_low <= est.value <= est.ci_high
        assert seg.as_dict()["rule"]


def test_describe_conditions_reads_like_a_rule() -> None:
    conds = [
        Condition("womens", ">", 0.5),
        Condition("mens", ">", 0.5),
        Condition("recency", "<=", 4.5),
        Condition("history", ">", 244.2),
    ]
    assert describe_conditions(conds) == (
        "buys both lines, last purchase ≤4 months ago, 12-month spend >$244"
    )
    assert describe_conditions([]) == "all customers"
    assert "5-8 months" in describe_conditions(
        [Condition("recency", ">", 4.5), Condition("recency", "<=", 8.5)]
    )


def test_tlearner_outcomes_have_one_column_per_arm(synthetic_data: CausalData) -> None:
    mu = (
        TLearner(seed=0, outcome_params=FAST_OUTCOME_PARAMS)
        .fit(synthetic_data.X, synthetic_data.t, synthetic_data.y["visit"])
        .predict_outcomes(synthetic_data.X[:10])
    )
    assert mu.shape == (10, 3)
    assert ((mu >= 0) & (mu <= 1)).all()

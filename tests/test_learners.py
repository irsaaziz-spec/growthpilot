"""Every meta-learner recovers known heterogeneous effects on synthetic data."""

from __future__ import annotations

import numpy as np
import pytest

from growthpilot.causal.learners import LEARNERS, DRLearner, make_learner
from growthpilot.data.features import CausalData
from tests.conftest import FAST_EFFECT_PARAMS, FAST_OUTCOME_PARAMS, true_visit_effects


@pytest.mark.parametrize("name", sorted(LEARNERS))
def test_learner_recovers_who_responds_to_the_womens_email(
    name: str, synthetic_data: CausalData
) -> None:
    learner = make_learner(
        name, seed=0, outcome_params=FAST_OUTCOME_PARAMS, effect_params=FAST_EFFECT_PARAMS
    )
    effects = learner.fit(
        synthetic_data.X, synthetic_data.t, synthetic_data.y["visit"]
    ).predict_effects(synthetic_data.X)
    assert effects.shape == (len(synthetic_data), 2)
    truth = true_visit_effects(synthetic_data.frame)
    womens = synthetic_data.frame["womens"].to_numpy() == 1
    # The women's e-mail works only for women's-line buyers: the model must see that.
    assert effects[womens, 1].mean() - effects[~womens, 1].mean() > 0.05
    assert np.corrcoef(effects[:, 1], truth[:, 1])[0, 1] > 0.5
    # The men's e-mail works for everyone (+8 pp on average).
    assert effects[:, 0].mean() == pytest.approx(0.08, abs=0.04)


def test_unknown_learner_name_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown learner"):
        make_learner("Z-Learner")


def test_missing_arm_is_rejected(synthetic_data: CausalData) -> None:
    keep = synthetic_data.t != 2
    with pytest.raises(ValueError, match="Every arm"):
        DRLearner(seed=0).fit(
            synthetic_data.X[keep], synthetic_data.t[keep], synthetic_data.y["visit"][keep]
        )


def test_dr_learner_explanations_sum_to_prediction(synthetic_data: CausalData) -> None:
    learner = DRLearner(
        seed=0, n_folds=3, outcome_params=FAST_OUTCOME_PARAMS, effect_params=FAST_EFFECT_PARAMS
    ).fit(synthetic_data.X, synthetic_data.t, synthetic_data.y["visit"])
    contrib = learner.explain(synthetic_data.X[:50], arm=2)
    assert contrib.shape == (50, synthetic_data.X.shape[1] + 1)
    np.testing.assert_allclose(
        contrib.sum(axis=1), learner.predict_effects(synthetic_data.X[:50])[:, 1], atol=1e-6
    )

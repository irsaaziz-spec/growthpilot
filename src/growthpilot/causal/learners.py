r"""Multi-treatment uplift (CATE) meta-learners on top of LightGBM.

Every learner estimates, for each customer :math:`x` and each campaign
:math:`k \in \{1..K\}`, the *conditional average treatment effect*

.. math:: \tau_k(x) = \mathbb{E}[Y(k) - Y(0) \mid X = x]

i.e. how much more likely this customer is to visit *because* they got campaign
:math:`k` instead of nothing. That is the quantity a growth team should rank on;
predicting :math:`\mathbb{E}[Y \mid X, T=k]` (a classic "response model") ranks
people who would have converted anyway.

Implemented learners (Künzel et al., 2019; Kennedy, 2023):

* :class:`SLearner`  – one model with the treatment as a feature.
* :class:`TLearner`  – one outcome model per arm, effect = difference.
* :class:`XLearner`  – imputes individual effects, then regresses them.
* :class:`DRLearner` – cross-fitted doubly-robust pseudo-outcomes, then regression.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Literal, Self

import numpy as np
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.model_selection import StratifiedKFold

from growthpilot.data.features import FloatArray, IntArray

OutcomeKind = Literal["binary", "continuous"]

OUTCOME_PARAMS: dict[str, Any] = {
    "n_estimators": 300,
    "learning_rate": 0.03,
    "num_leaves": 15,
    "min_child_samples": 200,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.9,
    "reg_lambda": 5.0,
}
# Selected on a validation split (never the test set): the effect signal on Hillstrom
# is real but low-dimensional and noisy, so very coarse trees generalise best.
EFFECT_PARAMS: dict[str, Any] = {
    "n_estimators": 100,
    "learning_rate": 0.03,
    "num_leaves": 3,
    "min_child_samples": 3000,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.9,
    "reg_lambda": 10.0,
}
_COMMON: dict[str, Any] = {"verbose": -1, "deterministic": True, "force_row_wise": True}


def _outcome_model(
    kind: OutcomeKind, seed: int, overrides: dict[str, Any] | None = None
) -> LGBMClassifier | LGBMRegressor:
    params = {**OUTCOME_PARAMS, **_COMMON, "random_state": seed, **(overrides or {})}
    return LGBMClassifier(**params) if kind == "binary" else LGBMRegressor(**params)


def _effect_model(seed: int, overrides: dict[str, Any] | None = None) -> LGBMRegressor:
    return LGBMRegressor(**{**EFFECT_PARAMS, **_COMMON, "random_state": seed, **(overrides or {})})


def _predict_outcome(model: LGBMClassifier | LGBMRegressor, X: FloatArray) -> FloatArray:
    if isinstance(model, LGBMClassifier):
        return np.asarray(model.predict_proba(X), dtype=np.float64)[:, 1]
    return np.asarray(model.predict(X), dtype=np.float64)


class UpliftLearner(ABC):
    """Common interface: ``fit(X, t, y)`` then ``predict_effects(X) -> (n, K)``."""

    name: str = "base"
    description: str = ""

    def __init__(
        self,
        *,
        outcome: OutcomeKind = "binary",
        n_arms: int = 3,
        seed: int = 42,
        outcome_params: dict[str, Any] | None = None,
        effect_params: dict[str, Any] | None = None,
    ):
        self.outcome: OutcomeKind = outcome
        self.n_arms = n_arms
        self.seed = seed
        self.outcome_params = outcome_params or {}
        self.effect_params = effect_params or {}
        self.is_fitted = False

    def _tlearner(self) -> TLearner:
        return TLearner(
            outcome=self.outcome,
            n_arms=self.n_arms,
            seed=self.seed,
            outcome_params=self.outcome_params,
        )

    @abstractmethod
    def fit(self, X: FloatArray, t: IntArray, y: FloatArray) -> Self: ...

    @abstractmethod
    def predict_effects(self, X: FloatArray) -> FloatArray:
        """Estimated effect of each campaign vs. control, shape ``(n, n_arms - 1)``."""

    def explain(self, X: FloatArray, arm: int) -> FloatArray | None:
        """Per-feature contributions to ``τ_arm(x)`` (SHAP values), if supported."""
        return None

    def _check(self, t: IntArray) -> None:
        present = np.unique(t)
        if not np.array_equal(present, np.arange(self.n_arms)):
            raise ValueError(f"Every arm must be observed; got arms {present.tolist()}")


class TLearner(UpliftLearner):
    """Separate outcome model per arm; also exposes ``predict_outcomes`` (μ_k(x))."""

    name = "T-Learner"
    description = "One LightGBM outcome model per arm; effect = μ_k(x) − μ_0(x)."

    def fit(self, X: FloatArray, t: IntArray, y: FloatArray) -> Self:
        self._check(t)
        self.models_ = [
            _outcome_model(self.outcome, self.seed + k, self.outcome_params).fit(
                X[t == k], y[t == k]
            )
            for k in range(self.n_arms)
        ]
        self.is_fitted = True
        return self

    def predict_outcomes(self, X: FloatArray) -> FloatArray:
        """Predicted outcome under every arm, shape ``(n, n_arms)``."""
        return np.column_stack([_predict_outcome(m, X) for m in self.models_])

    def predict_effects(self, X: FloatArray) -> FloatArray:
        mu = self.predict_outcomes(X)
        return mu[:, 1:] - mu[:, [0]]


class SLearner(UpliftLearner):
    """A single model on ``[X, one_hot(T)]``."""

    name = "S-Learner"
    description = "Single LightGBM model with the campaign as a feature."

    def _augment(self, X: FloatArray, arm: int | IntArray) -> FloatArray:
        arms = np.full(X.shape[0], arm) if isinstance(arm, int) else arm
        one_hot = np.eye(self.n_arms)[arms][:, 1:]
        return np.hstack([X, one_hot])

    def fit(self, X: FloatArray, t: IntArray, y: FloatArray) -> Self:
        self._check(t)
        self.model_ = _outcome_model(self.outcome, self.seed, self.outcome_params).fit(
            self._augment(X, t), y
        )
        self.is_fitted = True
        return self

    def predict_effects(self, X: FloatArray) -> FloatArray:
        base = _predict_outcome(self.model_, self._augment(X, 0))
        return np.column_stack(
            [
                _predict_outcome(self.model_, self._augment(X, k)) - base
                for k in range(1, self.n_arms)
            ]
        )


class XLearner(UpliftLearner):
    """Künzel et al. (2019): impute individual effects, regress them, blend by propensity."""

    name = "X-Learner"
    description = "Imputed individual effects from cross-arm outcome models, then regression."

    def fit(self, X: FloatArray, t: IntArray, y: FloatArray) -> Self:
        self._check(t)
        base = self._tlearner().fit(X, t, y)
        mu = base.predict_outcomes(X)
        counts = np.bincount(t, minlength=self.n_arms).astype(np.float64)
        self.tau_treated_: list[LGBMRegressor] = []
        self.tau_control_: list[LGBMRegressor] = []
        self.g_: list[float] = []
        for k in range(1, self.n_arms):
            treated, control = t == k, t == 0
            d_treated = y[treated] - mu[treated, 0]  # observed Y(k) − imputed Y(0)
            d_control = mu[control, k] - y[control]  # imputed Y(k) − observed Y(0)
            self.tau_treated_.append(
                _effect_model(self.seed + k, self.effect_params).fit(X[treated], d_treated)
            )
            self.tau_control_.append(
                _effect_model(self.seed + 10 + k, self.effect_params).fit(X[control], d_control)
            )
            # Propensity of arm k within the {0, k} sub-experiment (constant in an RCT).
            self.g_.append(counts[k] / (counts[k] + counts[0]))
        self.is_fitted = True
        return self

    def predict_effects(self, X: FloatArray) -> FloatArray:
        cols = []
        for i, g in enumerate(self.g_):
            tau1 = np.asarray(self.tau_treated_[i].predict(X), dtype=np.float64)
            tau0 = np.asarray(self.tau_control_[i].predict(X), dtype=np.float64)
            cols.append(g * tau0 + (1.0 - g) * tau1)
        return np.column_stack(cols).astype(np.float64)


class DRLearner(UpliftLearner):
    r"""Doubly-robust learner (Kennedy, 2023) with K-fold cross-fitting.

    Pseudo-outcome for campaign *k* (unbiased for :math:`\tau_k(x)` given *x*):

    .. math::
        \phi_k = \hat\mu_k(X) - \hat\mu_0(X)
                 + \frac{\mathbb{1}[T=k]}{e_k}(Y - \hat\mu_k(X))
                 - \frac{\mathbb{1}[T=0]}{e_0}(Y - \hat\mu_0(X))

    In an RCT the propensities :math:`e_k` are known, so the estimator stays unbiased
    even if the outcome models are wrong; they only need to be good to cut variance.
    """

    name = "DR-Learner"
    description = "Cross-fitted doubly-robust pseudo-outcomes regressed on features."

    def __init__(self, *, n_folds: int = 5, **kwargs: Any):
        super().__init__(**kwargs)
        self.n_folds = n_folds

    def fit(self, X: FloatArray, t: IntArray, y: FloatArray) -> Self:
        self._check(t)
        n = X.shape[0]
        e = np.bincount(t, minlength=self.n_arms) / n
        mu = np.zeros((n, self.n_arms))
        folds = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=self.seed)
        for fit_idx, pred_idx in folds.split(X, t):
            fold_model = self._tlearner().fit(X[fit_idx], t[fit_idx], y[fit_idx])
            mu[pred_idx] = fold_model.predict_outcomes(X[pred_idx])

        self.final_: list[LGBMRegressor] = []
        for k in range(1, self.n_arms):
            phi = (
                mu[:, k]
                - mu[:, 0]
                + (t == k) / e[k] * (y - mu[:, k])
                - (t == 0) / e[0] * (y - mu[:, 0])
            )
            self.final_.append(_effect_model(self.seed + k, self.effect_params).fit(X, phi))
        self.is_fitted = True
        return self

    def predict_effects(self, X: FloatArray) -> FloatArray:
        return np.column_stack([m.predict(X) for m in self.final_]).astype(np.float64)

    def explain(self, X: FloatArray, arm: int) -> FloatArray:
        """Exact TreeSHAP contributions for ``τ_arm``; last column is the base value."""
        if not 1 <= arm < self.n_arms:
            raise ValueError(f"arm must be in 1..{self.n_arms - 1}")
        return np.asarray(self.final_[arm - 1].predict(X, pred_contrib=True), dtype=np.float64)


LEARNERS: dict[str, type[UpliftLearner]] = {
    cls.name: cls for cls in (SLearner, TLearner, XLearner, DRLearner)
}


def make_learner(name: str, **kwargs: Any) -> UpliftLearner:
    try:
        return LEARNERS[name](**kwargs)
    except KeyError as exc:
        raise ValueError(f"Unknown learner {name!r}; choose from {sorted(LEARNERS)}") from exc

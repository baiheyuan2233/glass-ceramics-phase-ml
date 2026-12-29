"""Reusable multi-label RF wrappers, calibration, resampling, and threshold helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler, SMOTE
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.multioutput import ClassifierChain

from src.config import RANDOM_SEED
from src.data_utils import SafeBinaryEstimator, get_multilabel_cv
from src.metrics import extract_positive_probs


class WithinCVImportanceSelector(BaseEstimator, TransformerMixin):
    """Select top-k features using a fast RF importance fit strictly inside training folds."""

    def __init__(self, top_k: int = 45, random_state: int = RANDOM_SEED) -> None:
        self.top_k = top_k
        self.random_state = random_state

    def fit(self, X: pd.DataFrame | np.ndarray, y: pd.DataFrame | np.ndarray) -> "WithinCVImportanceSelector":
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=int)
        n_features = X_arr.shape[1]
        k = min(self.top_k, n_features)

        rf = RandomForestClassifier(
            n_estimators=100, random_state=self.random_state, n_jobs=-1
        )
        rf.fit(X_arr, y_arr)
        importances = rf.feature_importances_
        top_idx = np.argsort(importances)[::-1][:k]
        self.selected_indices_ = np.sort(top_idx)
        if isinstance(X, pd.DataFrame):
            self.selected_columns_ = list(X.columns[self.selected_indices_])
        else:
            self.selected_columns_ = None
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame | np.ndarray:
        if isinstance(X, pd.DataFrame) and self.selected_columns_ is not None:
            return X[self.selected_columns_].copy()
        return np.asarray(X, dtype=float)[:, self.selected_indices_]


class EnsembleClassifierChains(ClassifierMixin, BaseEstimator):
    """Ensemble of Classifier Chains (ECC) averaging probabilities across chain orders."""

    def __init__(
        self,
        base_estimator: BaseEstimator,
        n_chains: int = 10,
        random_state: int = RANDOM_SEED,
        threshold: float = 0.5,
    ) -> None:
        self.base_estimator = base_estimator
        self.n_chains = n_chains
        self.random_state = random_state
        self.threshold = threshold

    def fit(self, X: Any, y: Any) -> "EnsembleClassifierChains":
        from joblib import Parallel, delayed

        y_arr = np.asarray(y, dtype=int)
        self.n_targets_ = y_arr.shape[1]

        def _fit_one(seed_offset: int) -> ClassifierChain:
            chain = ClassifierChain(
                estimator=clone(self.base_estimator),
                order="random",
                random_state=self.random_state + seed_offset,
            )
            chain.fit(X, y_arr)
            return chain

        self.chains_ = Parallel(n_jobs=-1)(
            delayed(_fit_one)(i) for i in range(self.n_chains)
        )
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        probs = [np.asarray(chain.predict_proba(X), dtype=float) for chain in self.chains_]
        return np.mean(probs, axis=0)

    def predict(self, X: Any) -> np.ndarray:
        probs = self.predict_proba(X)
        return (probs >= self.threshold).astype(int)


class WithinFoldCalibratedBinaryEstimator(ClassifierMixin, BaseEstimator):
    """Calibrated binary wrapper falling back safely when positives < min_pos_for_cal."""

    def __init__(
        self,
        estimator: BaseEstimator,
        method: str = "sigmoid",
        cv: int = 3,
        min_pos_for_cal: int = 5,
    ) -> None:
        self.estimator = estimator
        self.method = method
        self.cv = cv
        self.min_pos_for_cal = min_pos_for_cal

    def fit(self, X: Any, y: Any) -> "WithinFoldCalibratedBinaryEstimator":
        y_arr = np.asarray(y).ravel().astype(int)
        self.classes_ = np.array([0, 1], dtype=int)
        n_pos = int((y_arr == 1).sum())
        n_neg = int((y_arr == 0).sum())

        if n_pos == 0 or n_neg == 0:
            self._mode = "constant"
            self._constant_class = 1 if n_pos > 0 else 0
            self.fitted_estimator_ = None
        elif n_pos < self.min_pos_for_cal or n_neg < self.min_pos_for_cal:
            self._mode = "uncalibrated"
            est = SafeBinaryEstimator(clone(self.estimator))
            est.fit(X, y_arr)
            self.fitted_estimator_ = est
        else:
            self._mode = "calibrated"
            n_cv = min(self.cv, n_pos, n_neg)
            cal = CalibratedClassifierCV(
                estimator=clone(self.estimator),
                method=self.method,
                cv=n_cv,
            )
            cal.fit(X, y_arr)
            self.fitted_estimator_ = cal
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        n = len(X)
        if self._mode == "constant":
            out = np.zeros((n, 2), dtype=float)
            out[:, self._constant_class] = 1.0
            return out
        return np.asarray(self.fitted_estimator_.predict_proba(X), dtype=float)

    def predict(self, X: Any) -> np.ndarray:
        probs = self.predict_proba(X)
        return (probs[:, 1] >= 0.5).astype(int)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        return tags


class WithinFoldResampledBinaryEstimator(ClassifierMixin, BaseEstimator):
    """Per-label binary wrapper applying adaptive SMOTE or RandomOverSampler inside fit."""

    def __init__(
        self,
        estimator: BaseEstimator,
        sampler: str = "smote",
        random_state: int = RANDOM_SEED,
    ) -> None:
        self.estimator = estimator
        self.sampler = sampler
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "WithinFoldResampledBinaryEstimator":
        y_arr = np.asarray(y).ravel().astype(int)
        X_arr = np.asarray(X, dtype=float)
        self.classes_ = np.array([0, 1], dtype=int)
        n_pos = int((y_arr == 1).sum())
        n_neg = int((y_arr == 0).sum())

        if n_pos == 0 or n_neg == 0:
            self.fitted_estimator_ = SafeBinaryEstimator(clone(self.estimator))
            self.fitted_estimator_.fit(X_arr, y_arr)
            return self

        min_count = min(n_pos, n_neg)
        max_count = max(n_pos, n_neg)

        X_res, y_res = X_arr, y_arr
        if min_count < max_count:
            if self.sampler == "smote" and min_count >= 2:
                k_neighbors = min(5, min_count - 1)
                res = SMOTE(k_neighbors=k_neighbors, random_state=self.random_state)
                X_res, y_res = res.fit_resample(X_arr, y_arr)
            elif self.sampler in ("smote", "ros") and min_count >= 1:
                res = RandomOverSampler(random_state=self.random_state)
                X_res, y_res = res.fit_resample(X_arr, y_arr)

        est = SafeBinaryEstimator(clone(self.estimator))
        est.fit(X_res, y_res)
        self.fitted_estimator_ = est
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        return self.fitted_estimator_.predict_proba(np.asarray(X, dtype=float))

    def predict(self, X: Any) -> np.ndarray:
        return self.fitted_estimator_.predict(np.asarray(X, dtype=float))

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        return tags


def tune_per_label_thresholds(
    Y_true: pd.DataFrame | np.ndarray,
    Y_prob: np.ndarray,
    grid_min: float = 0.10,
    grid_max: float = 0.85,
    grid_steps: int = 76,
    rare_support_cutoff: int = 5,
    rare_bounds: tuple[float, float] = (0.35, 0.65),
) -> np.ndarray:
    """Tune per-label decision thresholds on OOF probabilities with support-aware bounds."""
    y_true = np.asarray(Y_true, dtype=int)
    n_targets = y_true.shape[1]
    thresholds = np.full(n_targets, 0.5, dtype=float)
    grid = np.linspace(grid_min, grid_max, grid_steps)

    for j in range(n_targets):
        pos = int(y_true[:, j].sum())
        if pos == 0:
            thresholds[j] = 0.5
            continue

        if pos < rare_support_cutoff:
            cand_grid = grid[(grid >= rare_bounds[0]) & (grid <= rare_bounds[1])]
        else:
            cand_grid = grid

        if len(cand_grid) == 0:
            cand_grid = np.array([0.5])

        best_t = 0.5
        best_f1 = float(
            f1_score(y_true[:, j], (Y_prob[:, j] >= 0.5).astype(int), zero_division=0)
        )
        # Prefer threshold closest to 0.5 on ties for stability
        for t in sorted(cand_grid, key=lambda v: abs(v - 0.5)):
            score = float(
                f1_score(y_true[:, j], (Y_prob[:, j] >= t).astype(int), zero_division=0)
            )
            if score > best_f1 + 1e-9:
                best_f1 = score
                best_t = float(t)
        thresholds[j] = best_t

    return thresholds


def apply_thresholds(Y_prob: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Convert probability matrix (n, L) to binary predictions using per-label thresholds."""
    return (np.asarray(Y_prob, dtype=float) >= np.asarray(thresholds, dtype=float)[None, :]).astype(int)


def compute_oof_predictions(
    estimator_template: Any,
    feature_engineer: Any | None,
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame,
    n_outer_splits: int = 5,
    n_inner_splits: int = 3,
    random_state: int = RANDOM_SEED,
    feature_selector: Any | None = None,
    use_nested_thresholds: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run leak-free outer CV with optional inner-CV threshold tuning.

    Returns:
        oof_pred_default: OOF binary predictions at fixed 0.5 threshold.
        oof_pred_tuned: OOF binary predictions using inner-CV tuned thresholds
            (equals oof_pred_default when use_nested_thresholds=False).
        oof_prob: OOF positive probabilities.
        full_thresholds: Per-label thresholds tuned on full outer OOF probabilities
            (used strictly for downstream Test-151 and Gen-29 inference).
    """
    outer_cv = get_multilabel_cv(n_splits=n_outer_splits, random_state=random_state)
    n_samples, n_targets = Y_train.shape
    oof_prob = np.zeros((n_samples, n_targets), dtype=float)
    oof_pred_tuned = np.zeros((n_samples, n_targets), dtype=int)

    for fold_idx, (tr_idx, va_idx) in enumerate(outer_cv.split(X_train, Y_train)):
        X_tr_raw, Y_tr = X_train.iloc[tr_idx], Y_train.iloc[tr_idx]
        X_va_raw = X_train.iloc[va_idx]

        if feature_engineer is not None:
            fe = clone(feature_engineer)
            X_tr_fe = fe.fit_transform(X_tr_raw, Y_tr)
            X_va_fe = fe.transform(X_va_raw)
        else:
            X_tr_fe, X_va_fe = X_tr_raw, X_va_raw

        if feature_selector is not None:
            sel = clone(feature_selector)
            X_tr_use = sel.fit_transform(X_tr_fe, Y_tr)
            X_va_use = sel.transform(X_va_fe)
        else:
            X_tr_use, X_va_use = X_tr_fe, X_va_fe

        est = clone(estimator_template)
        est.fit(X_tr_use, Y_tr)
        va_prob = extract_positive_probs(est, X_va_use)
        oof_prob[va_idx] = va_prob

        if use_nested_thresholds:
            inner_cv = get_multilabel_cv(
                n_splits=n_inner_splits, random_state=random_state + 100 + fold_idx
            )
            inner_oof_prob = np.zeros((len(X_tr_raw), n_targets), dtype=float)
            for itr, iva in inner_cv.split(X_tr_raw, Y_tr):
                if feature_engineer is not None:
                    fe_in = clone(feature_engineer)
                    Xi_tr = fe_in.fit_transform(X_tr_raw.iloc[itr], Y_tr.iloc[itr])
                    Xi_va = fe_in.transform(X_tr_raw.iloc[iva])
                else:
                    Xi_tr, Xi_va = X_tr_raw.iloc[itr], X_tr_raw.iloc[iva]

                if feature_selector is not None:
                    sel_in = clone(feature_selector)
                    Xi_tr = sel_in.fit_transform(Xi_tr, Y_tr.iloc[itr])
                    Xi_va = sel_in.transform(Xi_va)

                est_in = clone(estimator_template)
                est_in.fit(Xi_tr, Y_tr.iloc[itr])
                inner_oof_prob[iva] = extract_positive_probs(est_in, Xi_va)

            fold_thresholds = tune_per_label_thresholds(Y_tr, inner_oof_prob)
            oof_pred_tuned[va_idx] = apply_thresholds(va_prob, fold_thresholds)

    oof_pred_default = (oof_prob >= 0.5).astype(int)
    if not use_nested_thresholds:
        oof_pred_tuned = oof_pred_default.copy()
    full_thresholds = tune_per_label_thresholds(Y_train, oof_prob)
    return oof_pred_default, oof_pred_tuned, oof_prob, full_thresholds

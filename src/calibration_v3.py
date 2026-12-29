"""Leak-free regime-aware probability calibration, thresholding, and nested CV."""

from __future__ import annotations

from typing import Any, Callable, Literal, Sequence

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

from src.config import N_CV_FOLDS, RANDOM_SEED, TARGET_COLS
from src.data_utils import get_composition_groups
from src.features_v2 import compute_regime_flags
from src.metrics import evaluate_multilabel
from src.validation import (
    _ensure_raw_df,
    _ensure_target_df,
    _fit_and_predict_fold,
    compute_internal_score_breakdown,
    get_multicomponent_mask,
    get_train_cv5_splits,
    get_train_groupcv5_splits,
    mask_multicomponent_ht,
)

CalibrationMethod = Literal["regime_threshold", "logit_bias_shrink"]


def get_regime_masks(X: pd.DataFrame | np.ndarray) -> dict[str, np.ndarray]:
    """Compute disjoint regime boolean masks strictly from X.

    Regimes:
      - ``B``: ``is_ternary_phase_diagram == 1.0``
      - ``A0``: ``is_ht_missing == 1.0`` and ``is_ternary_phase_diagram == 0.0``
      - ``A1``: ``is_ht_missing == 0.0`` and ``is_ternary_phase_diagram == 0.0``
      - ``A``: ``A1 | A0`` (``is_ternary_phase_diagram == 0.0``)
    """
    flags = compute_regime_flags(X)
    is_ht_missing = flags["is_ht_missing"].to_numpy(dtype=float) > 0.5
    is_ternary = flags["is_ternary_phase_diagram"].to_numpy(dtype=float) > 0.5
    mask_b = is_ternary
    mask_a0 = is_ht_missing & (~mask_b)
    mask_a1 = (~mask_b) & (~mask_a0)
    mask_a = ~mask_b
    return {
        "A1": mask_a1,
        "A0": mask_a0,
        "B": mask_b,
        "A": mask_a,
    }


def _to_threshold_vec(t: np.ndarray | Sequence[float] | float, n_targets: int) -> np.ndarray:
    arr = np.asarray(t, dtype=float)
    if arr.ndim == 0:
        return np.full(n_targets, float(arr), dtype=float)
    if arr.shape != (n_targets,):
        raise ValueError(f"Expected threshold shape ({n_targets},), got {arr.shape}")
    return arr.astype(float)


def apply_regime_thresholds_and_rescue(
    P: np.ndarray,
    X: pd.DataFrame | np.ndarray,
    thresholds_a1: np.ndarray | Sequence[float] | float = 0.5,
    thresholds_a0: np.ndarray | Sequence[float] | float | None = None,
    thresholds_b: np.ndarray | Sequence[float] | float | None = None,
    active_mask_a: np.ndarray | None = None,
    active_mask_b: np.ndarray | None = None,
    rescue_floor: float | None = None,
) -> np.ndarray:
    """Apply regime-specific thresholds, shared Regime-A/A0 active-phase masking, and rescue.

    Rules:
      - ``Regime_A0`` shares ``Regime_A``'s active-phase mask (``active_mask_a``).
      - If ``rescue_floor is not None``, rows with all-zero predictions are rescued by
        activating ``argmax_j P[i, j]`` over eligible active targets iff
        ``max_j P[i, j] >= rescue_floor``.
    """
    P_arr = np.clip(np.asarray(P, dtype=float), 0.0, 1.0)
    if P_arr.ndim != 2:
        raise ValueError(f"Expected 2D probability matrix, got shape {P_arr.shape}")
    n_samples, n_targets = P_arr.shape
    if n_samples == 0:
        return np.zeros((0, n_targets), dtype=int)

    masks = get_regime_masks(X)
    t_a1 = _to_threshold_vec(thresholds_a1, n_targets)
    t_a0 = _to_threshold_vec(thresholds_a1 if thresholds_a0 is None else thresholds_a0, n_targets)
    t_b = _to_threshold_vec(thresholds_a1 if thresholds_b is None else thresholds_b, n_targets)

    thresh_mat = np.empty((n_samples, n_targets), dtype=float)
    thresh_mat[masks["A1"]] = t_a1
    thresh_mat[masks["A0"]] = t_a0
    thresh_mat[masks["B"]] = t_b

    Y_pred = (P_arr >= thresh_mat).astype(int)

    am_a: np.ndarray | None = None
    am_b: np.ndarray | None = None
    if active_mask_a is not None:
        am_a = np.asarray(active_mask_a, dtype=bool)
        if np.any(masks["A"]) and not np.all(am_a):
            Y_pred[np.ix_(masks["A"], ~am_a)] = 0
    if active_mask_b is not None:
        am_b = np.asarray(active_mask_b, dtype=bool)
        if np.any(masks["B"]) and not np.all(am_b):
            Y_pred[np.ix_(masks["B"], ~am_b)] = 0

    if rescue_floor is not None:
        floor = float(rescue_floor)
        row_sums = Y_pred.sum(axis=1)
        zero_rows = np.where(row_sums == 0)[0]
        for i in zero_rows:
            if masks["B"][i] and am_b is not None and np.any(am_b):
                eligible = np.where(am_b)[0]
            elif masks["A"][i] and am_a is not None and np.any(am_a):
                eligible = np.where(am_a)[0]
            else:
                eligible = np.arange(n_targets, dtype=int)

            p_elig = P_arr[i, eligible]
            if p_elig.size > 0:
                best_pos = int(np.argmax(p_elig))
                if float(p_elig[best_pos]) >= floor:
                    Y_pred[i, int(eligible[best_pos])] = 1

    return Y_pred


class RegimeAwareCalibrator(BaseEstimator):
    """Leak-free regime-separated threshold / logit-bias calibrator with L2 shrinkage.

    Fits strictly on training-fold OOF probabilities ``(P_oof, P_htm)`` and ``X_oof``.
    Never fits on blind sets or outer validation probabilities without nested CV.
    """

    def __init__(
        self,
        method: CalibrationMethod = "regime_threshold",
        reg_lambda: float = 0.05,
        min_support: int = 8,
        grid_min: float = 0.15,
        grid_max: float = 0.85,
        grid_steps: int = 71,
        rescue_floor: float | None = None,
        enable_regime_mask: bool = True,
    ) -> None:
        self.method = method
        self.reg_lambda = reg_lambda
        self.min_support = min_support
        self.grid_min = grid_min
        self.grid_max = grid_max
        self.grid_steps = grid_steps
        self.rescue_floor = rescue_floor
        self.enable_regime_mask = enable_regime_mask

    def _fit_regime_thresholds(
        self,
        P_sub: np.ndarray,
        Y_sub: np.ndarray,
        fallback_thresholds: np.ndarray | None = None,
    ) -> np.ndarray:
        n_targets = Y_sub.shape[1]
        if fallback_thresholds is None:
            thresholds = np.full(n_targets, 0.5, dtype=float)
        else:
            thresholds = np.asarray(fallback_thresholds, dtype=float).copy()

        if len(Y_sub) == 0:
            return thresholds

        raw_grid = np.linspace(float(self.grid_min), float(self.grid_max), int(self.grid_steps))
        grid = np.unique(np.append(raw_grid, 0.5))
        ordered_grid = sorted((float(v) for v in grid), key=lambda v: (abs(v - 0.5), v))

        for j in range(n_targets):
            yj = Y_sub[:, j]
            n_pos = int((yj == 1).sum())
            n_neg = int((yj == 0).sum())
            if n_pos < int(self.min_support) or n_neg == 0:
                if fallback_thresholds is None:
                    thresholds[j] = 0.5
                continue

            pj = P_sub[:, j]
            best_t = 0.5
            best_obj = float(f1_score(yj, (pj >= 0.5).astype(int), zero_division=0))
            for t in ordered_grid:
                f1 = float(f1_score(yj, (pj >= t).astype(int), zero_division=0))
                obj = f1 - float(self.reg_lambda) * ((t - 0.5) ** 2)
                if obj > best_obj + 1e-12:
                    best_obj = obj
                    best_t = t
            thresholds[j] = best_t

        return thresholds

    def fit(
        self,
        P_oof: np.ndarray,
        X_oof: pd.DataFrame | np.ndarray,
        Y_oof: pd.DataFrame | np.ndarray,
        P_htm: np.ndarray | None = None,
    ) -> "RegimeAwareCalibrator":
        if self.method not in ("regime_threshold", "logit_bias_shrink"):
            raise ValueError(f"Unknown calibration method: {self.method}")

        P_arr = np.clip(np.asarray(P_oof, dtype=float), 0.0, 1.0)
        Y_arr = np.asarray(Y_oof, dtype=int)
        if P_arr.shape != Y_arr.shape:
            raise ValueError(f"Shape mismatch: P_oof {P_arr.shape} vs Y_oof {Y_arr.shape}")

        self.n_targets_ = Y_arr.shape[1]
        masks = get_regime_masks(X_oof)

        has_a = bool(np.any(masks["A"]))
        has_b = bool(np.any(masks["B"]))
        if self.enable_regime_mask and has_a and has_b:
            self.use_regime_exclusive_mask_ = True
            self.active_mask_a_: np.ndarray | None = Y_arr[masks["A"]].sum(axis=0) > 0
            self.active_mask_b_: np.ndarray | None = Y_arr[masks["B"]].sum(axis=0) > 0
        else:
            # Single-regime or synthetic batch guard: never zero out unseen regimes
            self.use_regime_exclusive_mask_ = False
            self.active_mask_a_ = None
            self.active_mask_b_ = None

        # 1. Regime_A1
        if np.any(masks["A1"]):
            self.thresholds_a1_ = self._fit_regime_thresholds(
                P_arr[masks["A1"]], Y_arr[masks["A1"]]
            )
        elif has_a:
            self.thresholds_a1_ = self._fit_regime_thresholds(
                P_arr[masks["A"]], Y_arr[masks["A"]]
            )
        else:
            self.thresholds_a1_ = np.full(self.n_targets_, 0.5, dtype=float)

        # 2. Regime_B
        if has_b:
            self.thresholds_b_ = self._fit_regime_thresholds(
                P_arr[masks["B"]], Y_arr[masks["B"]]
            )
        else:
            self.thresholds_b_ = np.full(self.n_targets_, 0.5, dtype=float)

        # 3. Regime_A0 (strictly from HT-Masked training OOF when provided; clean fallback otherwise)
        if P_htm is not None and has_a:
            P_htm_arr = np.clip(np.asarray(P_htm, dtype=float), 0.0, 1.0)
            if P_htm_arr.shape != Y_arr.shape:
                raise ValueError(
                    f"Shape mismatch: P_htm {P_htm_arr.shape} vs Y_oof {Y_arr.shape}"
                )
            self.thresholds_a0_ = self._fit_regime_thresholds(
                P_htm_arr[masks["A"]],
                Y_arr[masks["A"]],
                fallback_thresholds=None,  # lock to 0.5 when n_pos < min_support
            )
            self.a0_source_ = "ht_masked_oof"
        elif np.any(masks["A0"]):
            self.thresholds_a0_ = self._fit_regime_thresholds(
                P_arr[masks["A0"]],
                Y_arr[masks["A0"]],
                fallback_thresholds=self.thresholds_a1_,
            )
            self.a0_source_ = "natural_a0_with_a1_fallback"
        else:
            self.thresholds_a0_ = self.thresholds_a1_.copy()
            self.a0_source_ = "fallback_a1"

        eps = 1e-4
        self.logit_bias_a1_ = -logit(np.clip(self.thresholds_a1_, eps, 1.0 - eps))
        self.logit_bias_a0_ = -logit(np.clip(self.thresholds_a0_, eps, 1.0 - eps))
        self.logit_bias_b_ = -logit(np.clip(self.thresholds_b_, eps, 1.0 - eps))
        return self

    def calibrate_proba(
        self,
        P: np.ndarray,
        X: pd.DataFrame | np.ndarray,
    ) -> np.ndarray:
        """Return calibrated probabilities (logit-shifted in 'logit_bias_shrink' mode)."""
        P_arr = np.clip(np.asarray(P, dtype=float), 0.0, 1.0)
        if self.method == "regime_threshold":
            return P_arr

        eps = 1e-4
        logits = logit(np.clip(P_arr, eps, 1.0 - eps))
        masks = get_regime_masks(X)
        bias_mat = np.zeros_like(logits, dtype=float)
        bias_mat[masks["A1"]] = self.logit_bias_a1_
        bias_mat[masks["A0"]] = self.logit_bias_a0_
        bias_mat[masks["B"]] = self.logit_bias_b_
        return np.clip(expit(logits + bias_mat), 0.0, 1.0)

    def predict(
        self,
        P: np.ndarray,
        X: pd.DataFrame | np.ndarray,
    ) -> np.ndarray:
        """Predict binary multi-label targets applying regime calibration + rescue."""
        if self.method == "logit_bias_shrink":
            P_cal = self.calibrate_proba(P, X)
            return apply_regime_thresholds_and_rescue(
                P_cal,
                X,
                thresholds_a1=0.5,
                thresholds_a0=0.5,
                thresholds_b=0.5,
                active_mask_a=self.active_mask_a_,
                active_mask_b=self.active_mask_b_,
                rescue_floor=self.rescue_floor,
            )

        return apply_regime_thresholds_and_rescue(
            P,
            X,
            thresholds_a1=self.thresholds_a1_,
            thresholds_a0=self.thresholds_a0_,
            thresholds_b=self.thresholds_b_,
            active_mask_a=self.active_mask_a_,
            active_mask_b=self.active_mask_b_,
            rescue_floor=self.rescue_floor,
        )


def get_inner_groupcv_splits(
    X_tr: pd.DataFrame | np.ndarray,
    Y_tr: pd.DataFrame | np.ndarray | None = None,
    n_splits: int = 3,
    decimals: int = 2,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return GroupKFold splits on 2-decimal composition groups with rare-class/small-group guard."""
    X_df = _ensure_raw_df(X_tr)
    groups = get_composition_groups(X_df, decimals=decimals)
    n_unique = int(len(np.unique(groups)))
    n_eff = min(int(n_splits), n_unique)
    if n_eff < 2:
        return []
    splitter = GroupKFold(n_splits=n_eff)
    y_dummy = (
        _ensure_target_df(Y_tr)
        if Y_tr is not None
        else np.zeros(len(X_df), dtype=int)
    )
    return [
        (np.asarray(tr_i, dtype=int), np.asarray(va_i, dtype=int))
        for tr_i, va_i in splitter.split(X_df, y_dummy, groups=groups)
    ]


def fit_multiseed_calibrator(
    estimator_or_factory: Any,
    X_tr: pd.DataFrame | np.ndarray,
    Y_tr: pd.DataFrame | np.ndarray,
    calibrator_template: RegimeAwareCalibrator | None = None,
    feature_engineer: Any | None = None,
    n_splits: int = N_CV_FOLDS,
    seed: int = RANDOM_SEED,
    sample_weight_fn: Callable[[pd.DataFrame, pd.DataFrame], np.ndarray] | None = None,
    ht_dropout_fn: Callable[
        [pd.DataFrame, pd.DataFrame, int],
        tuple[pd.DataFrame, pd.DataFrame, np.ndarray | None],
    ]
    | None = None,
) -> RegimeAwareCalibrator:
    """Fit RegimeAwareCalibrator strictly inside an 80% X_tr split via inner CV (unmasked + HTM)."""
    X_df = _ensure_raw_df(X_tr)
    Y_df = _ensure_target_df(Y_tr)
    n_samples, n_targets = Y_df.shape
    cal = (
        clone(calibrator_template)
        if calibrator_template is not None
        else RegimeAwareCalibrator()
    )

    cv_splits = get_train_cv5_splits(X_df, Y_df, n_splits=n_splits, seed=int(seed))
    inner_oof = np.zeros((n_samples, n_targets), dtype=float)
    inner_htm = np.zeros((n_samples, n_targets), dtype=float)

    for fold_idx, (itr, iva) in enumerate(cv_splits):
        X_in_tr = X_df.iloc[itr]
        Y_in_tr = Y_df.iloc[itr]
        X_in_va = X_df.iloc[iva]
        X_in_va_m = mask_multicomponent_ht(X_in_va)
        p_va, p_va_m = _fit_and_predict_fold(
            estimator_or_factory,
            feature_engineer,
            X_in_tr,
            Y_in_tr,
            [X_in_va, X_in_va_m],
            fold_seed=int(seed) + 100 + fold_idx,
            sample_weight_fn=sample_weight_fn,
            ht_dropout_fn=ht_dropout_fn,
        )
        inner_oof[iva] = p_va
        inner_htm[iva] = p_va_m

    cal.fit(inner_oof, X_df, Y_df, P_htm=inner_htm)
    return cal


def evaluate_3way_internal_cv_calibrated(
    estimator_or_factory: Any,
    X_train: pd.DataFrame | np.ndarray,
    Y_train: pd.DataFrame | np.ndarray,
    calibrator_template: RegimeAwareCalibrator | None = None,
    feature_engineer: Any | None = None,
    n_outer_splits: int = N_CV_FOLDS,
    n_inner_splits: int = 3,
    seed: int = RANDOM_SEED,
    decimals: int = 2,
    reuse_cv5_for_ht_masked: bool = True,
    include_inner_htm_in_cv5: bool = True,
    include_inner_htm_in_gcv5: bool = False,
    sample_weight_fn: Callable[[pd.DataFrame, pd.DataFrame], np.ndarray] | None = None,
    ht_dropout_fn: Callable[
        [pd.DataFrame, pd.DataFrame, int],
        tuple[pd.DataFrame, pd.DataFrame, np.ndarray | None],
    ]
    | None = None,
) -> dict[str, Any]:
    """Run leak-free 3-way internal CV with strictly nested inner-CV RegimeAwareCalibrator.

    - Outer ``Train-CV-5`` uses ``n_inner_splits`` ``MultilabelStratifiedKFold`` inside
      each outer training fold (generating both unmasked and ``HT-Masked`` inner OOFs).
    - Outer ``Train-GroupCV-5`` uses ``n_inner_splits`` ``GroupKFold`` on 2-decimal
      composition groups inside each outer training fold (no composition leakage).
    - Fits ``full_calibrator`` on outer ``Train-CV-5`` / ``HT-Masked`` OOF strictly
      for downstream blind ``Test-151`` / ``Gen-29`` inference.
    """
    X_df = _ensure_raw_df(X_train)
    Y_df = _ensure_target_df(Y_train)
    n_samples, n_targets = Y_df.shape
    base_cal = (
        clone(calibrator_template)
        if calibrator_template is not None
        else RegimeAwareCalibrator()
    )

    cv5_splits = get_train_cv5_splits(X_df, Y_df, n_splits=n_outer_splits, seed=seed)
    gcv5_splits = get_train_groupcv5_splits(
        X_df, Y_df, n_splits=n_outer_splits, decimals=decimals
    )

    oof_prob_cv5_raw = np.zeros((n_samples, n_targets), dtype=float)
    oof_prob_htm_raw = np.zeros((n_samples, n_targets), dtype=float)
    oof_prob_gcv5_raw = np.zeros((n_samples, n_targets), dtype=float)

    oof_prob_cv5 = np.zeros((n_samples, n_targets), dtype=float)
    oof_prob_htm = np.zeros((n_samples, n_targets), dtype=float)
    oof_prob_gcv5 = np.zeros((n_samples, n_targets), dtype=float)

    oof_pred_cv5 = np.zeros((n_samples, n_targets), dtype=int)
    oof_pred_htm = np.zeros((n_samples, n_targets), dtype=int)
    oof_pred_gcv5 = np.zeros((n_samples, n_targets), dtype=int)

    fold_calibrators_cv5: list[RegimeAwareCalibrator] = []
    fold_calibrators_gcv5: list[RegimeAwareCalibrator] = []

    # 1. Outer Train-CV-5 + HT-Masked
    for fold_idx, (tr_idx, va_idx) in enumerate(cv5_splits):
        X_tr_raw = X_df.iloc[tr_idx]
        Y_tr_raw = Y_df.iloc[tr_idx]
        X_va_raw = X_df.iloc[va_idx]
        X_va_masked = mask_multicomponent_ht(X_va_raw)

        if reuse_cv5_for_ht_masked:
            p_va, p_va_m = _fit_and_predict_fold(
                estimator_or_factory,
                feature_engineer,
                X_tr_raw,
                Y_tr_raw,
                [X_va_raw, X_va_masked],
                fold_seed=seed + fold_idx,
                sample_weight_fn=sample_weight_fn,
                ht_dropout_fn=ht_dropout_fn,
            )
        else:
            (p_va,) = _fit_and_predict_fold(
                estimator_or_factory,
                feature_engineer,
                X_tr_raw,
                Y_tr_raw,
                [X_va_raw],
                fold_seed=seed + fold_idx,
                sample_weight_fn=sample_weight_fn,
                ht_dropout_fn=ht_dropout_fn,
            )
            (p_va_m,) = _fit_and_predict_fold(
                estimator_or_factory,
                feature_engineer,
                X_tr_raw,
                Y_tr_raw,
                [X_va_masked],
                fold_seed=seed + 100 + fold_idx,
                sample_weight_fn=sample_weight_fn,
                ht_dropout_fn=ht_dropout_fn,
            )

        oof_prob_cv5_raw[va_idx] = p_va
        oof_prob_htm_raw[va_idx] = p_va_m

        # Nested inner MultilabelStratifiedKFold strictly inside X_tr_raw
        inner_splits = get_train_cv5_splits(
            X_tr_raw,
            Y_tr_raw,
            n_splits=min(int(n_inner_splits), len(X_tr_raw)),
            seed=seed + 1000 + fold_idx,
        )
        inner_oof = np.zeros((len(X_tr_raw), n_targets), dtype=float)
        inner_htm = np.zeros((len(X_tr_raw), n_targets), dtype=float) if include_inner_htm_in_cv5 else None
        for in_idx, (itr, iva) in enumerate(inner_splits):
            Xi_tr = X_tr_raw.iloc[itr]
            Yi_tr = Y_tr_raw.iloc[itr]
            Xi_va = X_tr_raw.iloc[iva]
            if include_inner_htm_in_cv5:
                Xi_va_m = mask_multicomponent_ht(Xi_va)
                pi_va, pi_va_m = _fit_and_predict_fold(
                    estimator_or_factory,
                    feature_engineer,
                    Xi_tr,
                    Yi_tr,
                    [Xi_va, Xi_va_m],
                    fold_seed=seed + 2000 + fold_idx * 10 + in_idx,
                    sample_weight_fn=sample_weight_fn,
                    ht_dropout_fn=ht_dropout_fn,
                )
                inner_oof[iva] = pi_va
                assert inner_htm is not None
                inner_htm[iva] = pi_va_m
            else:
                (pi_va,) = _fit_and_predict_fold(
                    estimator_or_factory,
                    feature_engineer,
                    Xi_tr,
                    Yi_tr,
                    [Xi_va],
                    fold_seed=seed + 2000 + fold_idx * 10 + in_idx,
                    sample_weight_fn=sample_weight_fn,
                    ht_dropout_fn=ht_dropout_fn,
                )
                inner_oof[iva] = pi_va

        cal = clone(base_cal)
        cal.fit(inner_oof, X_tr_raw, Y_tr_raw, P_htm=inner_htm)
        fold_calibrators_cv5.append(cal)

        oof_prob_cv5[va_idx] = cal.calibrate_proba(p_va, X_va_raw)
        oof_pred_cv5[va_idx] = cal.predict(p_va, X_va_raw)
        oof_prob_htm[va_idx] = cal.calibrate_proba(p_va_m, X_va_masked)
        oof_pred_htm[va_idx] = cal.predict(p_va_m, X_va_masked)

    # 2. Outer Train-GroupCV-5 (nested inner GroupKFold on composition groups)
    for fold_idx, (tr_idx, va_idx) in enumerate(gcv5_splits):
        X_tr_raw = X_df.iloc[tr_idx]
        Y_tr_raw = Y_df.iloc[tr_idx]
        X_va_raw = X_df.iloc[va_idx]

        (p_va_g,) = _fit_and_predict_fold(
            estimator_or_factory,
            feature_engineer,
            X_tr_raw,
            Y_tr_raw,
            [X_va_raw],
            fold_seed=seed + 200 + fold_idx,
            sample_weight_fn=sample_weight_fn,
            ht_dropout_fn=ht_dropout_fn,
        )
        oof_prob_gcv5_raw[va_idx] = p_va_g

        inner_g_splits = get_inner_groupcv_splits(
            X_tr_raw,
            Y_tr_raw,
            n_splits=n_inner_splits,
            decimals=decimals,
        )
        cal_g = clone(base_cal)
        if len(inner_g_splits) >= 2:
            inner_g_oof = np.zeros((len(X_tr_raw), n_targets), dtype=float)
            inner_g_htm = (
                np.zeros((len(X_tr_raw), n_targets), dtype=float)
                if include_inner_htm_in_gcv5
                else None
            )
            for in_idx, (itr, iva) in enumerate(inner_g_splits):
                Xi_tr = X_tr_raw.iloc[itr]
                Yi_tr = Y_tr_raw.iloc[itr]
                Xi_va = X_tr_raw.iloc[iva]
                if include_inner_htm_in_gcv5:
                    Xi_va_m = mask_multicomponent_ht(Xi_va)
                    pi_va, pi_va_m = _fit_and_predict_fold(
                        estimator_or_factory,
                        feature_engineer,
                        Xi_tr,
                        Yi_tr,
                        [Xi_va, Xi_va_m],
                        fold_seed=seed + 3000 + fold_idx * 10 + in_idx,
                        sample_weight_fn=sample_weight_fn,
                        ht_dropout_fn=ht_dropout_fn,
                    )
                    inner_g_oof[iva] = pi_va
                    assert inner_g_htm is not None
                    inner_g_htm[iva] = pi_va_m
                else:
                    (pi_va,) = _fit_and_predict_fold(
                        estimator_or_factory,
                        feature_engineer,
                        Xi_tr,
                        Yi_tr,
                        [Xi_va],
                        fold_seed=seed + 3000 + fold_idx * 10 + in_idx,
                        sample_weight_fn=sample_weight_fn,
                        ht_dropout_fn=ht_dropout_fn,
                    )
                    inner_g_oof[iva] = pi_va
            cal_g.fit(inner_g_oof, X_tr_raw, Y_tr_raw, P_htm=inner_g_htm)
        else:
            # Degenerate small-group fallback: neutral 0.5 thresholds
            cal_g.fit(np.full((len(X_tr_raw), n_targets), 0.5), X_tr_raw, Y_tr_raw, P_htm=None)

        fold_calibrators_gcv5.append(cal_g)
        oof_prob_gcv5[va_idx] = cal_g.calibrate_proba(p_va_g, X_va_raw)
        oof_pred_gcv5[va_idx] = cal_g.predict(p_va_g, X_va_raw)

    # Full Train-600 calibrator for downstream blind Test-151 / Gen-29 inference
    full_calibrator = clone(base_cal)
    full_calibrator.fit(oof_prob_cv5_raw, X_df, Y_df, P_htm=oof_prob_htm_raw)

    cv5_metrics = evaluate_multilabel(Y_df, oof_pred_cv5, Y_prob=oof_prob_cv5)
    gcv5_metrics = evaluate_multilabel(Y_df, oof_pred_gcv5, Y_prob=oof_prob_gcv5)
    a_mask = get_multicomponent_mask(X_df)
    if int(np.sum(a_mask)) > 0:
        htm_a354_metrics = evaluate_multilabel(
            Y_df.iloc[a_mask], oof_pred_htm[a_mask], Y_prob=oof_prob_htm[a_mask]
        )
    else:
        htm_a354_metrics = evaluate_multilabel(Y_df, oof_pred_htm, Y_prob=oof_prob_htm)
    htm_600_metrics = evaluate_multilabel(Y_df, oof_pred_htm, Y_prob=oof_prob_htm)
    breakdown = compute_internal_score_breakdown(cv5_metrics, gcv5_metrics, htm_a354_metrics)

    return {
        "train_cv5": cv5_metrics,
        "train_group_cv5": gcv5_metrics,
        "ht_masked_a354": htm_a354_metrics,
        "ht_masked_600": htm_600_metrics,
        "cv5": cv5_metrics,
        "group_cv5": gcv5_metrics,
        "ht_masked_a": htm_a354_metrics,
        "ht_masked_all": htm_600_metrics,
        "internal_score": breakdown["internal_score"],
        "score_breakdown": breakdown,
        "oof_prob_cv5": oof_prob_cv5,
        "oof_prob_group_cv5": oof_prob_gcv5,
        "oof_prob_ht_masked": oof_prob_htm,
        "oof_pred_cv5": oof_pred_cv5,
        "oof_pred_group_cv5": oof_pred_gcv5,
        "oof_pred_ht_masked": oof_pred_htm,
        "oof": {
            "oof_prob_cv5": oof_prob_cv5,
            "oof_pred_cv5": oof_pred_cv5,
            "oof_prob_group_cv5": oof_prob_gcv5,
            "oof_pred_group_cv5": oof_pred_gcv5,
            "oof_prob_ht_masked": oof_prob_htm,
            "oof_pred_ht_masked": oof_pred_htm,
            "oof_prob_cv5_raw": oof_prob_cv5_raw,
            "oof_prob_group_cv5_raw": oof_prob_gcv5_raw,
            "oof_prob_ht_masked_raw": oof_prob_htm_raw,
        },
        "multicomponent_mask": a_mask,
        "full_calibrator": full_calibrator,
        "fold_calibrators_cv5": fold_calibrators_cv5,
        "fold_calibrators_gcv5": fold_calibrators_gcv5,
    }


nested_calibrated_3way_cv = evaluate_3way_internal_cv_calibrated


def calibrate_precomputed_nested_3way(
    oof_prob_cv5: np.ndarray,
    oof_prob_gcv5: np.ndarray,
    oof_prob_htm: np.ndarray,
    X_train: pd.DataFrame | np.ndarray,
    Y_train: pd.DataFrame | np.ndarray,
    calibrator_template: RegimeAwareCalibrator | None = None,
    n_outer_splits: int = N_CV_FOLDS,
    seed: int = RANDOM_SEED,
    decimals: int = 2,
) -> dict[str, Any]:
    """Nested fold-calibrated evaluation for precomputed Level-1/Level-2 OOF probability matrices.

    Fits each outer fold's ``RegimeAwareCalibrator`` strictly on the remaining 4 outer folds'
    OOF probabilities (never touching the validation fold ``va_idx``), using ``GroupKFold``
    splits for ``Train-GroupCV-5`` and ``MultilabelStratifiedKFold`` splits for ``Train-CV-5``.
    """
    X_df = _ensure_raw_df(X_train)
    Y_df = _ensure_target_df(Y_train)
    P_cv5 = np.clip(np.asarray(oof_prob_cv5, dtype=float), 0.0, 1.0)
    P_gcv5 = np.clip(np.asarray(oof_prob_gcv5, dtype=float), 0.0, 1.0)
    P_htm = np.clip(np.asarray(oof_prob_htm, dtype=float), 0.0, 1.0)

    n_samples, n_targets = Y_df.shape
    base_cal = (
        clone(calibrator_template)
        if calibrator_template is not None
        else RegimeAwareCalibrator()
    )

    cv5_splits = get_train_cv5_splits(X_df, Y_df, n_splits=n_outer_splits, seed=seed)
    gcv5_splits = get_train_groupcv5_splits(
        X_df, Y_df, n_splits=n_outer_splits, decimals=decimals
    )

    cal_prob_cv5 = np.zeros((n_samples, n_targets), dtype=float)
    cal_prob_htm = np.zeros((n_samples, n_targets), dtype=float)
    cal_prob_gcv5 = np.zeros((n_samples, n_targets), dtype=float)
    cal_pred_cv5 = np.zeros((n_samples, n_targets), dtype=int)
    cal_pred_htm = np.zeros((n_samples, n_targets), dtype=int)
    cal_pred_gcv5 = np.zeros((n_samples, n_targets), dtype=int)

    for tr_idx, va_idx in cv5_splits:
        cal = clone(base_cal)
        cal.fit(P_cv5[tr_idx], X_df.iloc[tr_idx], Y_df.iloc[tr_idx], P_htm=P_htm[tr_idx])
        X_va = X_df.iloc[va_idx]
        X_va_m = mask_multicomponent_ht(X_va)
        cal_prob_cv5[va_idx] = cal.calibrate_proba(P_cv5[va_idx], X_va)
        cal_pred_cv5[va_idx] = cal.predict(P_cv5[va_idx], X_va)
        cal_prob_htm[va_idx] = cal.calibrate_proba(P_htm[va_idx], X_va_m)
        cal_pred_htm[va_idx] = cal.predict(P_htm[va_idx], X_va_m)

    for tr_idx, va_idx in gcv5_splits:
        cal_g = clone(base_cal)
        cal_g.fit(P_gcv5[tr_idx], X_df.iloc[tr_idx], Y_df.iloc[tr_idx], P_htm=None)
        X_va = X_df.iloc[va_idx]
        cal_prob_gcv5[va_idx] = cal_g.calibrate_proba(P_gcv5[va_idx], X_va)
        cal_pred_gcv5[va_idx] = cal_g.predict(P_gcv5[va_idx], X_va)

    full_calibrator = clone(base_cal)
    full_calibrator.fit(P_cv5, X_df, Y_df, P_htm=P_htm)

    cv5_metrics = evaluate_multilabel(Y_df, cal_pred_cv5, Y_prob=cal_prob_cv5)
    gcv5_metrics = evaluate_multilabel(Y_df, cal_pred_gcv5, Y_prob=cal_prob_gcv5)
    a_mask = get_multicomponent_mask(X_df)
    if int(np.sum(a_mask)) > 0:
        htm_a354_metrics = evaluate_multilabel(
            Y_df.iloc[a_mask], cal_pred_htm[a_mask], Y_prob=cal_prob_htm[a_mask]
        )
    else:
        htm_a354_metrics = evaluate_multilabel(Y_df, cal_pred_htm, Y_prob=cal_prob_htm)
    htm_600_metrics = evaluate_multilabel(Y_df, cal_pred_htm, Y_prob=cal_prob_htm)
    breakdown = compute_internal_score_breakdown(cv5_metrics, gcv5_metrics, htm_a354_metrics)

    return {
        "train_cv5": cv5_metrics,
        "train_group_cv5": gcv5_metrics,
        "ht_masked_a354": htm_a354_metrics,
        "ht_masked_600": htm_600_metrics,
        "internal_score": breakdown["internal_score"],
        "score_breakdown": breakdown,
        "oof": {
            "oof_prob_cv5": cal_prob_cv5,
            "oof_pred_cv5": cal_pred_cv5,
            "oof_prob_group_cv5": cal_prob_gcv5,
            "oof_pred_group_cv5": cal_pred_gcv5,
            "oof_prob_ht_masked": cal_prob_htm,
            "oof_pred_ht_masked": cal_pred_htm,
        },
        "full_calibrator": full_calibrator,
    }

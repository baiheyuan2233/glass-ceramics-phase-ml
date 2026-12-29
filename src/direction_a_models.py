"""Direction A: Specialized Random Forest Models & Mechanisms (A1-A8).

All multi-label Direction A estimators expose a standardized sklearn-compatible
interface returning:
  - ``predict_proba(X) -> np.ndarray`` of shape ``(n_samples, n_targets)`` in ``[0, 1]``
  - ``predict(X) -> np.ndarray`` of shape ``(n_samples, n_targets)`` in ``{0, 1}``

Implemented mechanisms:
  - A1: ``apply_ht_dropout_raw``, ``HTDropoutWrapper``, ``RegimeRoutedForest``
  - A2: Integration with ``GlassCeramicFeatureEngineerV2`` (``wt_norm_31_minphys``)
  - A3: ``CompWeightedEstimator`` (inverse-composition weighting)
  - A4: ``RotationForestClassifier``, ``ObliqueRandomForestClassifier``
  - A5: ``CascadeForestClassifier`` (gcForest-style deep forest with rare-class OOB guard)
  - A6: ``LabelPowersetHybridClassifier`` (23-class LP + hybrid non-empty decoding)
  - A7: ``RFProximityRefiner`` (leaf proximity smoothing)
  - A8: ``PolymorphRefiner`` (Stage-2 ``beta-quartz s.s.`` vs ``beta-spodumene`` refiner)
"""

from __future__ import annotations

import inspect
from typing import Any, Literal

import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier

from src.config import HEAT_TREATMENT_COLS, RANDOM_SEED, RAW_FEATURE_COLS, TARGET_COLS
from src.data_utils import SafeBinaryEstimator
from src.features import compute_domain_descriptors
from src.features_v2 import (
    GlassCeramicFeatureEngineerV2,
    compute_inverse_composition_weights,
    compute_regime_flags,
)
from src.metrics import extract_positive_probs


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _ensure_raw_df(X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        if all(c in X.columns for c in RAW_FEATURE_COLS):
            return X[RAW_FEATURE_COLS].copy()
        return X.copy()
    arr = np.asarray(X, dtype=float)
    if arr.shape[1] == len(RAW_FEATURE_COLS):
        return pd.DataFrame(arr, columns=RAW_FEATURE_COLS)
    return pd.DataFrame(arr)


def _ensure_target_arr(Y: pd.DataFrame | np.ndarray) -> np.ndarray:
    if isinstance(Y, pd.DataFrame):
        if all(c in Y.columns for c in TARGET_COLS):
            return Y[TARGET_COLS].to_numpy(dtype=int)
        return Y.to_numpy(dtype=int)
    return np.asarray(Y, dtype=int)


def _ensure_feature_array(X: pd.DataFrame | np.ndarray) -> np.ndarray:
    if isinstance(X, pd.DataFrame):
        return X.to_numpy(dtype=float)
    return np.asarray(X, dtype=float)


def _supports_sample_weight(estimator: Any) -> bool:
    try:
        sig = inspect.signature(estimator.fit)
        if "sample_weight" in sig.parameters:
            return True
        return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    except (TypeError, ValueError):
        return False


def _fit_estimator_with_sw(
    estimator: Any,
    X: Any,
    y: Any,
    sample_weight: np.ndarray | None = None,
) -> Any:
    if sample_weight is not None and _supports_sample_weight(estimator):
        estimator.fit(X, y, sample_weight=sample_weight)
    else:
        estimator.fit(X, y)
    return estimator


def _get_multicomponent_mask_from_raw(X_raw: pd.DataFrame) -> np.ndarray:
    flags = compute_regime_flags(X_raw)
    is_ternary = flags["is_ternary_phase_diagram"].to_numpy(dtype=float) > 0.5
    # Multi-component rows are all non-ternary rows (non_las_wt > 1e-6 or ht present)
    return ~is_ternary


def _extract_oob_multilabel_probs(
    estimator: Any,
    Y_ref: np.ndarray,
) -> np.ndarray:
    """Safely extract (n_samples, n_targets) OOB positive probabilities."""
    n_samples, n_targets = Y_ref.shape
    oob = getattr(estimator, "oob_decision_function_", None)
    if oob is None:
        raise ValueError("Estimator has no oob_decision_function_ (set oob_score=True).")

    probs = np.zeros((n_samples, n_targets), dtype=float)
    if isinstance(oob, list):
        for j, arr in enumerate(oob):
            arr_np = np.asarray(arr, dtype=float)
            if arr_np.ndim == 2 and arr_np.shape[1] >= 2:
                p = arr_np[:, 1]
            elif arr_np.ndim == 2 and arr_np.shape[1] == 1:
                p = np.full(n_samples, float(Y_ref[:, j].mean()))
            else:
                p = arr_np.ravel()
            nan_mask = np.isnan(p)
            if np.any(nan_mask):
                p = np.where(nan_mask, float(Y_ref[:, j].mean()), p)
            probs[:, j] = p
        return np.clip(probs, 0.0, 1.0)

    oob_arr = np.asarray(oob, dtype=float)
    if n_targets == 1 and oob_arr.ndim == 2:
        p = oob_arr[:, 1] if oob_arr.shape[1] >= 2 else oob_arr[:, 0]
        nan_mask = np.isnan(p)
        if np.any(nan_mask):
            p = np.where(nan_mask, float(Y_ref[:, 0].mean()), p)
        probs[:, 0] = p
        return np.clip(probs, 0.0, 1.0)

    if oob_arr.ndim == 3:
        # Shape: (n_samples, n_classes, n_outputs) in sklearn 1.10
        for j in range(n_targets):
            if oob_arr.shape[1] >= 2:
                p = oob_arr[:, 1, j]
            else:
                p = np.full(n_samples, float(Y_ref[:, j].mean()))
            nan_mask = np.isnan(p)
            if np.any(nan_mask):
                p = np.where(nan_mask, float(Y_ref[:, j].mean()), p)
            probs[:, j] = p
        return np.clip(probs, 0.0, 1.0)

    raise ValueError(f"Unsupported oob_decision_function_ shape: {oob_arr.shape}")


def _composite_f1_score(Y_true: np.ndarray, Y_pred: np.ndarray) -> float:
    present = Y_true.sum(axis=0) > 0
    micro = float(f1_score(Y_true, Y_pred, average="micro", zero_division=0))
    per_cls = f1_score(Y_true, Y_pred, average=None, zero_division=0)
    macro_p = float(np.mean(per_cls[present])) if np.any(present) else 0.0
    return 0.5 * micro + 0.5 * macro_p


# ---------------------------------------------------------------------------
# A1: HT-Dropout & Two-Regime Routing
# ---------------------------------------------------------------------------


def apply_ht_dropout_raw(
    X: pd.DataFrame | np.ndarray,
    Y: pd.DataFrame | np.ndarray,
    p_drop: float = 0.20,
    random_state: int = RANDOM_SEED,
    copy_weight: float = 0.5,
    use_sample_weight: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray | None]:
    """Create synthetic HT=0 copies for multi-component rows strictly on raw 33-col X.

    Must be applied *before* ``feature_engineer`` so derived thermal descriptors and
    regime flags (``is_ht_missing=1``, ``is_ternary_phase_diagram=0``) are recomputed
    consistently with ``HT-Masked-CV`` and ``Gen-29`` ``Regime A0``.
    """
    X_df = _ensure_raw_df(X)
    if isinstance(Y, pd.DataFrame):
        Y_df = Y.astype(int).copy()
    else:
        Y_arr = np.asarray(Y, dtype=int)
        cols = TARGET_COLS if Y_arr.shape[1] == len(TARGET_COLS) else None
        Y_df = pd.DataFrame(Y_arr, columns=cols, index=X_df.index)

    n_orig = len(X_df)
    if p_drop <= 0.0 or n_orig == 0:
        sw = np.ones(n_orig, dtype=float) if use_sample_weight else None
        return X_df, Y_df, sw

    flags = compute_regime_flags(X_df)
    # Multi-component HT-present rows: non_las_wt > 1e-6 and not already ht_missing
    is_ternary = flags["is_ternary_phase_diagram"].to_numpy(dtype=float) > 0.5
    is_ht_missing = flags["is_ht_missing"].to_numpy(dtype=float) > 0.5
    mc_ht_present = (~is_ternary) & (~is_ht_missing)
    mc_indices = np.where(mc_ht_present)[0]

    if len(mc_indices) == 0:
        sw = np.ones(n_orig, dtype=float) if use_sample_weight else None
        return X_df, Y_df, sw

    n_drop = max(1, int(round(float(p_drop) * len(mc_indices))))
    n_drop = min(n_drop, len(mc_indices))
    rng = np.random.default_rng(int(random_state))
    chosen = np.sort(rng.choice(mc_indices, size=n_drop, replace=False))

    X_copies = X_df.iloc[chosen].copy()
    X_copies[HEAT_TREATMENT_COLS] = 0.0
    Y_copies = Y_df.iloc[chosen].copy()

    X_aug = pd.concat([X_df, X_copies], axis=0, ignore_index=True)
    Y_aug = pd.concat([Y_df, Y_copies], axis=0, ignore_index=True)

    if use_sample_weight:
        sw = np.concatenate(
            [
                np.ones(n_orig, dtype=float),
                np.full(n_drop, float(copy_weight), dtype=float),
            ]
        )
        mean_w = float(np.mean(sw))
        if mean_w > 0.0:
            sw = sw / mean_w
    else:
        sw = None

    return X_aug, Y_aug, sw


class HTDropoutWrapper(BaseEstimator, ClassifierMixin):
    """Wrap feature_engineer + estimator, applying HT-Dropout to raw 33-col X first."""

    _requires_full_targets = True

    def __init__(
        self,
        base_estimator: Any | None = None,
        feature_engineer: Any | None = None,
        p_drop: float = 0.20,
        copy_weight: float = 0.5,
        comp_weight_alpha: float = 0.0,
        use_sample_weight: bool = True,
        random_state: int = RANDOM_SEED,
        threshold: float = 0.5,
    ) -> None:
        self.base_estimator = base_estimator
        self.feature_engineer = feature_engineer
        self.p_drop = p_drop
        self.copy_weight = copy_weight
        self.comp_weight_alpha = comp_weight_alpha
        self.use_sample_weight = use_sample_weight
        self.random_state = random_state
        self.threshold = threshold

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.DataFrame | np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "HTDropoutWrapper":
        X_raw = _ensure_raw_df(X)
        Y_arr = _ensure_target_arr(y)
        self.n_targets_ = Y_arr.shape[1]
        self.classes_ = [np.array([0, 1], dtype=int) for _ in range(self.n_targets_)]

        X_aug, Y_aug_df, drop_sw = apply_ht_dropout_raw(
            X_raw,
            Y_arr,
            p_drop=self.p_drop,
            random_state=self.random_state,
            copy_weight=self.copy_weight,
            use_sample_weight=self.use_sample_weight,
        )

        sw: np.ndarray | None = None
        if sample_weight is not None:
            orig_sw = np.asarray(sample_weight, dtype=float)
            if len(X_aug) > len(X_raw):
                # Re-derive chosen weights cleanly by matching or defaulting to 1.0
                extra_len = len(X_aug) - len(X_raw)
                sw = np.concatenate([orig_sw, np.ones(extra_len, dtype=float)])
            else:
                sw = orig_sw.copy()

        if drop_sw is not None:
            sw = drop_sw if sw is None else (sw * drop_sw)

        if self.comp_weight_alpha > 0.0:
            comp_sw = compute_inverse_composition_weights(
                X_aug, alpha=self.comp_weight_alpha
            )
            sw = comp_sw if sw is None else (sw * comp_sw)

        if sw is not None and float(np.mean(sw)) > 0.0:
            sw = sw / float(np.mean(sw))

        fe = (
            clone(self.feature_engineer)
            if self.feature_engineer is not None
            else GlassCeramicFeatureEngineerV2(feature_set="wt_norm_31_regime")
        )
        X_fe = fe.fit_transform(X_aug, Y_aug_df)
        self.feature_engineer_ = fe

        est = (
            clone(self.base_estimator)
            if self.base_estimator is not None
            else RandomForestClassifier(
                n_estimators=200,
                max_features="sqrt",
                random_state=self.random_state,
                n_jobs=-1,
            )
        )
        _fit_estimator_with_sw(
            est,
            X_fe,
            Y_aug_df.to_numpy(dtype=int),
            sample_weight=sw if self.use_sample_weight else None,
        )
        self.estimator_ = est
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        X_raw = _ensure_raw_df(X)
        X_fe = self.feature_engineer_.transform(X_raw)
        probs = extract_positive_probs(self.estimator_, X_fe)
        return np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        X_raw = _ensure_raw_df(X)
        X_fe = self.feature_engineer_.transform(X_raw)
        if hasattr(self.estimator_, "rescue_mode"):
            return np.asarray(self.estimator_.predict(X_fe), dtype=int)
        return (self.predict_proba(X_raw) >= float(self.threshold)).astype(int)


class _BranchTargetAdapter(BaseEstimator, ClassifierMixin):
    """Fit a branch estimator strictly on active (non-constant) target columns."""

    def __init__(self, estimator: Any, zero_inactive: bool = True) -> None:
        self.estimator = estimator
        self.zero_inactive = zero_inactive

    def fit(
        self,
        X: Any,
        Y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "_BranchTargetAdapter":
        Y_arr = np.asarray(Y, dtype=int)
        self.n_targets_ = Y_arr.shape[1]
        pos_counts = Y_arr.sum(axis=0)
        n = len(Y_arr)

        if self.zero_inactive and not getattr(self.estimator, "_requires_full_targets", False):
            self.active_cols_ = np.where((pos_counts > 0) & (pos_counts < n))[0]
            self.always_pos_cols_ = np.where(pos_counts == n)[0]
        else:
            self.active_cols_ = np.arange(self.n_targets_, dtype=int)
            self.always_pos_cols_ = np.array([], dtype=int)

        if len(self.active_cols_) == 0:
            self.fitted_estimator_ = None
            return self

        Y_sub = Y_arr[:, self.active_cols_]
        est = clone(self.estimator)
        _fit_estimator_with_sw(est, X, Y_sub, sample_weight=sample_weight)
        self.fitted_estimator_ = est
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        n = len(X)
        out = np.zeros((n, self.n_targets_), dtype=float)
        if len(self.always_pos_cols_) > 0:
            out[:, self.always_pos_cols_] = 1.0
        if self.fitted_estimator_ is None or len(self.active_cols_) == 0:
            return out
        sub_prob = extract_positive_probs(self.fitted_estimator_, X)
        if sub_prob.ndim == 1:
            sub_prob = sub_prob[:, None]
        out[:, self.active_cols_] = np.clip(sub_prob, 0.0, 1.0)
        return out

    def predict(self, X: Any, threshold: float = 0.5) -> np.ndarray:
        if self.fitted_estimator_ is None or len(self.active_cols_) == 0:
            out = np.zeros((len(X), self.n_targets_), dtype=int)
            if len(self.always_pos_cols_) > 0:
                out[:, self.always_pos_cols_] = 1
            return out
        if hasattr(self.fitted_estimator_, "rescue_mode"):
            out = np.zeros((len(X), self.n_targets_), dtype=int)
            if len(self.always_pos_cols_) > 0:
                out[:, self.always_pos_cols_] = 1
            out[:, self.active_cols_] = np.asarray(
                self.fitted_estimator_.predict(X), dtype=int
            )
            return out
        return (self.predict_proba(X) >= float(threshold)).astype(int)


class RegimeRoutedForest(BaseEstimator, ClassifierMixin):
    """Two-regime routed forest separating Regime A (A1+A0) and Regime B strictly from X."""

    _requires_full_targets = True

    def __init__(
        self,
        estimator_a: Any | None = None,
        estimator_b: Any | None = None,
        feature_engineer_a: Any | None = None,
        feature_engineer_b: Any | None = None,
        p_drop: float = 0.20,
        copy_weight: float = 0.5,
        comp_weight_alpha: float = 0.0,
        use_sample_weight: bool = True,
        zero_inactive_targets: bool = True,
        random_state: int = RANDOM_SEED,
        threshold: float = 0.5,
    ) -> None:
        self.estimator_a = estimator_a
        self.estimator_b = estimator_b
        self.feature_engineer_a = feature_engineer_a
        self.feature_engineer_b = feature_engineer_b
        self.p_drop = p_drop
        self.copy_weight = copy_weight
        self.comp_weight_alpha = comp_weight_alpha
        self.use_sample_weight = use_sample_weight
        self.zero_inactive_targets = zero_inactive_targets
        self.random_state = random_state
        self.threshold = threshold

    def _default_rf(self) -> RandomForestClassifier:
        return RandomForestClassifier(
            n_estimators=200,
            max_features="sqrt",
            random_state=self.random_state,
            n_jobs=-1,
        )

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.DataFrame | np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "RegimeRoutedForest":
        X_raw = _ensure_raw_df(X)
        Y_arr = _ensure_target_arr(y)
        self.n_targets_ = Y_arr.shape[1]
        self.classes_ = [np.array([0, 1], dtype=int) for _ in range(self.n_targets_)]

        flags = compute_regime_flags(X_raw)
        is_b = flags["is_ternary_phase_diagram"].to_numpy(dtype=float) > 0.5
        is_a = ~is_b

        self.has_a_ = bool(np.any(is_a))
        self.has_b_ = bool(np.any(is_b))

        # --- Branch A (Multi-component Regime A1 + A0) ---
        if self.has_a_:
            X_a = X_raw.iloc[is_a].reset_index(drop=True)
            Y_a = Y_arr[is_a]
            X_a_aug, Y_a_aug_df, sw_a = apply_ht_dropout_raw(
                X_a,
                Y_a,
                p_drop=self.p_drop,
                random_state=self.random_state,
                copy_weight=self.copy_weight,
                use_sample_weight=self.use_sample_weight,
            )
            if sample_weight is not None:
                sw_orig_a = np.asarray(sample_weight, dtype=float)[is_a]
                if len(X_a_aug) > len(X_a):
                    sw_ext = np.concatenate(
                        [sw_orig_a, np.ones(len(X_a_aug) - len(X_a), dtype=float)]
                    )
                else:
                    sw_ext = sw_orig_a
                sw_a = sw_ext if sw_a is None else (sw_a * sw_ext)

            if self.comp_weight_alpha > 0.0:
                comp_sw_a = compute_inverse_composition_weights(
                    X_a_aug, alpha=self.comp_weight_alpha
                )
                sw_a = comp_sw_a if sw_a is None else (sw_a * comp_sw_a)

            if sw_a is not None and float(np.mean(sw_a)) > 0.0:
                sw_a = sw_a / float(np.mean(sw_a))

            fe_a = (
                clone(self.feature_engineer_a)
                if self.feature_engineer_a is not None
                else GlassCeramicFeatureEngineerV2(feature_set="wt_norm_31_regime")
            )
            X_a_fe = fe_a.fit_transform(X_a_aug, Y_a_aug_df)
            self.fe_a_ = fe_a

            est_a = (
                clone(self.estimator_a)
                if self.estimator_a is not None
                else self._default_rf()
            )
            adapter_a = _BranchTargetAdapter(
                est_a, zero_inactive=self.zero_inactive_targets
            )
            adapter_a.fit(
                X_a_fe,
                Y_a_aug_df.to_numpy(dtype=int),
                sample_weight=sw_a if self.use_sample_weight else None,
            )
            self.branch_a_ = adapter_a
        else:
            self.fe_a_ = None
            self.branch_a_ = None

        # --- Branch B (Ternary Phase Diagram Regime B) ---
        if self.has_b_:
            X_b = X_raw.iloc[is_b].reset_index(drop=True)
            Y_b = Y_arr[is_b]
            sw_b: np.ndarray | None = (
                np.asarray(sample_weight, dtype=float)[is_b]
                if sample_weight is not None
                else None
            )
            if self.comp_weight_alpha > 0.0:
                comp_sw_b = compute_inverse_composition_weights(
                    X_b, alpha=self.comp_weight_alpha
                )
                sw_b = comp_sw_b if sw_b is None else (sw_b * comp_sw_b)
            if sw_b is not None and float(np.mean(sw_b)) > 0.0:
                sw_b = sw_b / float(np.mean(sw_b))

            fe_b = (
                clone(self.feature_engineer_b)
                if self.feature_engineer_b is not None
                else GlassCeramicFeatureEngineerV2(feature_set="wt_norm_31_regime")
            )
            Y_b_df = pd.DataFrame(
                Y_b,
                columns=TARGET_COLS if Y_b.shape[1] == len(TARGET_COLS) else None,
                index=X_b.index,
            )
            X_b_fe = fe_b.fit_transform(X_b, Y_b_df)
            self.fe_b_ = fe_b

            est_b = (
                clone(self.estimator_b)
                if self.estimator_b is not None
                else self._default_rf()
            )
            adapter_b = _BranchTargetAdapter(
                est_b, zero_inactive=self.zero_inactive_targets
            )
            adapter_b.fit(
                X_b_fe,
                Y_b,
                sample_weight=sw_b if self.use_sample_weight else None,
            )
            self.branch_b_ = adapter_b
        else:
            self.fe_b_ = None
            self.branch_b_ = None

        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        X_raw = _ensure_raw_df(X)
        n = len(X_raw)
        out = np.zeros((n, self.n_targets_), dtype=float)
        if n == 0:
            return out

        flags = compute_regime_flags(X_raw)
        is_b = flags["is_ternary_phase_diagram"].to_numpy(dtype=float) > 0.5
        is_a = ~is_b

        if np.any(is_a):
            X_sub = X_raw.iloc[is_a]
            if self.has_a_ and self.branch_a_ is not None:
                X_fe = self.fe_a_.transform(X_sub)
                out[is_a] = self.branch_a_.predict_proba(X_fe)
            elif self.has_b_ and self.branch_b_ is not None:
                X_fe = self.fe_b_.transform(X_sub)
                out[is_a] = self.branch_b_.predict_proba(X_fe)

        if np.any(is_b):
            X_sub = X_raw.iloc[is_b]
            if self.has_b_ and self.branch_b_ is not None:
                X_fe = self.fe_b_.transform(X_sub)
                out[is_b] = self.branch_b_.predict_proba(X_fe)
            elif self.has_a_ and self.branch_a_ is not None:
                X_fe = self.fe_a_.transform(X_sub)
                out[is_b] = self.branch_a_.predict_proba(X_fe)

        return np.clip(out, 0.0, 1.0)

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        X_raw = _ensure_raw_df(X)
        n = len(X_raw)
        out = np.zeros((n, self.n_targets_), dtype=int)
        if n == 0:
            return out

        flags = compute_regime_flags(X_raw)
        is_b = flags["is_ternary_phase_diagram"].to_numpy(dtype=float) > 0.5
        is_a = ~is_b

        if np.any(is_a):
            X_sub = X_raw.iloc[is_a]
            if self.has_a_ and self.branch_a_ is not None:
                X_fe = self.fe_a_.transform(X_sub)
                out[is_a] = self.branch_a_.predict(X_fe, threshold=self.threshold)
            elif self.has_b_ and self.branch_b_ is not None:
                X_fe = self.fe_b_.transform(X_sub)
                out[is_a] = self.branch_b_.predict(X_fe, threshold=self.threshold)

        if np.any(is_b):
            X_sub = X_raw.iloc[is_b]
            if self.has_b_ and self.branch_b_ is not None:
                X_fe = self.fe_b_.transform(X_sub)
                out[is_b] = self.branch_b_.predict(X_fe, threshold=self.threshold)
            elif self.has_a_ and self.branch_a_ is not None:
                X_fe = self.fe_a_.transform(X_sub)
                out[is_b] = self.branch_a_.predict(X_fe, threshold=self.threshold)

        return out


# ---------------------------------------------------------------------------
# A3: Inverse-Composition Sample/Group Weighting Wrapper
# ---------------------------------------------------------------------------


class CompWeightedEstimator(BaseEstimator, ClassifierMixin):
    """Estimator wrapper computing inverse-composition sample weights inside fit()."""

    def __init__(
        self,
        base_estimator: Any | None = None,
        feature_engineer: Any | None = None,
        alpha: float = 0.5,
        decimals: int = 2,
        random_state: int = RANDOM_SEED,
        threshold: float = 0.5,
    ) -> None:
        self.base_estimator = base_estimator
        self.feature_engineer = feature_engineer
        self.alpha = alpha
        self.decimals = decimals
        self.random_state = random_state
        self.threshold = threshold

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.DataFrame | np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "CompWeightedEstimator":
        X_raw = _ensure_raw_df(X)
        Y_arr = _ensure_target_arr(y)
        self.n_targets_ = Y_arr.shape[1]
        self.classes_ = [np.array([0, 1], dtype=int) for _ in range(self.n_targets_)]

        comp_sw = compute_inverse_composition_weights(
            X_raw, alpha=self.alpha, decimals=self.decimals
        )
        if sample_weight is not None:
            sw = comp_sw * np.asarray(sample_weight, dtype=float)
            if float(np.mean(sw)) > 0.0:
                sw = sw / float(np.mean(sw))
        else:
            sw = comp_sw

        if self.feature_engineer is not None:
            fe = clone(self.feature_engineer)
            X_fe = fe.fit_transform(X_raw, y)
            self.feature_engineer_ = fe
        else:
            self.feature_engineer_ = None
            X_fe = X_raw

        est = (
            clone(self.base_estimator)
            if self.base_estimator is not None
            else RandomForestClassifier(
                n_estimators=200,
                max_features="sqrt",
                random_state=self.random_state,
                n_jobs=-1,
            )
        )
        _fit_estimator_with_sw(est, X_fe, Y_arr, sample_weight=sw)
        self.estimator_ = est
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        X_raw = _ensure_raw_df(X)
        X_fe = (
            self.feature_engineer_.transform(X_raw)
            if self.feature_engineer_ is not None
            else X_raw
        )
        probs = extract_positive_probs(self.estimator_, X_fe)
        return np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) >= float(self.threshold)).astype(int)


# ---------------------------------------------------------------------------
# A4: Rotation Forest & Oblique Random Forest
# ---------------------------------------------------------------------------


class RotationForestClassifier(BaseEstimator, ClassifierMixin):
    """Rotation Forest supporting multi-output binary Y and multi-class LP y."""

    def __init__(
        self,
        n_estimators: int = 100,
        n_subsets: int = 6,
        subset_size: int | None = None,
        bootstrap_frac: float = 0.75,
        max_depth: int | None = None,
        min_samples_leaf: int = 1,
        ccp_alpha: float = 0.0,
        feature_engineer: Any | None = None,
        random_state: int = RANDOM_SEED,
        n_jobs: int = 1,
        threshold: float = 0.5,
    ) -> None:
        self.n_estimators = n_estimators
        self.n_subsets = n_subsets
        self.subset_size = subset_size
        self.bootstrap_frac = bootstrap_frac
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.ccp_alpha = ccp_alpha
        self.feature_engineer = feature_engineer
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.threshold = threshold

    def _transform_input(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if self.feature_engineer_ is not None:
            X_fe = self.feature_engineer_.transform(_ensure_raw_df(X))
        else:
            X_fe = X
        X_arr = _ensure_feature_array(X_fe)
        return (X_arr - self.mean_) / self.scale_

    def _fit_single_tree(
        self,
        tree_idx: int,
        X_scaled: np.ndarray,
        y_arr: np.ndarray,
        sample_weight: np.ndarray | None,
    ) -> tuple[np.ndarray, DecisionTreeClassifier]:
        n_samples, n_features = X_scaled.shape
        seed_t = int(self.random_state) + tree_idx * 17
        rng = np.random.default_rng(seed_t)

        perm = rng.permutation(n_features)
        if self.subset_size is not None and self.subset_size > 0:
            k_subsets = max(1, int(np.ceil(n_features / float(self.subset_size))))
        else:
            k_subsets = max(1, min(int(self.n_subsets), n_features))
        subsets = np.array_split(perm, k_subsets)

        R = np.zeros((n_features, n_features), dtype=float)
        col_offset = 0
        sub_size = max(2, int(round(float(self.bootstrap_frac) * n_samples)))

        for subset in subsets:
            m = len(subset)
            if m == 0:
                continue
            boot_idx = rng.choice(n_samples, size=sub_size, replace=True)
            X_sub = X_scaled[boot_idx][:, subset]
            # Drop constant cols within bootstrap before PCA
            vars_sub = np.var(X_sub, axis=0)
            active = np.where(vars_sub > 1e-12)[0]
            if len(active) == 0 or len(boot_idx) < 2:
                R[np.ix_(subset, np.arange(col_offset, col_offset + m))] = np.eye(m)
                col_offset += m
                continue

            X_sub_act = X_sub[:, active] - X_sub[:, active].mean(axis=0, keepdims=True)
            n_comp = min(len(active), len(boot_idx))
            pca = PCA(n_components=n_comp, random_state=seed_t)
            pca.fit(X_sub_act)
            # Embed PCA loadings back into full subset rows
            block = np.zeros((m, m), dtype=float)
            block[np.ix_(active, np.arange(pca.components_.shape[0]))] = pca.components_.T
            # Fill remaining orthogonal slots with identity columns for inactive features
            inactive = [idx for idx in range(m) if idx not in set(active.tolist())]
            slot = pca.components_.shape[0]
            for in_idx in inactive:
                if slot < m:
                    block[in_idx, slot] = 1.0
                    slot += 1
            R[np.ix_(subset, np.arange(col_offset, col_offset + m))] = block
            col_offset += m

        X_rot = X_scaled @ R
        # Tree bootstrap (75-100%) or full X_rot as in standard Rotation Forest
        tree = DecisionTreeClassifier(
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            ccp_alpha=self.ccp_alpha,
            random_state=seed_t,
        )
        tree.fit(X_rot, y_arr, sample_weight=sample_weight)
        return R, tree

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.DataFrame | np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "RotationForestClassifier":
        if self.feature_engineer is not None:
            fe = clone(self.feature_engineer)
            X_fe = fe.fit_transform(_ensure_raw_df(X), y)
            self.feature_engineer_ = fe
        else:
            self.feature_engineer_ = None
            X_fe = X

        X_arr = _ensure_feature_array(X_fe)
        self.mean_ = X_arr.mean(axis=0)
        std = X_arr.std(axis=0)
        self.scale_ = np.where(std > 1e-12, std, 1.0)
        X_scaled = (X_arr - self.mean_) / self.scale_

        y_np = np.asarray(y)
        if y_np.ndim == 2 and y_np.shape[1] > 1:
            self._is_multilabel = True
            y_fit = y_np.astype(int)
            self.n_targets_ = y_fit.shape[1]
            self.classes_ = [np.array([0, 1], dtype=int) for _ in range(self.n_targets_)]
        else:
            self._is_multilabel = False
            y_fit = y_np.ravel()
            self.classes_ = np.unique(y_fit)
            self.n_targets_ = 1

        sw = np.asarray(sample_weight, dtype=float) if sample_weight is not None else None
        if self.n_jobs != 1 and self.n_estimators > 1:
            fitted = Parallel(n_jobs=self.n_jobs)(
                delayed(self._fit_single_tree)(t, X_scaled, y_fit, sw)
                for t in range(self.n_estimators)
            )
        else:
            fitted = [
                self._fit_single_tree(t, X_scaled, y_fit, sw)
                for t in range(self.n_estimators)
            ]

        self.rotations_ = [pair[0] for pair in fitted]
        self.trees_ = [pair[1] for pair in fitted]
        self.n_features_in_ = X_arr.shape[1]
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        X_scaled = self._transform_input(X)
        n_samples = len(X_scaled)

        if self._is_multilabel:
            probs = np.zeros((n_samples, self.n_targets_), dtype=float)
            for R, tree in zip(self.rotations_, self.trees_):
                X_rot = X_scaled @ R
                raw = tree.predict_proba(X_rot)
                if not isinstance(raw, list):
                    raw = [raw]
                tree_classes = tree.classes_
                for j in range(self.n_targets_):
                    arr = np.asarray(raw[j], dtype=float)
                    cls_j = [int(c) for c in np.asarray(tree_classes[j]).ravel()]
                    if 1 in cls_j and arr.shape[1] > cls_j.index(1):
                        probs[:, j] += arr[:, cls_j.index(1)]
            probs /= float(len(self.trees_))
            return np.clip(probs, 0.0, 1.0)

        # Single-output / multi-class LP mode with rare-class alignment
        n_classes = len(self.classes_)
        class_to_idx = {c: i for i, c in enumerate(self.classes_)}
        probs = np.zeros((n_samples, n_classes), dtype=float)
        for R, tree in zip(self.rotations_, self.trees_):
            X_rot = X_scaled @ R
            raw = np.asarray(tree.predict_proba(X_rot), dtype=float)
            for local_i, c in enumerate(tree.classes_):
                if c in class_to_idx and local_i < raw.shape[1]:
                    probs[:, class_to_idx[c]] += raw[:, local_i]
        probs /= float(len(self.trees_))
        return np.clip(probs, 0.0, 1.0)

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        if self._is_multilabel:
            return (probs >= float(self.threshold)).astype(int)
        return self.classes_[np.argmax(probs, axis=1)]


class _ObliqueNode:
    __slots__ = ("is_leaf", "pred", "weights", "threshold", "left", "right")

    def __init__(
        self,
        is_leaf: bool,
        pred: np.ndarray | None = None,
        weights: np.ndarray | None = None,
        threshold: float = 0.0,
        left: "_ObliqueNode | None" = None,
        right: "_ObliqueNode | None" = None,
    ) -> None:
        self.is_leaf = is_leaf
        self.pred = pred
        self.weights = weights
        self.threshold = threshold
        self.left = left
        self.right = right


class ObliqueRandomForestClassifier(BaseEstimator, ClassifierMixin):
    """Multi-output Oblique Random Forest with sparse + Ridge-guided node splits."""

    def __init__(
        self,
        n_estimators: int = 100,
        n_projections: int = 16,
        k_proj: int = 3,
        include_axis: bool = True,
        use_ridge_proj: bool = True,
        max_depth: int | None = 16,
        min_samples_split: int = 4,
        min_samples_leaf: int = 1,
        bootstrap: bool = True,
        max_samples: float | None = 0.85,
        feature_engineer: Any | None = None,
        random_state: int = RANDOM_SEED,
        n_jobs: int = -1,
        threshold: float = 0.5,
    ) -> None:
        self.n_estimators = n_estimators
        self.n_projections = n_projections
        self.k_proj = k_proj
        self.include_axis = include_axis
        self.use_ridge_proj = use_ridge_proj
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.bootstrap = bootstrap
        self.max_samples = max_samples
        self.feature_engineer = feature_engineer
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.threshold = threshold

    def _transform_input(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if self.feature_engineer_ is not None:
            X_fe = self.feature_engineer_.transform(_ensure_raw_df(X))
        else:
            X_fe = X
        X_arr = _ensure_feature_array(X_fe)
        return (X_arr - self.mean_) / self.scale_

    def _build_node(
        self,
        X: np.ndarray,
        Y_onehot: np.ndarray,
        w: np.ndarray,
        depth: int,
        rng: np.random.Generator,
    ) -> _ObliqueNode:
        n_node, n_features = X.shape
        w_sum = float(w.sum())
        if w_sum <= 0.0:
            pred = Y_onehot.mean(axis=0)
        else:
            pred = (Y_onehot * w[:, None]).sum(axis=0) / w_sum

        # Purity / stopping checks
        max_d = self.max_depth if self.max_depth is not None else 64
        is_pure = bool(np.all(np.max(Y_onehot, axis=0) == np.min(Y_onehot, axis=0)))
        if (
            depth >= max_d
            or n_node < max(2, int(self.min_samples_split))
            or n_node < 2 * max(1, int(self.min_samples_leaf))
            or is_pure
        ):
            return _ObliqueNode(is_leaf=True, pred=pred)

        # Build candidate projection matrix W_cand: (n_features, m_cand)
        cols_list: list[np.ndarray] = []
        k_eff = min(n_features, max(2, int(self.k_proj)))
        if self.n_projections > 0:
            W_sparse = np.zeros((n_features, self.n_projections), dtype=float)
            for p_i in range(self.n_projections):
                idx = rng.choice(n_features, size=k_eff, replace=False)
                vals = rng.normal(size=k_eff)
                norm = float(np.linalg.norm(vals))
                if norm > 1e-12:
                    W_sparse[idx, p_i] = vals / norm
            cols_list.append(W_sparse)

        if self.include_axis:
            n_ax = min(n_features, max(4, int(np.sqrt(n_features))))
            ax_idx = rng.choice(n_features, size=n_ax, replace=False)
            W_ax = np.zeros((n_features, n_ax), dtype=float)
            for i_ax, f_i in enumerate(ax_idx):
                W_ax[f_i, i_ax] = 1.0
            cols_list.append(W_ax)

        if self.use_ridge_proj and n_node >= 8:
            # Pick a random non-constant target column to compute a Ridge oblique direction
            col_vars = np.var(Y_onehot, axis=0)
            active_y = np.where(col_vars > 1e-12)[0]
            if len(active_y) > 0:
                j_target = int(rng.choice(active_y))
                ridge = Ridge(alpha=1.0, fit_intercept=True)
                ridge.fit(X, Y_onehot[:, j_target], sample_weight=w)
                coef = np.asarray(ridge.coef_, dtype=float).ravel()
                norm = float(np.linalg.norm(coef))
                if norm > 1e-12:
                    cols_list.append((coef / norm)[:, None])

        if not cols_list:
            return _ObliqueNode(is_leaf=True, pred=pred)

        W_all = np.hstack(cols_list)
        Z = X @ W_all  # (n_node, m_cand)

        total_y = (Y_onehot * w[:, None]).sum(axis=0)  # (L,)
        # Parent weighted Gini sum: sum_j 2 * p_j * (1 - p_j) * w_sum
        p_par = total_y / max(w_sum, 1e-12)
        parent_imp = float(np.sum(2.0 * p_par * (1.0 - p_par)) * w_sum)

        best_imp = parent_imp - 1e-9
        best_w: np.ndarray | None = None
        best_thresh = 0.0
        min_leaf = max(1, int(self.min_samples_leaf))

        for c_i in range(Z.shape[1]):
            z_col = Z[:, c_i]
            order = np.argsort(z_col, kind="mergesort")
            z_sorted = z_col[order]
            if z_sorted[-1] - z_sorted[0] <= 1e-12:
                continue

            w_sorted = w[order]
            y_sorted_w = Y_onehot[order] * w_sorted[:, None]

            w_left = np.cumsum(w_sorted)[:-1]
            w_right = w_sum - w_left
            y_left = np.cumsum(y_sorted_w, axis=0)[:-1]
            y_right = total_y[None, :] - y_left

            # Valid split indices: distinct z values and >= min_leaf samples on each side
            distinct = z_sorted[1:] > z_sorted[:-1] + 1e-12
            valid = distinct.copy()
            if min_leaf > 1:
                valid[: min_leaf - 1] = False
                valid[n_node - min_leaf :] = False
            valid &= (w_left > 1e-12) & (w_right > 1e-12)

            if not np.any(valid):
                continue

            # Gini(S) * w(S) = sum_j 2 * y_j * (w_s - y_j) / w_s
            imp_left = np.sum(
                2.0 * y_left * (w_left[:, None] - y_left) / np.maximum(w_left[:, None], 1e-12),
                axis=1,
            )
            imp_right = np.sum(
                2.0 * y_right * (w_right[:, None] - y_right) / np.maximum(w_right[:, None], 1e-12),
                axis=1,
            )
            total_child_imp = np.where(valid, imp_left + imp_right, np.inf)
            split_pos = int(np.argmin(total_child_imp))
            cand_imp = float(total_child_imp[split_pos])
            if cand_imp < best_imp:
                best_imp = cand_imp
                best_w = W_all[:, c_i]
                best_thresh = 0.5 * float(z_sorted[split_pos] + z_sorted[split_pos + 1])

        if best_w is None:
            return _ObliqueNode(is_leaf=True, pred=pred)

        proj_vals = X @ best_w
        left_mask = proj_vals <= best_thresh
        right_mask = ~left_mask
        if not np.any(left_mask) or not np.any(right_mask):
            return _ObliqueNode(is_leaf=True, pred=pred)

        left_node = self._build_node(
            X[left_mask], Y_onehot[left_mask], w[left_mask], depth + 1, rng
        )
        right_node = self._build_node(
            X[right_mask], Y_onehot[right_mask], w[right_mask], depth + 1, rng
        )
        return _ObliqueNode(
            is_leaf=False,
            weights=best_w,
            threshold=best_thresh,
            left=left_node,
            right=right_node,
        )

    def _predict_tree(self, node: _ObliqueNode, X: np.ndarray) -> np.ndarray:
        n = len(X)
        if node.is_leaf:
            return np.tile(node.pred[None, :], (n, 1))
        out = np.empty((n, len(self._pred_dim_template)), dtype=float)
        go_left = (X @ node.weights) <= node.threshold
        if np.any(go_left):
            out[go_left] = self._predict_tree(node.left, X[go_left])
        if np.any(~go_left):
            out[~go_left] = self._predict_tree(node.right, X[~go_left])
        return out

    def _fit_single_tree(
        self,
        tree_idx: int,
        X_scaled: np.ndarray,
        Y_onehot: np.ndarray,
        sw: np.ndarray,
    ) -> _ObliqueNode:
        n_samples = len(X_scaled)
        rng = np.random.default_rng(int(self.random_state) + tree_idx * 31)
        if self.bootstrap:
            m_sub = (
                max(2, int(round(float(self.max_samples) * n_samples)))
                if self.max_samples is not None
                else n_samples
            )
            idx = rng.choice(n_samples, size=m_sub, replace=True)
            return self._build_node(X_scaled[idx], Y_onehot[idx], sw[idx], 0, rng)
        return self._build_node(X_scaled, Y_onehot, sw, 0, rng)

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.DataFrame | np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "ObliqueRandomForestClassifier":
        if self.feature_engineer is not None:
            fe = clone(self.feature_engineer)
            X_fe = fe.fit_transform(_ensure_raw_df(X), y)
            self.feature_engineer_ = fe
        else:
            self.feature_engineer_ = None
            X_fe = X

        X_arr = _ensure_feature_array(X_fe)
        self.mean_ = X_arr.mean(axis=0)
        std = X_arr.std(axis=0)
        self.scale_ = np.where(std > 1e-12, std, 1.0)
        X_scaled = (X_arr - self.mean_) / self.scale_

        y_np = np.asarray(y)
        if y_np.ndim == 2 and y_np.shape[1] > 1:
            self._is_multilabel = True
            Y_onehot = y_np.astype(float)
            self.n_targets_ = Y_onehot.shape[1]
            self.classes_ = [np.array([0, 1], dtype=int) for _ in range(self.n_targets_)]
        else:
            self._is_multilabel = False
            y_flat = y_np.ravel()
            self.classes_ = np.unique(y_flat)
            class_to_i = {c: i for i, c in enumerate(self.classes_)}
            Y_onehot = np.zeros((len(y_flat), len(self.classes_)), dtype=float)
            for row_i, val in enumerate(y_flat):
                Y_onehot[row_i, class_to_i[val]] = 1.0
            self.n_targets_ = 1

        self._pred_dim_template = np.zeros(Y_onehot.shape[1], dtype=float)
        sw = (
            np.asarray(sample_weight, dtype=float)
            if sample_weight is not None
            else np.ones(len(X_scaled), dtype=float)
        )

        if self.n_jobs != 1 and self.n_estimators > 1:
            self.trees_ = Parallel(n_jobs=self.n_jobs)(
                delayed(self._fit_single_tree)(t, X_scaled, Y_onehot, sw)
                for t in range(self.n_estimators)
            )
        else:
            self.trees_ = [
                self._fit_single_tree(t, X_scaled, Y_onehot, sw)
                for t in range(self.n_estimators)
            ]
        self.n_features_in_ = X_arr.shape[1]
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        X_scaled = self._transform_input(X)
        preds = np.zeros((len(X_scaled), len(self._pred_dim_template)), dtype=float)
        for tree in self.trees_:
            preds += self._predict_tree(tree, X_scaled)
        preds /= float(len(self.trees_))
        return np.clip(preds, 0.0, 1.0)

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        if self._is_multilabel:
            return (probs >= float(self.threshold)).astype(int)
        return self.classes_[np.argmax(probs, axis=1)]


# ---------------------------------------------------------------------------
# A5: Deep Forest / gcForest (CascadeForestClassifier)
# ---------------------------------------------------------------------------


class _ActiveColumnForest(BaseEstimator, ClassifierMixin):
    """Wrap RF/ET with active-column slicing so oob_score=True never hits constant cols."""

    def __init__(self, estimator: Any) -> None:
        self.estimator = estimator

    def fit(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "_ActiveColumnForest":
        Y_arr = np.asarray(Y, dtype=int)
        self.n_targets_ = Y_arr.shape[1]
        n = len(Y_arr)
        pos_counts = Y_arr.sum(axis=0)
        self.active_cols_ = np.where((pos_counts > 0) & (pos_counts < n))[0]
        self.always_pos_cols_ = np.where(pos_counts == n)[0]

        if len(self.active_cols_) == 0:
            self.fitted_estimator_ = None
            return self

        Y_sub = Y_arr[:, self.active_cols_]
        if Y_sub.shape[1] == 1:
            Y_sub_fit = Y_sub.ravel()
        else:
            Y_sub_fit = Y_sub

        est = clone(self.estimator)
        _fit_estimator_with_sw(est, X, Y_sub_fit, sample_weight=sample_weight)
        self.fitted_estimator_ = est
        self._Y_sub_ref = Y_sub
        return self

    def get_oob_probs(self) -> np.ndarray:
        n = len(self._Y_sub_ref) if hasattr(self, "_Y_sub_ref") else 0
        out = np.zeros((n, self.n_targets_), dtype=float)
        if len(self.always_pos_cols_) > 0:
            out[:, self.always_pos_cols_] = 1.0
        if self.fitted_estimator_ is None or len(self.active_cols_) == 0:
            return out
        oob_sub = _extract_oob_multilabel_probs(self.fitted_estimator_, self._Y_sub_ref)
        out[:, self.active_cols_] = oob_sub
        return out

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        n = len(X)
        out = np.zeros((n, self.n_targets_), dtype=float)
        if len(self.always_pos_cols_) > 0:
            out[:, self.always_pos_cols_] = 1.0
        if self.fitted_estimator_ is None or len(self.active_cols_) == 0:
            return out
        if len(self.active_cols_) == 1:
            raw = np.asarray(self.fitted_estimator_.predict_proba(X), dtype=float)
            cls_list = list(getattr(self.fitted_estimator_, "classes_", [0, 1]))
            if 1 in cls_list and raw.shape[1] > cls_list.index(1):
                out[:, self.active_cols_[0]] = raw[:, cls_list.index(1)]
        else:
            sub_p = extract_positive_probs(self.fitted_estimator_, X)
            out[:, self.active_cols_] = sub_p
        return np.clip(out, 0.0, 1.0)


class CascadeForestClassifier(BaseEstimator, ClassifierMixin):
    """gcForest-style Multi-Layer Cascade Forest with rare-class OOB & early stopping."""

    def __init__(
        self,
        n_layers_max: int = 5,
        patience: int = 1,
        n_estimators_per_forest: int = 100,
        n_cv_folds: int = 5,
        use_oob: bool = False,
        feature_engineer: Any | None = None,
        random_state: int = RANDOM_SEED,
        n_jobs: int = -1,
        threshold: float = 0.5,
    ) -> None:
        self.n_layers_max = n_layers_max
        self.patience = patience
        self.n_estimators_per_forest = n_estimators_per_forest
        self.n_cv_folds = n_cv_folds
        self.use_oob = use_oob
        self.feature_engineer = feature_engineer
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.threshold = threshold

    def _make_layer_templates(self, layer_idx: int, use_oob_mode: bool) -> list[Any]:
        seed_base = int(self.random_state) + layer_idx * 100
        return [
            RandomForestClassifier(
                n_estimators=self.n_estimators_per_forest,
                max_features="sqrt",
                bootstrap=True,
                oob_score=use_oob_mode,
                random_state=seed_base + 1,
                n_jobs=self.n_jobs,
            ),
            RandomForestClassifier(
                n_estimators=self.n_estimators_per_forest,
                max_features=0.35,
                bootstrap=True,
                oob_score=use_oob_mode,
                random_state=seed_base + 2,
                n_jobs=self.n_jobs,
            ),
            ExtraTreesClassifier(
                n_estimators=self.n_estimators_per_forest,
                max_features="sqrt",
                bootstrap=True,
                oob_score=use_oob_mode,
                random_state=seed_base + 3,
                n_jobs=self.n_jobs,
            ),
            ExtraTreesClassifier(
                n_estimators=self.n_estimators_per_forest,
                max_features=0.35,
                bootstrap=True,
                oob_score=use_oob_mode,
                random_state=seed_base + 4,
                n_jobs=self.n_jobs,
            ),
        ]

    def _min_class_count(self, Y_arr: np.ndarray) -> int:
        pos = Y_arr.sum(axis=0)
        neg = len(Y_arr) - pos
        non_zero = np.concatenate([pos[pos > 0], neg[neg > 0]])
        return int(np.min(non_zero)) if len(non_zero) > 0 else 0

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.DataFrame | np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "CascadeForestClassifier":
        if self.feature_engineer is not None:
            fe = clone(self.feature_engineer)
            X_fe = fe.fit_transform(_ensure_raw_df(X), y)
            self.feature_engineer_ = fe
        else:
            self.feature_engineer_ = None
            X_fe = X

        X_base = _ensure_feature_array(X_fe)
        Y_arr = _ensure_target_arr(y)
        self.n_targets_ = Y_arr.shape[1]
        self.classes_ = [np.array([0, 1], dtype=int) for _ in range(self.n_targets_)]
        sw = np.asarray(sample_weight, dtype=float) if sample_weight is not None else None

        min_cls = self._min_class_count(Y_arr)
        # Rare-class guard: if min_class_count < n_cv_folds (or use_oob=True), use OOB
        use_oob_mode = bool(self.use_oob or min_cls < self.n_cv_folds or len(X_base) < 25)

        cv_splits: list[tuple[np.ndarray, np.ndarray]] = []
        if not use_oob_mode:
            mskf = MultilabelStratifiedKFold(
                n_splits=self.n_cv_folds, shuffle=True, random_state=self.random_state
            )
            cv_splits = [
                (np.asarray(tr, dtype=int), np.asarray(va, dtype=int))
                for tr, va in mskf.split(X_base, Y_arr)
            ]

        self.layers_: list[list[_ActiveColumnForest]] = []
        self.layer_scores_: list[float] = []
        X_curr = X_base
        best_score = -1.0
        best_layer_idx = 0
        no_improve = 0

        for layer_idx in range(self.n_layers_max):
            templates = self._make_layer_templates(layer_idx, use_oob_mode=True)
            layer_forests: list[_ActiveColumnForest] = []
            oof_blocks: list[np.ndarray] = []

            if use_oob_mode:
                for tmpl in templates:
                    acf = _ActiveColumnForest(tmpl)
                    acf.fit(X_curr, Y_arr, sample_weight=sw)
                    oof_blocks.append(acf.get_oob_probs())
                    layer_forests.append(acf)
            else:
                for tmpl in templates:
                    oof_p = np.zeros((len(X_curr), self.n_targets_), dtype=float)
                    for tr_i, va_i in cv_splits:
                        acf_cv = _ActiveColumnForest(clone(tmpl).set_params(oob_score=False))
                        sw_tr = sw[tr_i] if sw is not None else None
                        acf_cv.fit(X_curr[tr_i], Y_arr[tr_i], sample_weight=sw_tr)
                        oof_p[va_i] = acf_cv.predict_proba(X_curr[va_i])
                    oof_blocks.append(oof_p)

                    acf_full = _ActiveColumnForest(clone(tmpl).set_params(oob_score=False))
                    acf_full.fit(X_curr, Y_arr, sample_weight=sw)
                    layer_forests.append(acf_full)

            layer_avg_prob = np.mean(oof_blocks, axis=0)
            layer_pred = (layer_avg_prob >= float(self.threshold)).astype(int)
            score = _composite_f1_score(Y_arr, layer_pred)

            self.layers_.append(layer_forests)
            self.layer_scores_.append(float(score))

            if score > best_score + 1e-6:
                best_score = score
                best_layer_idx = layer_idx
                no_improve = 0
            else:
                no_improve += 1
                if no_improve > self.patience:
                    break

            aug_feats = np.hstack(oof_blocks)
            X_curr = np.hstack([X_base, aug_feats])

        # Keep only layers up to the best internal layer
        self.layers_ = self.layers_[: best_layer_idx + 1]
        self.best_layer_idx_ = best_layer_idx
        self.best_score_ = float(best_score)
        self.n_features_in_ = X_base.shape[1]
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if self.feature_engineer_ is not None:
            X_fe = self.feature_engineer_.transform(_ensure_raw_df(X))
        else:
            X_fe = X
        X_base = _ensure_feature_array(X_fe)
        X_curr = X_base

        layer_probs: list[np.ndarray] = []
        for layer_forests in self.layers_:
            layer_probs = [f.predict_proba(X_curr) for f in layer_forests]
            X_curr = np.hstack([X_base, np.hstack(layer_probs)])

        avg_prob = np.mean(layer_probs, axis=0)
        return np.clip(avg_prob, 0.0, 1.0)

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) >= float(self.threshold)).astype(int)


# ---------------------------------------------------------------------------
# A6: 23-Class Label Powerset Hybrid Non-Empty Decoding
# ---------------------------------------------------------------------------


class LabelPowersetHybridClassifier(BaseEstimator, ClassifierMixin):
    """23-class Label Powerset + marginal probability blend & non-empty decoding."""

    def __init__(
        self,
        lp_estimator: Any | None = None,
        marg_estimator: Any | None = None,
        feature_engineer: Any | None = None,
        lam: float = 0.6,
        threshold: float | np.ndarray = 0.5,
        empty_conf_thresh: float = 0.5,
        rescue_mode: Literal["top1_marginal", "top_lp"] = "top1_marginal",
        random_state: int = RANDOM_SEED,
    ) -> None:
        self.lp_estimator = lp_estimator
        self.marg_estimator = marg_estimator
        self.feature_engineer = feature_engineer
        self.lam = lam
        self.threshold = threshold
        self.empty_conf_thresh = empty_conf_thresh
        self.rescue_mode = rescue_mode
        self.random_state = random_state

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.DataFrame | np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "LabelPowersetHybridClassifier":
        if self.feature_engineer is not None:
            fe = clone(self.feature_engineer)
            X_fe = fe.fit_transform(_ensure_raw_df(X), y)
            self.feature_engineer_ = fe
        else:
            self.feature_engineer_ = None
            X_fe = X

        Y_arr = _ensure_target_arr(y)
        self.n_targets_ = Y_arr.shape[1]
        self.classes_ = [np.array([0, 1], dtype=int) for _ in range(self.n_targets_)]

        # Encode observed binary label rows into discrete LP class IDs 0..C_fold-1
        combo_map: dict[tuple[int, ...], int] = {}
        combo_rows: list[np.ndarray] = []
        y_lp = np.empty(len(Y_arr), dtype=int)
        for i, row in enumerate(Y_arr):
            key = tuple(int(v) for v in row)
            if key not in combo_map:
                combo_map[key] = len(combo_rows)
                combo_rows.append(row.astype(float))
            y_lp[i] = combo_map[key]

        self.classes_Y_ = np.vstack(combo_rows)  # (C_fold, n_targets)
        self.n_lp_classes_ = len(combo_rows)
        empty_key = tuple([0] * self.n_targets_)
        self.empty_class_idx_: int | None = combo_map.get(empty_key, None)

        lp_est = (
            clone(self.lp_estimator)
            if self.lp_estimator is not None
            else RandomForestClassifier(
                n_estimators=200,
                max_features="sqrt",
                random_state=self.random_state,
                n_jobs=-1,
            )
        )
        marg_est = (
            clone(self.marg_estimator)
            if self.marg_estimator is not None
            else RandomForestClassifier(
                n_estimators=200,
                max_features="sqrt",
                random_state=self.random_state,
                n_jobs=-1,
            )
        )

        sw = np.asarray(sample_weight, dtype=float) if sample_weight is not None else None
        _fit_estimator_with_sw(lp_est, X_fe, y_lp, sample_weight=sw)
        _fit_estimator_with_sw(marg_est, X_fe, Y_arr, sample_weight=sw)
        self.lp_estimator_ = lp_est
        self.marg_estimator_ = marg_est
        return self

    def _transform_X(self, X: pd.DataFrame | np.ndarray) -> Any:
        if self.feature_engineer_ is not None:
            return self.feature_engineer_.transform(_ensure_raw_df(X))
        return X

    def _predict_lp_probs(self, X_fe: Any) -> np.ndarray:
        raw_lp = np.asarray(self.lp_estimator_.predict_proba(X_fe), dtype=float)
        est_classes = np.asarray(getattr(self.lp_estimator_, "classes_", np.arange(self.n_lp_classes_)))
        aligned = np.zeros((len(X_fe), self.n_lp_classes_), dtype=float)
        for local_i, c in enumerate(est_classes):
            c_int = int(c)
            if 0 <= c_int < self.n_lp_classes_ and local_i < raw_lp.shape[1]:
                aligned[:, c_int] = raw_lp[:, local_i]
        row_sums = aligned.sum(axis=1, keepdims=True)
        aligned = np.divide(
            aligned, row_sums, out=np.full_like(aligned, 1.0 / self.n_lp_classes_), where=row_sums > 1e-12
        )
        return aligned

    def predict_components(
        self, X: pd.DataFrame | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (P_hyb, P_marg, P_lp_marg, P_lp)."""
        X_fe = self._transform_X(X)
        P_marg = np.clip(extract_positive_probs(self.marg_estimator_, X_fe), 0.0, 1.0)
        P_lp = self._predict_lp_probs(X_fe)
        P_lp_marg = np.clip(P_lp @ self.classes_Y_, 0.0, 1.0)
        lam = float(self.lam)
        P_hyb = np.clip(lam * P_marg + (1.0 - lam) * P_lp_marg, 0.0, 1.0)
        return P_hyb, P_marg, P_lp_marg, P_lp

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        P_hyb, _, _, _ = self.predict_components(X)
        return P_hyb

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        P_hyb, _, _, P_lp = self.predict_components(X)
        thresh = np.asarray(self.threshold, dtype=float)
        if thresh.ndim == 0:
            Y_pred = (P_hyb >= float(thresh)).astype(int)
        else:
            Y_pred = (P_hyb >= thresh[None, :]).astype(int)

        empty_mask = Y_pred.sum(axis=1) == 0
        if not np.any(empty_mask):
            return Y_pred

        for i in np.where(empty_mask)[0]:
            p_empty = (
                float(P_lp[i, self.empty_class_idx_])
                if self.empty_class_idx_ is not None
                else 0.0
            )
            if p_empty < float(self.empty_conf_thresh):
                if self.rescue_mode == "top_lp":
                    scores = P_lp[i].copy()
                    if self.empty_class_idx_ is not None:
                        scores[self.empty_class_idx_] = -1.0
                    if np.max(scores) > 0.0:
                        best_c = int(np.argmax(scores))
                        Y_pred[i] = self.classes_Y_[best_c].astype(int)
                    else:
                        Y_pred[i, int(np.argmax(P_hyb[i]))] = 1
                else:
                    Y_pred[i, int(np.argmax(P_hyb[i]))] = 1

        return Y_pred


# ---------------------------------------------------------------------------
# A7: RF Leaf Proximity Refinement (RFProximityRefiner)
# ---------------------------------------------------------------------------


class RFProximityRefiner(BaseEstimator, ClassifierMixin):
    """Smooth RF probabilities using leaf-cooccurrence proximity to training samples."""

    def __init__(
        self,
        base_estimator: Any | None = None,
        feature_engineer: Any | None = None,
        beta: float = 0.15,
        top_k: int | None = 15,
        power: float = 2.0,
        random_state: int = RANDOM_SEED,
        threshold: float = 0.5,
    ) -> None:
        self.base_estimator = base_estimator
        self.feature_engineer = feature_engineer
        self.beta = beta
        self.top_k = top_k
        self.power = power
        self.random_state = random_state
        self.threshold = threshold

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.DataFrame | np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "RFProximityRefiner":
        if self.feature_engineer is not None:
            fe = clone(self.feature_engineer)
            X_fe = fe.fit_transform(_ensure_raw_df(X), y)
            self.feature_engineer_ = fe
        else:
            self.feature_engineer_ = None
            X_fe = X

        Y_arr = _ensure_target_arr(y)
        self.n_targets_ = Y_arr.shape[1]
        self.classes_ = [np.array([0, 1], dtype=int) for _ in range(self.n_targets_)]

        est = (
            clone(self.base_estimator)
            if self.base_estimator is not None
            else RandomForestClassifier(
                n_estimators=200,
                max_features="sqrt",
                random_state=self.random_state,
                n_jobs=-1,
            )
        )
        sw = np.asarray(sample_weight, dtype=float) if sample_weight is not None else None
        _fit_estimator_with_sw(est, X_fe, Y_arr, sample_weight=sw)
        if not hasattr(est, "apply"):
            raise ValueError("RFProximityRefiner base_estimator must implement .apply(X).")

        self.estimator_ = est
        self.X_leaves_tr_ = np.asarray(est.apply(X_fe), dtype=np.int32)
        self.Y_tr_ = Y_arr.astype(float)
        return self

    def _compute_proximity_probs(self, X_fe: Any, chunk_size: int = 64) -> np.ndarray:
        leaves_ev = np.asarray(self.estimator_.apply(X_fe), dtype=np.int32)
        n_ev = leaves_ev.shape[0]
        n_tr = self.X_leaves_tr_.shape[0]
        out = np.zeros((n_ev, self.n_targets_), dtype=float)

        for start in range(0, n_ev, chunk_size):
            end = min(n_ev, start + chunk_size)
            # Shape: (chunk, n_tr, n_trees) -> mean over trees
            sim = (
                leaves_ev[start:end, None, :] == self.X_leaves_tr_[None, :, :]
            ).mean(axis=2, dtype=float)
            if float(self.power) != 1.0:
                sim = np.power(sim, float(self.power))

            if self.top_k is not None and 0 < int(self.top_k) < n_tr:
                k = int(self.top_k)
                part_idx = np.argpartition(sim, -k, axis=1)[:, -k:]
                mask = np.zeros_like(sim, dtype=bool)
                rows = np.arange(end - start)[:, None]
                mask[rows, part_idx] = True
                sim = np.where(mask, sim, 0.0)

            row_sums = sim.sum(axis=1, keepdims=True)
            sim_norm = np.divide(
                sim,
                row_sums,
                out=np.full_like(sim, 1.0 / max(1, n_tr)),
                where=row_sums > 1e-12,
            )
            out[start:end] = sim_norm @ self.Y_tr_

        return np.clip(out, 0.0, 1.0)

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if self.feature_engineer_ is not None:
            X_fe = self.feature_engineer_.transform(_ensure_raw_df(X))
        else:
            X_fe = X

        p_rf = np.clip(extract_positive_probs(self.estimator_, X_fe), 0.0, 1.0)
        beta = float(self.beta)
        if beta <= 0.0:
            return p_rf
        p_prox = self._compute_proximity_probs(X_fe)
        return np.clip((1.0 - beta) * p_rf + beta * p_prox, 0.0, 1.0)

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) >= float(self.threshold)).astype(int)


# ---------------------------------------------------------------------------
# A8: Secondary Polymorph Refinement (beta-quartz s.s. vs beta-spodumene)
# ---------------------------------------------------------------------------


class PolymorphRefiner(BaseEstimator, ClassifierMixin):
    """Two-stage refiner targeting ``beta-quartz s.s.`` vs ``beta-spodumene``."""

    _requires_full_targets = True

    def __init__(
        self,
        stage1_estimator: Any | None = None,
        feature_engineer: Any | None = None,
        stage2_estimator: Any | None = None,
        gamma: float = 0.35,
        n_inner_splits: int = 5,
        p_drop: float = 0.0,
        copy_weight: float = 0.5,
        comp_weight_alpha: float = 0.0,
        random_state: int = RANDOM_SEED,
        threshold: float = 0.5,
    ) -> None:
        self.stage1_estimator = stage1_estimator
        self.feature_engineer = feature_engineer
        self.stage2_estimator = stage2_estimator
        self.gamma = gamma
        self.n_inner_splits = n_inner_splits
        self.p_drop = p_drop
        self.copy_weight = copy_weight
        self.comp_weight_alpha = comp_weight_alpha
        self.random_state = random_state
        self.threshold = threshold

    def _extract_stage2_features(
        self, X_raw: pd.DataFrame, p_s1_pair: np.ndarray
    ) -> np.ndarray:
        dom = compute_domain_descriptors(X_raw)
        cols = [
            "ratio_SiO2_Al2O3_mol",
            "ratio_Li2O_Al2O3_mol",
            "stoich_dist_beta_spodumene",
            "stoich_dist_eucryptite",
            "non_las_oxides_mol",
            "optical_basicity",
            "delta_T",
            "is_ht_missing",
        ]
        ht_vals = X_raw[HEAT_TREATMENT_COLS].to_numpy(dtype=float)
        dom_vals = dom[cols].to_numpy(dtype=float)
        return np.hstack([p_s1_pair, ht_vals, dom_vals])

    def _build_stage1_fe(self) -> Any:
        return (
            clone(self.feature_engineer)
            if self.feature_engineer is not None
            else GlassCeramicFeatureEngineerV2(feature_set="wt_norm_31_regime")
        )

    def _build_stage1_est(self) -> Any:
        return (
            clone(self.stage1_estimator)
            if self.stage1_estimator is not None
            else RandomForestClassifier(
                n_estimators=200,
                max_features="sqrt",
                random_state=self.random_state,
                n_jobs=-1,
            )
        )

    def _fit_stage1_fold(
        self,
        X_tr_raw: pd.DataFrame,
        Y_tr_arr: np.ndarray,
        fold_seed: int,
        sample_weight: np.ndarray | None = None,
    ) -> tuple[Any, Any]:
        X_aug, Y_aug_df, drop_sw = apply_ht_dropout_raw(
            X_tr_raw,
            Y_tr_arr,
            p_drop=self.p_drop,
            random_state=fold_seed,
            copy_weight=self.copy_weight,
            use_sample_weight=True,
        )
        sw = drop_sw
        if sample_weight is not None:
            if len(X_aug) > len(X_tr_raw):
                sw_ext = np.concatenate(
                    [sample_weight, np.ones(len(X_aug) - len(X_tr_raw), dtype=float)]
                )
            else:
                sw_ext = sample_weight
            sw = sw_ext if sw is None else (sw * sw_ext)
        if self.comp_weight_alpha > 0.0:
            comp_sw = compute_inverse_composition_weights(
                X_aug, alpha=self.comp_weight_alpha
            )
            sw = comp_sw if sw is None else (sw * comp_sw)
        if sw is not None and float(np.mean(sw)) > 0.0:
            sw = sw / float(np.mean(sw))

        fe = self._build_stage1_fe()
        X_fe = fe.fit_transform(X_aug, Y_aug_df)
        est = self._build_stage1_est()
        _fit_estimator_with_sw(est, X_fe, Y_aug_df.to_numpy(dtype=int), sample_weight=sw)
        return fe, est

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.DataFrame | np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "PolymorphRefiner":
        X_raw = _ensure_raw_df(X).reset_index(drop=True)
        Y_arr = _ensure_target_arr(y)
        self.n_targets_ = Y_arr.shape[1]
        self.classes_ = [np.array([0, 1], dtype=int) for _ in range(self.n_targets_)]
        self.idx_bq_ = TARGET_COLS.index("β-quartz s.s.")
        self.idx_bs_ = TARGET_COLS.index("β-spodumene")

        sw_orig = (
            np.asarray(sample_weight, dtype=float)
            if sample_weight is not None
            else None
        )

        # 1. Generate leak-free inner-CV Stage-1 OOF probabilities
        oof_s1 = np.zeros((len(X_raw), self.n_targets_), dtype=float)
        n_splits = min(int(self.n_inner_splits), max(2, len(X_raw) // 5))
        if len(X_raw) >= 10 and n_splits >= 2:
            mskf = MultilabelStratifiedKFold(
                n_splits=n_splits, shuffle=True, random_state=self.random_state
            )
            for fold_i, (tr_i, va_i) in enumerate(mskf.split(X_raw, Y_arr)):
                sw_tr = sw_orig[tr_i] if sw_orig is not None else None
                fe_i, est_i = self._fit_stage1_fold(
                    X_raw.iloc[tr_i],
                    Y_arr[tr_i],
                    fold_seed=int(self.random_state) + fold_i + 1,
                    sample_weight=sw_tr,
                )
                X_va_fe = fe_i.transform(X_raw.iloc[va_i])
                oof_s1[va_i] = extract_positive_probs(est_i, X_va_fe)
        else:
            fe_0, est_0 = self._fit_stage1_fold(
                X_raw, Y_arr, fold_seed=int(self.random_state), sample_weight=sw_orig
            )
            oof_s1 = extract_positive_probs(est_0, fe_0.transform(X_raw))

        # 2. Fit Stage-2 4-class polymorph classifier on multi-component samples
        mc_mask = _get_multicomponent_mask_from_raw(X_raw)
        if np.any(mc_mask):
            X_mc_raw = X_raw.iloc[mc_mask].reset_index(drop=True)
            Y_mc = Y_arr[mc_mask]
            oof_mc_pair = oof_s1[mc_mask][:, [self.idx_bq_, self.idx_bs_]]

            # Also include HT-masked copies in Stage-2 when p_drop > 0 so Regime A0 is aligned
            if self.p_drop > 0.0:
                X_mc_aug, Y_mc_aug_df, sw_s2 = apply_ht_dropout_raw(
                    X_mc_raw,
                    Y_mc,
                    p_drop=self.p_drop,
                    random_state=self.random_state + 77,
                    copy_weight=self.copy_weight,
                    use_sample_weight=True,
                )
                n_extra = len(X_mc_aug) - len(X_mc_raw)
                if n_extra > 0:
                    # Match the dropped rows' OOF Stage-1 probs by reusing HT-masked Stage-1 OOF or mean
                    rng = np.random.default_rng(self.random_state + 77)
                    flags_mc = compute_regime_flags(X_mc_raw)
                    ht_pres = np.where(flags_mc["is_ht_missing"].to_numpy() < 0.5)[0]
                    if len(ht_pres) > 0:
                        chosen = np.sort(
                            rng.choice(ht_pres, size=min(n_extra, len(ht_pres)), replace=False)
                        )
                        oof_pair_aug = np.vstack([oof_mc_pair, oof_mc_pair[chosen]])
                    else:
                        oof_pair_aug = oof_mc_pair
                        X_mc_aug = X_mc_raw
                        Y_mc_aug_df = pd.DataFrame(Y_mc)
                        sw_s2 = None
                else:
                    oof_pair_aug = oof_mc_pair
                Y_mc_use = Y_mc_aug_df.to_numpy(dtype=int)
            else:
                X_mc_aug = X_mc_raw
                oof_pair_aug = oof_mc_pair
                Y_mc_use = Y_mc
                sw_s2 = None

            X_s2 = self._extract_stage2_features(X_mc_aug, oof_pair_aug)
            y_poly = Y_mc_use[:, self.idx_bq_] + 2 * Y_mc_use[:, self.idx_bs_]
            uniq_poly = np.unique(y_poly)
            if len(uniq_poly) >= 2:
                s2_est = (
                    clone(self.stage2_estimator)
                    if self.stage2_estimator is not None
                    else RandomForestClassifier(
                        n_estimators=200,
                        max_features="sqrt",
                        class_weight="balanced",
                        random_state=self.random_state,
                        n_jobs=-1,
                    )
                )
                _fit_estimator_with_sw(s2_est, X_s2, y_poly, sample_weight=sw_s2)
                self.stage2_estimator_ = s2_est
                self._s2_constant_class_ = None
            else:
                self.stage2_estimator_ = None
                self._s2_constant_class_ = int(uniq_poly[0]) if len(uniq_poly) == 1 else 0
        else:
            self.stage2_estimator_ = None
            self._s2_constant_class_ = 0

        # 3. Fit full Stage-1 model on all training data
        self.feature_engineer_, self.stage1_estimator_ = self._fit_stage1_fold(
            X_raw, Y_arr, fold_seed=int(self.random_state), sample_weight=sw_orig
        )
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        X_raw = _ensure_raw_df(X).reset_index(drop=True)
        X_fe = self.feature_engineer_.transform(X_raw)
        P_out = np.clip(
            extract_positive_probs(self.stage1_estimator_, X_fe), 0.0, 1.0
        ).copy()

        gamma = float(self.gamma)
        if gamma <= 0.0:
            return P_out

        mc_mask = _get_multicomponent_mask_from_raw(X_raw)
        if not np.any(mc_mask):
            return P_out

        X_mc_raw = X_raw.iloc[mc_mask].reset_index(drop=True)
        p_s1_pair = P_out[mc_mask][:, [self.idx_bq_, self.idx_bs_]]
        X_s2 = self._extract_stage2_features(X_mc_raw, p_s1_pair)

        P4 = np.zeros((len(X_mc_raw), 4), dtype=float)
        if self.stage2_estimator_ is not None:
            raw_p4 = np.asarray(self.stage2_estimator_.predict_proba(X_s2), dtype=float)
            s2_classes = np.asarray(self.stage2_estimator_.classes_, dtype=int)
            for local_i, c in enumerate(s2_classes):
                if 0 <= int(c) < 4 and local_i < raw_p4.shape[1]:
                    P4[:, int(c)] = raw_p4[:, local_i]
        else:
            P4[:, int(self._s2_constant_class_)] = 1.0

        p_poly_bq = P4[:, 1] + P4[:, 3]
        p_poly_bs = P4[:, 2] + P4[:, 3]
        P_out[mc_mask, self.idx_bq_] = (1.0 - gamma) * p_s1_pair[:, 0] + gamma * p_poly_bq
        P_out[mc_mask, self.idx_bs_] = (1.0 - gamma) * p_s1_pair[:, 1] + gamma * p_poly_bs
        return np.clip(P_out, 0.0, 1.0)

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) >= float(self.threshold)).astype(int)

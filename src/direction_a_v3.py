"""Direction A V3: Pure Random Forest V3 models, HT=0 CompOnly blend, and config factories."""

from __future__ import annotations

import inspect
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier

from src.calibration_v3 import (
    RegimeAwareCalibrator,
    fit_multiseed_calibrator,
    get_regime_masks,
)
from src.config import RANDOM_SEED, RAW_FEATURE_COLS, TARGET_COLS
from src.data_utils import SafeBinaryEstimator
from src.direction_a_models import (
    LabelPowersetHybridClassifier,
    RegimeRoutedForest,
    _BranchTargetAdapter,
    _ensure_feature_array,
    _ensure_raw_df,
    _ensure_target_arr,
)
from src.features_v2 import compute_inverse_composition_weights, compute_regime_flags
from src.features_v3 import (
    GlassCeramicFeatureEngineerV3,
    R2_CURATED_MINPHYS_FEATURES,
    filter_composition_only_descriptors,
    strip_thermal_and_regime_features,
)
from src.metrics import extract_positive_probs

RARE_EXPERT_TARGET_NAMES: tuple[str, ...] = (
    "Keatite",
    "LiAlSi3O8",
    "LiAlSi2O6",
    "KMK",
    "Li2SiO3(LM)",
)

RARE_EXPERT_TARGET_INDICES: tuple[int, ...] = tuple(
    TARGET_COLS.index(name) for name in RARE_EXPERT_TARGET_NAMES
)


class _SampleWeightSafeBinaryEstimator(SafeBinaryEstimator):
    """SafeBinaryEstimator exposing explicit ``sample_weight=None`` for MultiOutputClassifier."""

    def fit(
        self,
        X: Any,
        y: Any,
        sample_weight: np.ndarray | None = None,
        **fit_params: Any,
    ) -> "_SampleWeightSafeBinaryEstimator":
        if sample_weight is not None:
            return super().fit(X, y, sample_weight=sample_weight, **fit_params)  # type: ignore[return-value]
        return super().fit(X, y, **fit_params)  # type: ignore[return-value]


def _supports_sample_weight(estimator: Any) -> bool:
    try:
        sig = inspect.signature(estimator.fit)
        if "sample_weight" in sig.parameters:
            return True
        return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    except (TypeError, ValueError):
        return False


def _fit_with_sw(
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


# ---------------------------------------------------------------------------
# V3 Mechanism 1: Regime-Isolated RF Leaf Proximity Refiner
# ---------------------------------------------------------------------------


class RFProximityRefinerV3(BaseEstimator, ClassifierMixin):
    """Regime-isolated RF leaf proximity smoother respecting HT-dropout sample weights."""

    def __init__(
        self,
        base_estimator: Any | None = None,
        feature_engineer: Any | None = None,
        beta: float = 0.25,
        top_k: int | None = 15,
        power: float = 2.0,
        isolate_by_regime: bool = True,
        use_sample_weight_prox: bool = True,
        n_estimators: int = 200,
        max_features: str | float | int = "sqrt",
        random_state: int = RANDOM_SEED,
        n_jobs: int = -1,
        threshold: float = 0.5,
    ) -> None:
        self.base_estimator = base_estimator
        self.feature_engineer = feature_engineer
        self.beta = beta
        self.top_k = top_k
        self.power = power
        self.isolate_by_regime = isolate_by_regime
        self.use_sample_weight_prox = use_sample_weight_prox
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.threshold = threshold

    def _extract_ternary_mask(
        self,
        X_fe: Any,
        X_orig: pd.DataFrame | np.ndarray | None = None,
    ) -> np.ndarray | None:
        if not self.isolate_by_regime:
            return None
        if isinstance(X_fe, pd.DataFrame) and "is_ternary_phase_diagram" in X_fe.columns:
            return X_fe["is_ternary_phase_diagram"].to_numpy(dtype=float) > 0.5
        if X_orig is not None:
            if isinstance(X_orig, pd.DataFrame) and all(
                c in X_orig.columns for c in RAW_FEATURE_COLS
            ):
                return (
                    compute_regime_flags(X_orig)["is_ternary_phase_diagram"].to_numpy(
                        dtype=float
                    )
                    > 0.5
                )
            if isinstance(X_orig, np.ndarray) and X_orig.ndim == 2 and X_orig.shape[1] == len(RAW_FEATURE_COLS):
                return (
                    compute_regime_flags(X_orig)["is_ternary_phase_diagram"].to_numpy(
                        dtype=float
                    )
                    > 0.5
                )
        return None

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.DataFrame | np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "RFProximityRefinerV3":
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
                n_estimators=int(self.n_estimators),
                max_features=self.max_features,
                random_state=int(self.random_state),
                n_jobs=int(self.n_jobs),
            )
        )
        sw = np.asarray(sample_weight, dtype=float) if sample_weight is not None else None
        _fit_with_sw(est, X_fe, Y_arr, sample_weight=sw)
        if not hasattr(est, "apply"):
            raise ValueError("RFProximityRefinerV3 base_estimator must implement .apply(X).")

        self.estimator_ = est
        self.X_leaves_tr_ = np.asarray(est.apply(X_fe), dtype=np.int32)
        self.Y_tr_ = Y_arr.astype(float)
        self.train_sw_ = (
            np.maximum(sw, 0.0) if (self.use_sample_weight_prox and sw is not None) else None
        )
        self.train_regime_b_ = self._extract_ternary_mask(X_fe, X_orig=X)
        return self

    def _compute_proximity_probs(
        self,
        X_fe: Any,
        X_orig: pd.DataFrame | np.ndarray | None = None,
        chunk_size: int = 64,
    ) -> np.ndarray:
        leaves_ev = np.asarray(self.estimator_.apply(X_fe), dtype=np.int32)
        n_ev = leaves_ev.shape[0]
        n_tr = self.X_leaves_tr_.shape[0]
        out = np.zeros((n_ev, self.n_targets_), dtype=float)
        if n_ev == 0 or n_tr == 0:
            return out

        ev_regime_b = self._extract_ternary_mask(X_fe, X_orig=X_orig)

        for start in range(0, n_ev, chunk_size):
            end = min(n_ev, start + chunk_size)
            sim = (
                leaves_ev[start:end, None, :] == self.X_leaves_tr_[None, :, :]
            ).mean(axis=2, dtype=float)
            if float(self.power) != 1.0:
                sim = np.power(sim, float(self.power))

            if self.train_regime_b_ is not None and ev_regime_b is not None:
                same_regime = ev_regime_b[start:end, None] == self.train_regime_b_[None, :]
                sim_iso = np.where(same_regime, sim, 0.0)
                has_match = np.any(same_regime, axis=1, keepdims=True)
                sim = np.where(has_match, sim_iso, sim)

            if self.top_k is not None and 0 < int(self.top_k) < n_tr:
                k = int(self.top_k)
                part_idx = np.argpartition(sim, -k, axis=1)[:, -k:]
                mask = np.zeros_like(sim, dtype=bool)
                rows = np.arange(end - start)[:, None]
                mask[rows, part_idx] = True
                sim = np.where(mask, sim, 0.0)

            if self.train_sw_ is not None:
                sim = sim * self.train_sw_[None, :]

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
        p_prox = self._compute_proximity_probs(X_fe, X_orig=X)
        return np.clip((1.0 - beta) * p_rf + beta * p_prox, 0.0, 1.0)

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) >= float(self.threshold)).astype(int)


# ---------------------------------------------------------------------------
# V3 Mechanism 2: CompOnlyHTBlendForest (Pure-RF Fix for HT=0 Prior Drift)
# ---------------------------------------------------------------------------


class CompOnlyHTBlendForest(BaseEstimator, ClassifierMixin):
    """Two-regime RF with auxiliary Composition-Only RF blended strictly on Regime_A0.

    - Primary model: ``RegimeRoutedForest`` (Regime A with tuned ``p_drop`` /
      ``copy_weight`` + Regime B clean RF).
    - Auxiliary model: pure-RF trained ONLY on Regime A rows using strictly
      composition-only features (all ``HEAT_TREATMENT_COLS``, regime flags, and
      thermal descriptors explicitly stripped via ``wt_norm_27_componly``).
    - At inference time, ONLY for ``Regime_A0_MultiComp_HT0``
      (``is_ht_missing == 1 & is_ternary_phase_diagram == 0``), blends
      ``P = (1 - w_comp) * P_primary + w_comp * P_componly``.
    """

    _requires_full_targets = True

    def __init__(
        self,
        estimator_a: Any | None = None,
        estimator_b: Any | None = None,
        componly_estimator: Any | None = None,
        feature_engineer_a: Any | None = None,
        feature_engineer_b: Any | None = None,
        feature_engineer_componly: Any | None = None,
        selected_phys_features: Sequence[str] | None = None,
        p_drop: float = 0.20,
        copy_weight: float = 0.50,
        comp_weight_alpha: float = 0.50,
        w_comp: float = 0.40,
        use_sample_weight: bool = True,
        zero_inactive_targets: bool = True,
        random_state: int = RANDOM_SEED,
        n_jobs: int = -1,
        threshold: float = 0.5,
    ) -> None:
        self.estimator_a = estimator_a
        self.estimator_b = estimator_b
        self.componly_estimator = componly_estimator
        self.feature_engineer_a = feature_engineer_a
        self.feature_engineer_b = feature_engineer_b
        self.feature_engineer_componly = feature_engineer_componly
        self.selected_phys_features = selected_phys_features
        self.p_drop = p_drop
        self.copy_weight = copy_weight
        self.comp_weight_alpha = comp_weight_alpha
        self.w_comp = w_comp
        self.use_sample_weight = use_sample_weight
        self.zero_inactive_targets = zero_inactive_targets
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.threshold = threshold

    def _default_rf(self) -> RandomForestClassifier:
        return RandomForestClassifier(
            n_estimators=200,
            max_features="sqrt",
            random_state=int(self.random_state),
            n_jobs=int(self.n_jobs),
        )

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.DataFrame | np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "CompOnlyHTBlendForest":
        X_raw = _ensure_raw_df(X)
        Y_arr = _ensure_target_arr(y)
        self.n_targets_ = Y_arr.shape[1]
        self.classes_ = [np.array([0, 1], dtype=int) for _ in range(self.n_targets_)]

        masks = get_regime_masks(X_raw)
        is_a = masks["A"]
        is_b = masks["B"]
        self.has_a_ = bool(np.any(is_a))
        self.has_b_ = bool(np.any(is_b))

        fe_a = (
            clone(self.feature_engineer_a)
            if self.feature_engineer_a is not None
            else GlassCeramicFeatureEngineerV3(
                feature_set="wt_norm_31_v3phys",
                selected_phys_features=self.selected_phys_features,
                screen_with_joint_cv=False,
                random_state=int(self.random_state),
            )
        )
        fe_b = (
            clone(self.feature_engineer_b)
            if self.feature_engineer_b is not None
            else GlassCeramicFeatureEngineerV3(
                feature_set="wt_norm_31_v3phys",
                selected_phys_features=self.selected_phys_features,
                screen_with_joint_cv=False,
                random_state=int(self.random_state),
            )
        )

        self.primary_ = RegimeRoutedForest(
            estimator_a=clone(self.estimator_a) if self.estimator_a is not None else self._default_rf(),
            estimator_b=clone(self.estimator_b) if self.estimator_b is not None else self._default_rf(),
            feature_engineer_a=fe_a,
            feature_engineer_b=fe_b,
            p_drop=self.p_drop,
            copy_weight=self.copy_weight,
            comp_weight_alpha=self.comp_weight_alpha,
            use_sample_weight=self.use_sample_weight,
            zero_inactive_targets=self.zero_inactive_targets,
            random_state=int(self.random_state),
            threshold=self.threshold,
        )
        self.primary_.fit(X_raw, Y_arr, sample_weight=sample_weight)

        if self.has_a_:
            X_a = X_raw.iloc[is_a].reset_index(drop=True)
            Y_a = Y_arr[is_a]
            sw_comp: np.ndarray | None = (
                np.asarray(sample_weight, dtype=float)[is_a]
                if sample_weight is not None
                else None
            )
            if float(self.comp_weight_alpha) > 0.0:
                comp_sw_a = compute_inverse_composition_weights(
                    X_a, alpha=float(self.comp_weight_alpha)
                )
                sw_comp = comp_sw_a if sw_comp is None else (sw_comp * comp_sw_a)
            if sw_comp is not None and float(np.mean(sw_comp)) > 0.0:
                sw_comp = sw_comp / float(np.mean(sw_comp))

            if self.feature_engineer_componly is not None:
                fe_comp = clone(self.feature_engineer_componly)
            else:
                phys_src: Sequence[str] | None = self.selected_phys_features
                if (
                    phys_src is None
                    and self.primary_.fe_a_ is not None
                    and hasattr(self.primary_.fe_a_, "selected_phys_features_")
                ):
                    phys_src = self.primary_.fe_a_.selected_phys_features_
                comp_phys = filter_composition_only_descriptors(phys_src or [])
                fe_comp = GlassCeramicFeatureEngineerV3(
                    feature_set="wt_norm_27_componly",
                    selected_phys_features=comp_phys,
                    screen_with_joint_cv=False,
                    random_state=int(self.random_state),
                    composition_only=True,
                )

            Y_a_df = pd.DataFrame(
                Y_a,
                columns=TARGET_COLS if Y_a.shape[1] == len(TARGET_COLS) else None,
                index=X_a.index,
            )
            X_a_comp_raw = fe_comp.fit_transform(X_a, Y_a_df)
            X_a_comp = (
                strip_thermal_and_regime_features(X_a_comp_raw)
                if isinstance(X_a_comp_raw, pd.DataFrame)
                else X_a_comp_raw
            )
            self.fe_comp_ = fe_comp
            self.componly_feature_names_ = (
                list(X_a_comp.columns)
                if isinstance(X_a_comp, pd.DataFrame)
                else []
            )

            est_comp = (
                clone(self.componly_estimator)
                if self.componly_estimator is not None
                else self._default_rf()
            )
            adapter_comp = _BranchTargetAdapter(
                est_comp, zero_inactive=self.zero_inactive_targets
            )
            adapter_comp.fit(
                X_a_comp,
                Y_a,
                sample_weight=sw_comp if self.use_sample_weight else None,
            )
            self.componly_branch_ = adapter_comp
        else:
            self.fe_comp_ = None
            self.componly_branch_ = None
            self.componly_feature_names_ = []

        return self

    def predict_components(
        self,
        X: pd.DataFrame | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(P_blended, P_primary, P_componly, mask_A0)``."""
        X_raw = _ensure_raw_df(X)
        n = len(X_raw)
        if n == 0:
            empty = np.zeros((0, self.n_targets_), dtype=float)
            return empty, empty.copy(), empty.copy(), np.zeros(0, dtype=bool)

        P_primary = np.clip(self.primary_.predict_proba(X_raw), 0.0, 1.0)
        P_out = P_primary.copy()
        P_componly = np.zeros_like(P_primary)

        masks = get_regime_masks(X_raw)
        a0_mask = masks["A0"]

        if (
            np.any(a0_mask)
            and self.has_a_
            and self.componly_branch_ is not None
            and self.fe_comp_ is not None
        ):
            X_a0_raw = self.fe_comp_.transform(X_raw.iloc[a0_mask])
            X_a0_comp = (
                strip_thermal_and_regime_features(X_a0_raw)
                if isinstance(X_a0_raw, pd.DataFrame)
                else X_a0_raw
            )
            p_c = np.clip(self.componly_branch_.predict_proba(X_a0_comp), 0.0, 1.0)
            P_componly[a0_mask] = p_c
            w = float(self.w_comp)
            if w > 0.0:
                P_out[a0_mask] = (1.0 - w) * P_primary[a0_mask] + w * p_c

        return np.clip(P_out, 0.0, 1.0), P_primary, P_componly, a0_mask

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        P_out, _, _, _ = self.predict_components(X)
        return P_out

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        X_raw = _ensure_raw_df(X)
        n = len(X_raw)
        if n == 0:
            return np.zeros((0, self.n_targets_), dtype=int)

        P_out, _, _, a0_mask = self.predict_components(X_raw)
        Y_pred = (P_out >= float(self.threshold)).astype(int)

        has_a_rescue = hasattr(self.estimator_a, "rescue_mode")
        has_b_rescue = hasattr(self.estimator_b, "rescue_mode")
        if has_a_rescue or has_b_rescue:
            # Delegate non-A0 rows to primary_.predict when rescue_mode is active
            if np.any(~a0_mask):
                Y_pred[~a0_mask] = self.primary_.predict(X_raw.iloc[~a0_mask])
            if has_a_rescue and np.any(a0_mask):
                active_cols = (
                    self.primary_.branch_a_.active_cols_
                    if (self.has_a_ and self.primary_.branch_a_ is not None)
                    else np.arange(self.n_targets_, dtype=int)
                )
                for i in np.where(a0_mask)[0]:
                    if Y_pred[i].sum() == 0 and len(active_cols) > 0:
                        best_sub = int(np.argmax(P_out[i, active_cols]))
                        Y_pred[i, int(active_cols[best_sub])] = 1
        return Y_pred


# ---------------------------------------------------------------------------
# V3 Mechanism 3: Pure-RF Rare/Hard Target Expert Blend
# ---------------------------------------------------------------------------


class RareExpertBlendForest(BaseEstimator, ClassifierMixin):
    """Blend a balanced pure-RF MultiOutput expert exclusively on rare/hard targets."""

    _requires_full_targets = True

    def __init__(
        self,
        base_estimator: Any,
        expert_estimator: Any | None = None,
        feature_engineer_expert: Any | None = None,
        selected_phys_features: Sequence[str] | None = None,
        rare_target_indices: Sequence[int] = RARE_EXPERT_TARGET_INDICES,
        eta: float = 0.20,
        p_drop: float = 0.20,
        copy_weight: float = 0.50,
        comp_weight_alpha: float = 0.50,
        n_estimators: int = 300,
        random_state: int = RANDOM_SEED,
        n_jobs: int = -1,
        threshold: float = 0.5,
    ) -> None:
        self.base_estimator = base_estimator
        self.expert_estimator = expert_estimator
        self.feature_engineer_expert = feature_engineer_expert
        self.selected_phys_features = selected_phys_features
        self.rare_target_indices = rare_target_indices
        self.eta = eta
        self.p_drop = p_drop
        self.copy_weight = copy_weight
        self.comp_weight_alpha = comp_weight_alpha
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.threshold = threshold

    def _build_default_expert_core(self) -> MultiOutputClassifier:
        return MultiOutputClassifier(
            _SampleWeightSafeBinaryEstimator(
                RandomForestClassifier(
                    n_estimators=int(self.n_estimators),
                    max_features="sqrt",
                    class_weight="balanced_subsample",
                    min_samples_leaf=1,
                    random_state=int(self.random_state),
                    n_jobs=int(self.n_jobs),
                )
            ),
            n_jobs=1,
        )

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.DataFrame | np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "RareExpertBlendForest":
        X_raw = _ensure_raw_df(X)
        Y_arr = _ensure_target_arr(y)
        self.n_targets_ = Y_arr.shape[1]
        self.classes_ = [np.array([0, 1], dtype=int) for _ in range(self.n_targets_)]

        base_est = clone(self.base_estimator)
        _fit_with_sw(base_est, X_raw, Y_arr, sample_weight=sample_weight)
        self.base_estimator_ = base_est

        self.rare_indices_ = [
            int(idx) for idx in self.rare_target_indices if 0 <= int(idx) < self.n_targets_
        ]

        if len(self.rare_indices_) > 0:
            fe_a = (
                clone(self.feature_engineer_expert)
                if self.feature_engineer_expert is not None
                else GlassCeramicFeatureEngineerV3(
                    feature_set="wt_norm_31_v3phys",
                    selected_phys_features=self.selected_phys_features,
                    screen_with_joint_cv=False,
                    random_state=int(self.random_state),
                )
            )
            fe_b = clone(fe_a)
            expert_core = (
                clone(self.expert_estimator)
                if self.expert_estimator is not None
                else self._build_default_expert_core()
            )
            expert_routed = RegimeRoutedForest(
                estimator_a=clone(expert_core),
                estimator_b=clone(expert_core),
                feature_engineer_a=fe_a,
                feature_engineer_b=fe_b,
                p_drop=self.p_drop,
                copy_weight=self.copy_weight,
                comp_weight_alpha=self.comp_weight_alpha,
                use_sample_weight=True,
                zero_inactive_targets=True,
                random_state=int(self.random_state),
                threshold=self.threshold,
            )
            expert_routed.fit(
                X_raw,
                Y_arr[:, self.rare_indices_],
                sample_weight=sample_weight,
            )
            self.expert_routed_ = expert_routed
        else:
            self.expert_routed_ = None

        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        X_raw = _ensure_raw_df(X)
        P_base = np.clip(extract_positive_probs(self.base_estimator_, X_raw), 0.0, 1.0)
        eta = float(self.eta)
        if self.expert_routed_ is None or eta <= 0.0 or not self.rare_indices_:
            return P_base

        P_exp = np.clip(self.expert_routed_.predict_proba(X_raw), 0.0, 1.0)
        P_out = P_base.copy()
        P_out[:, self.rare_indices_] = (
            (1.0 - eta) * P_base[:, self.rare_indices_] + eta * P_exp
        )
        return np.clip(P_out, 0.0, 1.0)

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        X_raw = _ensure_raw_df(X)
        P_out = self.predict_proba(X_raw)
        Y_pred = (P_out >= float(self.threshold)).astype(int)
        # Preserve non-empty rescue if base_estimator rescued an otherwise all-zero row
        base_pred = np.asarray(self.base_estimator_.predict(X_raw), dtype=int)
        for i in range(len(Y_pred)):
            if Y_pred[i].sum() == 0 and base_pred[i].sum() > 0:
                Y_pred[i, int(np.argmax(P_out[i]))] = 1
        return Y_pred


# ---------------------------------------------------------------------------
# V3 Mechanism 4: Leak-Free Calibrated Wrapper (for MultiSeed-5 & M4 Stacking)
# ---------------------------------------------------------------------------


class CalibratedDirectionAV3Estimator(BaseEstimator, ClassifierMixin):
    """Wraps a raw Direction A V3 estimator with leak-free inner-CV RegimeAwareCalibrator."""

    _requires_full_targets = True

    def __init__(
        self,
        base_estimator: Any,
        calibrator_template: RegimeAwareCalibrator | None = None,
        n_inner_splits: int = 3,
        random_state: int = RANDOM_SEED,
    ) -> None:
        self.base_estimator = base_estimator
        self.calibrator_template = calibrator_template
        self.n_inner_splits = n_inner_splits
        self.random_state = random_state

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.DataFrame | np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "CalibratedDirectionAV3Estimator":
        X_raw = _ensure_raw_df(X)
        Y_arr = _ensure_target_arr(y)
        self.n_targets_ = Y_arr.shape[1]
        self.classes_ = [np.array([0, 1], dtype=int) for _ in range(self.n_targets_)]

        Y_df = pd.DataFrame(
            Y_arr,
            columns=TARGET_COLS if Y_arr.shape[1] == len(TARGET_COLS) else None,
            index=X_raw.index,
        )
        n_splits_eff = min(int(self.n_inner_splits), max(2, len(X_raw) // 10))
        self.calibrator_ = fit_multiseed_calibrator(
            self.base_estimator,
            X_raw,
            Y_df,
            calibrator_template=self.calibrator_template,
            feature_engineer=None,
            n_splits=n_splits_eff,
            seed=int(self.random_state),
        )
        full_est = clone(self.base_estimator)
        _fit_with_sw(full_est, X_raw, Y_arr, sample_weight=sample_weight)
        self.base_estimator_ = full_est
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        X_raw = _ensure_raw_df(X)
        p_raw = np.clip(extract_positive_probs(self.base_estimator_, X_raw), 0.0, 1.0)
        return np.clip(self.calibrator_.calibrate_proba(p_raw, X_raw), 0.0, 1.0)

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        X_raw = _ensure_raw_df(X)
        p_raw = np.clip(extract_positive_probs(self.base_estimator_, X_raw), 0.0, 1.0)
        return np.asarray(self.calibrator_.predict(p_raw, X_raw), dtype=int)


# ---------------------------------------------------------------------------
# Config-Driven Factory Contract (Required by M4 Stacking & MultiSeed-5)
# ---------------------------------------------------------------------------


def _build_rf_base_or_prox_or_lp(
    *,
    n_estimators: int = 200,
    max_features: str | float | int = "sqrt",
    use_proximity: bool = True,
    beta: float = 0.25,
    top_k: int = 15,
    power: float = 2.0,
    use_lp_hybrid: bool = False,
    lam: float = 0.75,
    empty_conf_thresh: float = 0.40,
    random_state: int = RANDOM_SEED,
    n_jobs: int = -1,
) -> Any:
    rf_core = RandomForestClassifier(
        n_estimators=int(n_estimators),
        max_features=max_features,
        random_state=int(random_state),
        n_jobs=int(n_jobs),
    )
    if use_proximity:
        marg_est: Any = RFProximityRefinerV3(
            base_estimator=rf_core,
            beta=float(beta),
            top_k=int(top_k),
            power=float(power),
            isolate_by_regime=True,
            use_sample_weight_prox=True,
            random_state=int(random_state),
            n_jobs=int(n_jobs),
        )
    else:
        marg_est = rf_core

    if use_lp_hybrid:
        lp_est = RandomForestClassifier(
            n_estimators=int(n_estimators),
            max_features=max_features,
            random_state=int(random_state),
            n_jobs=int(n_jobs),
        )
        return LabelPowersetHybridClassifier(
            lp_estimator=lp_est,
            marg_estimator=marg_est,
            lam=float(lam),
            empty_conf_thresh=float(empty_conf_thresh),
            rescue_mode="top1_marginal",
            random_state=int(random_state),
        )
    return marg_est


def _resolve_fe_pair(
    fe_mode: str,
    selected_phys: Sequence[str] | None,
    random_state: int,
) -> tuple[GlassCeramicFeatureEngineerV3, GlassCeramicFeatureEngineerV3]:
    phys_list = list(selected_phys) if selected_phys is not None else None
    fe_a = GlassCeramicFeatureEngineerV3(
        feature_set=fe_mode,  # type: ignore[arg-type]
        selected_phys_features=phys_list,
        screen_with_joint_cv=False,
        random_state=int(random_state),
    )
    fe_b = GlassCeramicFeatureEngineerV3(
        feature_set=fe_mode,  # type: ignore[arg-type]
        selected_phys_features=phys_list,
        screen_with_joint_cv=False,
        random_state=int(random_state),
    )
    return fe_a, fe_b


def make_direction_a_v3_estimator(
    model_name: str,
    cfg: dict[str, Any] | None = None,
    selected_phys: Sequence[str] | None = None,
    random_state: int = RANDOM_SEED,
    n_jobs: int = -1,
) -> BaseEstimator:
    """Construct a pure-RF Direction A V3 estimator from config + screened phys features."""
    cfg_dict = dict(cfg or {})
    state = dict(cfg_dict.get("state", cfg_dict))

    if selected_phys is None:
        phys_use = cfg_dict.get("selected_phys", state.get("selected_phys"))
    else:
        phys_use = list(selected_phys)

    fe_mode = str(state.get("fe_mode", "wt_norm_31_v3phys"))
    p_drop = float(state.get("p_drop", 0.20))
    copy_weight = float(state.get("copy_weight", 0.50))
    comp_weight_alpha = float(state.get("comp_weight_alpha", 0.50))
    w_comp = float(state.get("w_comp", 0.40))
    n_estimators = int(state.get("n_estimators", 200))
    max_features = state.get("max_features", "sqrt")
    beta = float(state.get("beta", 0.25))
    top_k = int(state.get("top_k", 15))
    power = float(state.get("power", 2.0))
    use_proximity = bool(state.get("use_proximity", True))
    use_lp_hybrid = bool(state.get("use_lp_hybrid", False))
    lam = float(state.get("lam", 0.75))
    empty_conf_thresh = float(state.get("empty_conf_thresh", 0.40))
    use_comp_blend = bool(state.get("use_comp_blend", True))
    use_rare_expert = bool(state.get("use_rare_expert", False))
    rare_eta = float(state.get("rare_eta", 0.20))
    rare_n_estimators = int(state.get("rare_n_estimators", 300))

    resolved_name = model_name
    if model_name == "A_v3_best":
        resolved_name = str(cfg_dict.get("winning_model", "A_v3_3_prox_lp_tuned"))
    elif model_name == "A_v3_best_uncalibrated":
        resolved_name = str(
            cfg_dict.get(
                "best_uncalibrated_model",
                cfg_dict.get("winning_model", "A_v3_3_prox_lp_tuned"),
            )
        )
        if resolved_name == "A_v3_5_calibrated":
            resolved_name = "A_v3_4_rare_expert" if use_rare_expert else "A_v3_3_prox_lp_tuned"

    if resolved_name == "A_v3_1_phys":
        fe_a, fe_b = _resolve_fe_pair("wt_norm_31_v3phys", phys_use, random_state)
        core_a = _build_rf_base_or_prox_or_lp(
            n_estimators=200,
            max_features="sqrt",
            use_proximity=True,
            beta=0.25,
            top_k=15,
            power=2.0,
            use_lp_hybrid=False,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        return RegimeRoutedForest(
            estimator_a=core_a,
            estimator_b=RandomForestClassifier(
                n_estimators=200,
                max_features="sqrt",
                random_state=int(random_state),
                n_jobs=int(n_jobs),
            ),
            feature_engineer_a=fe_a,
            feature_engineer_b=fe_b,
            p_drop=float(state.get("r2_p_drop", 0.25)),
            copy_weight=float(state.get("r2_copy_weight", 0.50)),
            comp_weight_alpha=float(state.get("r2_comp_weight_alpha", 0.50)),
            random_state=int(random_state),
        )

    if resolved_name == "A_v3_2_ht_comp_blend":
        phys_for_mode = (
            list(R2_CURATED_MINPHYS_FEATURES)
            if fe_mode == "wt_norm_31_minphys_r2"
            else phys_use
        )
        fe_a, fe_b = _resolve_fe_pair(fe_mode, phys_for_mode, random_state)
        return CompOnlyHTBlendForest(
            estimator_a=RandomForestClassifier(
                n_estimators=200,
                max_features="sqrt",
                random_state=int(random_state),
                n_jobs=int(n_jobs),
            ),
            estimator_b=RandomForestClassifier(
                n_estimators=200,
                max_features="sqrt",
                random_state=int(random_state),
                n_jobs=int(n_jobs),
            ),
            componly_estimator=RandomForestClassifier(
                n_estimators=200,
                max_features="sqrt",
                random_state=int(random_state),
                n_jobs=int(n_jobs),
            ),
            feature_engineer_a=fe_a,
            feature_engineer_b=fe_b,
            selected_phys_features=phys_for_mode,
            p_drop=p_drop,
            copy_weight=copy_weight,
            comp_weight_alpha=comp_weight_alpha,
            w_comp=w_comp,
            random_state=int(random_state),
            n_jobs=int(n_jobs),
        )

    if resolved_name == "A_v3_3_prox_lp_tuned":
        phys_for_mode = (
            list(R2_CURATED_MINPHYS_FEATURES)
            if fe_mode == "wt_norm_31_minphys_r2"
            else phys_use
        )
        fe_a, fe_b = _resolve_fe_pair(fe_mode, phys_for_mode, random_state)
        core_a = _build_rf_base_or_prox_or_lp(
            n_estimators=n_estimators,
            max_features=max_features,
            use_proximity=use_proximity,
            beta=beta,
            top_k=top_k,
            power=power,
            use_lp_hybrid=use_lp_hybrid,
            lam=lam,
            empty_conf_thresh=empty_conf_thresh,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        est_b = RandomForestClassifier(
            n_estimators=n_estimators,
            max_features="sqrt",
            random_state=int(random_state),
            n_jobs=int(n_jobs),
        )
        if use_comp_blend:
            return CompOnlyHTBlendForest(
                estimator_a=core_a,
                estimator_b=est_b,
                componly_estimator=RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_features="sqrt",
                    random_state=int(random_state),
                    n_jobs=int(n_jobs),
                ),
                feature_engineer_a=fe_a,
                feature_engineer_b=fe_b,
                selected_phys_features=phys_for_mode,
                p_drop=p_drop,
                copy_weight=copy_weight,
                comp_weight_alpha=comp_weight_alpha,
                w_comp=w_comp,
                random_state=int(random_state),
                n_jobs=int(n_jobs),
            )
        return RegimeRoutedForest(
            estimator_a=core_a,
            estimator_b=est_b,
            feature_engineer_a=fe_a,
            feature_engineer_b=fe_b,
            p_drop=p_drop,
            copy_weight=copy_weight,
            comp_weight_alpha=comp_weight_alpha,
            random_state=int(random_state),
        )

    if resolved_name == "A_v3_4_rare_expert":
        phys_for_mode = (
            list(R2_CURATED_MINPHYS_FEATURES)
            if fe_mode == "wt_norm_31_minphys_r2"
            else phys_use
        )
        base_est = make_direction_a_v3_estimator(
            "A_v3_3_prox_lp_tuned",
            cfg=cfg_dict,
            selected_phys=phys_use,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        fe_exp = GlassCeramicFeatureEngineerV3(
            feature_set=fe_mode,  # type: ignore[arg-type]
            selected_phys_features=phys_for_mode,
            screen_with_joint_cv=False,
            random_state=int(random_state),
        )
        return RareExpertBlendForest(
            base_estimator=base_est,
            feature_engineer_expert=fe_exp,
            selected_phys_features=phys_for_mode,
            rare_target_indices=RARE_EXPERT_TARGET_INDICES,
            eta=rare_eta,
            p_drop=p_drop,
            copy_weight=copy_weight,
            comp_weight_alpha=comp_weight_alpha,
            n_estimators=rare_n_estimators,
            random_state=int(random_state),
            n_jobs=int(n_jobs),
        )

    if resolved_name == "A_v3_5_calibrated":
        uncal_name = "A_v3_4_rare_expert" if use_rare_expert else "A_v3_3_prox_lp_tuned"
        uncal_est = make_direction_a_v3_estimator(
            uncal_name,
            cfg=cfg_dict,
            selected_phys=phys_use,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        cal_cfg = dict(cfg_dict.get("calibrator_config", state.get("calibrator_config", {})))
        cal_tmpl = RegimeAwareCalibrator(
            method=str(cal_cfg.get("method", "regime_threshold")),  # type: ignore[arg-type]
            reg_lambda=float(cal_cfg.get("reg_lambda", 0.05)),
            min_support=int(cal_cfg.get("min_support", 8)),
            rescue_floor=cal_cfg.get("rescue_floor", None),
            enable_regime_mask=bool(cal_cfg.get("enable_regime_mask", True)),
        )
        return CalibratedDirectionAV3Estimator(
            base_estimator=uncal_est,
            calibrator_template=cal_tmpl,
            n_inner_splits=int(cal_cfg.get("multiseed_inner_splits", 5)),
            random_state=int(random_state),
        )

    if resolved_name == "A_combined_converged":
        fe_a, fe_b = _resolve_fe_pair(
            "wt_norm_31_minphys_r2", R2_CURATED_MINPHYS_FEATURES, random_state
        )
        core_a = _build_rf_base_or_prox_or_lp(
            n_estimators=200,
            max_features="sqrt",
            use_proximity=True,
            beta=0.25,
            top_k=15,
            power=2.0,
            use_lp_hybrid=False,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        return RegimeRoutedForest(
            estimator_a=core_a,
            estimator_b=RandomForestClassifier(
                n_estimators=200,
                max_features="sqrt",
                random_state=int(random_state),
                n_jobs=int(n_jobs),
            ),
            feature_engineer_a=fe_a,
            feature_engineer_b=fe_b,
            p_drop=0.25,
            copy_weight=0.50,
            comp_weight_alpha=0.50,
            random_state=int(random_state),
        )

    raise ValueError(f"Unknown Direction A V3 model name: {model_name}")


def build_direction_a_v3_templates(
    best_cfg: dict[str, Any] | None = None,
    selected_phys: Sequence[str] | None = None,
    random_state: int = RANDOM_SEED,
    n_jobs: int = -1,
) -> dict[str, BaseEstimator]:
    """Build config-driven Direction A V3 templates (consumed by MultiSeed-5 & M4 Stacking)."""
    cfg_dict = dict(best_cfg or {})
    names = [
        "A_v3_best",
        "A_v3_1_phys",
        "A_v3_2_ht_comp_blend",
        "A_v3_3_prox_lp_tuned",
        "A_v3_4_rare_expert",
    ]
    if cfg_dict.get("calibrator_accepted", False) or cfg_dict.get("winning_model") == "A_v3_5_calibrated":
        names.append("A_v3_5_calibrated")

    return {
        name: make_direction_a_v3_estimator(
            name,
            cfg=cfg_dict,
            selected_phys=selected_phys,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        for name in names
    }

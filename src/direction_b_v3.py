"""Direction B V3: Regime-routed foundation/ICL models, bagged deep tabular audit, and V3 trees/GBDTs.

Key Round 3 upgrades over ``src/direction_b_models.py``:
  1. ``RegimeRoutedDirectionBEstimator``:
     - Hard-enforces ``use_sample_weight=False`` across all wrapped ``HTDropout``,
       ``LabelPowersetHybridClassifier``, and base estimators (``TabPFN``, ``TabICL``,
       ``RealMLP``, ``TabM``, ``ExtraTrees``, ``CatBoost``, ``LightGBM``, ``XGBoost``).
     - Completely isolates ``Regime A`` (multi-component) from ``Regime B`` (ternary
       phase diagrams) so ICL prompt contexts never mix regimes.
     - Supports an optional composition-only auxiliary expert blended exclusively on
       ``Regime_A0`` (``is_ht_missing=1 & is_ternary=0``) with weight ``w_comp``.
     - Cleanly handles empty-regime fits (``has_a_ == False`` or ``has_b_ == False``).
  2. ``StratifiedBaggedDirectionBEstimator``:
     - Wraps ``QuantileTransformer`` + ``StandardScaler`` + outer stratified bagging
       (``n_bag=3``, ``n_cv=1``) inside ``RareClassGuardedBinaryEstimator(min_samples_for_val=5)``
       for dialectical re-audit of ``RealMLP_TD`` and ``TabM_D``.
  3. ``CompOnlyHTBlendTreeEstimator`` + ``XGBoost_v3``:
     - Upgrades ``ExtraTrees``, ``CatBoost``, ``LightGBM``, and adds ``XGBoost_v3``
       with two-regime routing, ``v3phys`` descriptors, ``CompOnlyHTBlend`` on
       ``Regime_A0``, and tuned ``p_drop`` / ``comp_weight_alpha``.
  4. Config-driven factory exports (``make_direction_b_v3_estimator``,
     ``build_direction_b_v3_templates``) consumed by M4 ``src/run_stacking_v3.py``.
"""

from __future__ import annotations

import gc
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.multioutput import MultiOutputClassifier
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from xgboost import XGBClassifier

from src.calibration_v3 import (
    RegimeAwareCalibrator,
    fit_multiseed_calibrator,
    get_regime_masks,
)
from src.config import RANDOM_SEED, RAW_FEATURE_COLS, TARGET_COLS
from src.data_utils import SafeBinaryEstimator
from src.direction_a_models import (
    HTDropoutWrapper,
    LabelPowersetHybridClassifier,
    RegimeRoutedForest,
    _BranchTargetAdapter,
)
from src.direction_b_models import (
    MultiLabelDirectionBEstimator,
    RareClassGuardedBinaryEstimator,
    _align_binary_proba,
    _ensure_raw_df,
    _ensure_target_arr,
    _to_numeric_matrix,
    apply_ht_dropout_replication,
    clear_cuda_cache,
    make_realmlp_td_classifier,
    make_tabicl_v2_classifier,
    make_tabm_d_classifier,
    make_tabpfn_v2_classifier,
    resolve_torch_device,
)
from src.features_v2 import compute_inverse_composition_weights, compute_regime_flags
from src.features_v3 import (
    GlassCeramicFeatureEngineerV3,
    filter_composition_only_descriptors,
    strip_thermal_and_regime_features,
)
from src.metrics import extract_positive_probs

FeatureModeV3 = Literal[
    "wt_norm_31_regime",
    "wt_norm_31_minphys_r2",
    "wt_norm_31_v3phys",
    "wt_norm_27_componly",
]

RETIRED_DIRECTION_B_MODELS_DEFAULT: tuple[str, ...] = (
    "B3_RealMLP_TD_v3",
    "B4_TabM_D_v3",
)


# ---------------------------------------------------------------------------
# Sample-weight enforcement & safe binary / branch adapters
# ---------------------------------------------------------------------------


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


def _enforce_no_sample_weight(est: Any) -> Any:
    """Clone ``est`` and hard-enforce ``use_sample_weight=False`` recursively."""
    if est is None:
        return None
    cloned = clone(est)
    if not hasattr(cloned, "get_params"):
        return cloned

    params = cloned.get_params(deep=False)
    updates: dict[str, Any] = {}
    if "use_sample_weight" in params:
        updates["use_sample_weight"] = False
    if "comp_weight_alpha" in params:
        updates["comp_weight_alpha"] = 0.0
    for child_key in ("base_estimator", "estimator", "lp_estimator", "marg_estimator"):
        if child_key in params and params[child_key] is not None:
            updates[child_key] = _enforce_no_sample_weight(params[child_key])
    if updates:
        cloned.set_params(**updates)
    return cloned


def _move_torch_estimator_state(
    est: Any, target_device: str, _seen: set[int] | None = None
) -> None:
    """Recursively move TabICL/pytabkit/PyTorch model and cache tensors to target_device."""
    if est is None:
        return
    if _seen is None:
        _seen = set()
    obj_id = id(est)
    if obj_id in _seen:
        return
    _seen.add(obj_id)

    for attr in (
        "fitted_estimator_",
        "lp_estimator_",
        "marg_estimator_",
        "alg_interface_",
        "cv_alg_interface_",
    ):
        if hasattr(est, attr):
            _move_torch_estimator_state(getattr(est, attr), target_device, _seen)
    for list_attr in ("estimators_", "sub_split_interfaces", "alg_interfaces"):
        if hasattr(est, list_attr):
            children = getattr(est, list_attr)
            if isinstance(children, (list, tuple)):
                for child in children:
                    _move_torch_estimator_state(child, target_device, _seen)

    for mod_attr in ("model_", "model", "tfm_"):
        mod = getattr(est, mod_attr, None)
        if mod is not None and hasattr(mod, "to"):
            mod.to(target_device)

    kv_cache = getattr(est, "model_kv_cache_", None)
    if kv_cache is not None and isinstance(kv_cache, dict):
        for k in list(kv_cache.keys()):
            cache_obj = kv_cache[k]
            if hasattr(cache_obj, "to"):
                kv_cache[k] = cache_obj.to(target_device)


def _resolve_estimator_cuda_device(
    est: Any, _seen: set[int] | None = None
) -> str | None:
    """Return CUDA device string if ``est`` or its wrapped torch estimator targets CUDA."""
    if est is None:
        return None
    if _seen is None:
        _seen = set()
    obj_id = id(est)
    if obj_id in _seen:
        return None
    _seen.add(obj_id)

    for attr in ("device_", "device"):
        val = getattr(est, attr, None)
        if val is not None:
            s = str(val)
            if s.startswith("cuda"):
                return s
    for child_attr in ("fitted_estimator_", "alg_interface_", "cv_alg_interface_"):
        if hasattr(est, child_attr):
            dev = _resolve_estimator_cuda_device(getattr(est, child_attr), _seen)
            if dev is not None:
                return dev
    for list_attr in ("sub_split_interfaces", "alg_interfaces", "estimators_"):
        if hasattr(est, list_attr):
            children = getattr(est, list_attr)
            if isinstance(children, (list, tuple)):
                for child in children:
                    dev = _resolve_estimator_cuda_device(child, _seen)
                    if dev is not None:
                        return dev
    return None


class _OffloadableMultiLabelDirectionBEstimator(MultiLabelDirectionBEstimator):
    """MultiLabelDirectionBEstimator offloading per-target CUDA weights/KV-cache to CPU RAM.

    Keeps peak VRAM bounded to a single binary head (~1 GB instead of 13-26 heads) so
    ``kv_cache=True`` with ``n_estimators=16`` never overflows an 8 GB GPU.
    """

    def fit(
        self, X: pd.DataFrame | np.ndarray, y: pd.DataFrame | np.ndarray
    ) -> "_OffloadableMultiLabelDirectionBEstimator":
        X_in: Any = X
        Y_in: Any = y

        if float(self.ht_dropout_p) > 0.0:
            X_in, Y_in = apply_ht_dropout_replication(
                X_in,
                Y_in,
                p_drop=float(self.ht_dropout_p),
                random_state=int(self.random_state),
                n_replicates=int(self.ht_dropout_replicates),
            )

        if self.feature_engineer is not None:
            fe = clone(self.feature_engineer)
            X_fe = fe.fit_transform(_ensure_raw_df(X_in), Y_in)
            self.feature_engineer_ = fe
        else:
            self.feature_engineer_ = None
            X_fe = X_in

        X_mat = _to_numeric_matrix(X_fe, dtype=np.float32)
        Y_arr = _ensure_target_arr(Y_in)
        if Y_arr.ndim != 2:
            raise ValueError(f"Expected 2D multi-label target matrix, got shape {Y_arr.shape}")

        self.n_targets_ = Y_arr.shape[1]
        self.classes_ = [np.array([0, 1], dtype=int) for _ in range(self.n_targets_)]
        self.estimators_ = []

        from src.direction_b_models import _wrap_binary_estimator

        for j in range(self.n_targets_):
            head = _wrap_binary_estimator(
                self.base_estimator,
                use_rare_class_guard=bool(self.use_rare_class_guard),
                min_samples_for_val=int(self.min_samples_for_val),
                random_state=int(self.random_state) + j,
                clear_cuda_cache_per_label=bool(self.clear_cuda_cache_per_label),
            )
            head.fit(X_mat, Y_arr[:, j])
            inner = getattr(head, "fitted_estimator_", head)
            if hasattr(inner, "model_kv_cache_") and inner.model_kv_cache_ is not None:
                _move_torch_estimator_state(head, "cpu")
            self.estimators_.append(head)
            if self.clear_cuda_cache_per_label:
                clear_cuda_cache()

        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        X_mat = self._transform_X(X)
        n_samples = len(X_mat)
        probs = np.zeros((n_samples, self.n_targets_), dtype=float)
        for j, est in enumerate(self.estimators_):
            inner = getattr(est, "fitted_estimator_", est)
            has_kv = hasattr(inner, "model_kv_cache_") and inner.model_kv_cache_ is not None
            target_dev = str(getattr(inner, "device_", getattr(inner, "device", "cpu")))
            if has_kv and target_dev.startswith("cuda"):
                _move_torch_estimator_state(est, target_dev)
            raw_p = np.asarray(est.predict_proba(X_mat), dtype=float)
            est_classes = list(getattr(est, "classes_", [0, 1]))
            aligned = _align_binary_proba(raw_p, est_classes)
            probs[:, j] = aligned[:, 1]
            if has_kv and target_dev.startswith("cuda"):
                _move_torch_estimator_state(est, "cpu")
            if self.clear_cuda_cache_per_label:
                clear_cuda_cache()
        return np.clip(probs, 0.0, 1.0)


class _BranchTargetAdapterV3(BaseEstimator, ClassifierMixin):
    """Fit a branch estimator strictly on active (non-constant) target columns without sample_weight."""

    def __init__(self, estimator: Any, zero_inactive: bool = True) -> None:
        self.estimator = estimator
        self.zero_inactive = zero_inactive

    def fit(self, X: Any, Y: np.ndarray) -> "_BranchTargetAdapterV3":
        Y_arr = np.asarray(Y, dtype=int)
        self.n_targets_ = Y_arr.shape[1]
        pos_counts = Y_arr.sum(axis=0)
        n = len(Y_arr)

        requires_full = bool(getattr(self.estimator, "_requires_full_targets", False)) or isinstance(
            self.estimator, (LabelPowersetHybridClassifier, HTDropoutWrapper)
        )
        if self.zero_inactive and not requires_full:
            self.active_cols_ = np.where((pos_counts > 0) & (pos_counts < n))[0]
            self.always_pos_cols_ = np.where(pos_counts == n)[0]
        else:
            self.active_cols_ = np.arange(self.n_targets_, dtype=int)
            self.always_pos_cols_ = np.array([], dtype=int)

        if len(self.active_cols_) == 0:
            self.fitted_estimator_ = None
            return self

        Y_sub = Y_arr[:, self.active_cols_]
        est = _enforce_no_sample_weight(self.estimator)
        # Hard-enforce unweighted fit (never pass sample_weight)
        est.fit(X, Y_sub)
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
        return np.clip(out, 0.0, 1.0)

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
            out[:, self.active_cols_] = np.asarray(self.fitted_estimator_.predict(X), dtype=int)
            return out
        return (self.predict_proba(X) >= float(threshold)).astype(int)


# ---------------------------------------------------------------------------
# Regime-routed Direction B estimator (hard-enforcing use_sample_weight=False)
# ---------------------------------------------------------------------------


class RegimeRoutedDirectionBEstimator(ClassifierMixin, BaseEstimator):
    """Two-regime routed multi-label Direction B estimator with optional Regime_A0 CompOnly blend.

    Invariants:
      1. Hard-enforces ``use_sample_weight=False`` across all wrapped ``HTDropout``,
         ``LabelPowersetHybridClassifier``, and base estimators (ignores any
         ``sample_weight`` passed to ``fit``).
      2. Isolates ``Regime A`` (multi-component) from ``Regime B`` (ternary phase
         diagrams) so ICL prompt contexts never mix regimes.
      3. Optional ``componly_estimator`` is trained ONLY on ``Regime A`` using
         strictly composition-only features (no HT/regime/thermal cols) and
         blended EXCLUSIVELY on ``Regime_A0`` (``is_ht_missing=1 & is_ternary=0``).
      4. Cleanly handles empty-regime fits (``has_a_ == False`` or ``has_b_ == False``).
    """

    _requires_full_targets = True

    def __init__(
        self,
        estimator_a: Any | None = None,
        estimator_b: Any | None = None,
        feature_engineer_a: Any | None = None,
        feature_engineer_b: Any | None = None,
        componly_estimator: Any | None = None,
        componly_feature_engineer: Any | None = None,
        w_comp: float = 0.0,
        ht_dropout_p: float = 0.0,
        ht_dropout_replicates: int = 1,
        use_sample_weight: bool = False,
        zero_inactive_targets: bool = True,
        clear_cuda_cache_after_branch: bool = True,
        random_state: int = RANDOM_SEED,
        threshold: float = 0.5,
    ) -> None:
        self.estimator_a = estimator_a
        self.estimator_b = estimator_b
        self.feature_engineer_a = feature_engineer_a
        self.feature_engineer_b = feature_engineer_b
        self.componly_estimator = componly_estimator
        self.componly_feature_engineer = componly_feature_engineer
        self.w_comp = w_comp
        self.ht_dropout_p = ht_dropout_p
        self.ht_dropout_replicates = ht_dropout_replicates
        # Hard-enforce use_sample_weight=False regardless of caller argument
        self.use_sample_weight = False
        self.zero_inactive_targets = zero_inactive_targets
        self.clear_cuda_cache_after_branch = clear_cuda_cache_after_branch
        self.random_state = random_state
        self.threshold = threshold

    def _default_base_estimator(self) -> MultiLabelDirectionBEstimator:
        return MultiLabelDirectionBEstimator(
            base_estimator=ExtraTreesClassifier(
                n_estimators=100,
                max_features="sqrt",
                random_state=int(self.random_state),
                n_jobs=1,
            ),
            use_rare_class_guard=False,
            clear_cuda_cache_per_label=False,
            random_state=int(self.random_state),
            n_jobs=1,
        )

    def _default_fe(self) -> GlassCeramicFeatureEngineerV3:
        return GlassCeramicFeatureEngineerV3(
            feature_set="wt_norm_31_regime",
            screen_with_joint_cv=False,
            random_state=int(self.random_state),
        )

    def _default_componly_fe(self) -> GlassCeramicFeatureEngineerV3:
        return GlassCeramicFeatureEngineerV3(
            feature_set="wt_norm_27_componly",
            screen_with_joint_cv=False,
            random_state=int(self.random_state),
        )

    def _prepare_branch_estimator(self, est: Any | None) -> Any:
        if est is None:
            return self._default_base_estimator()
        return _enforce_no_sample_weight(est)

    def _sanitize_componly_output(self, X_fe: Any) -> Any:
        if isinstance(X_fe, pd.DataFrame):
            return strip_thermal_and_regime_features(X_fe)
        return X_fe

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.DataFrame | np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "RegimeRoutedDirectionBEstimator":
        # Hard-enforce unweighted training (ignore sample_weight completely)
        self.use_sample_weight = False
        _ = sample_weight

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
            if float(self.ht_dropout_p) > 0.0:
                X_a_aug, Y_a_aug_df = apply_ht_dropout_replication(
                    X_a,
                    Y_a,
                    p_drop=float(self.ht_dropout_p),
                    random_state=int(self.random_state),
                    n_replicates=int(self.ht_dropout_replicates),
                )
            else:
                X_a_aug = X_a
                Y_a_aug_df = pd.DataFrame(
                    Y_a,
                    columns=TARGET_COLS if Y_a.shape[1] == len(TARGET_COLS) else None,
                    index=X_a.index,
                )

            est_a = self._prepare_branch_estimator(self.estimator_a)
            if self.feature_engineer_a is not None:
                fe_a = clone(self.feature_engineer_a)
                X_a_fe = fe_a.fit_transform(X_a_aug, Y_a_aug_df)
                self.fe_a_ = fe_a
            elif isinstance(est_a, HTDropoutWrapper):
                # HTDropoutWrapper applies its own internal feature_engineer on raw 33-col X
                self.fe_a_ = None
                X_a_fe = X_a_aug
            else:
                fe_a = self._default_fe()
                X_a_fe = fe_a.fit_transform(X_a_aug, Y_a_aug_df)
                self.fe_a_ = fe_a

            adapter_a = _BranchTargetAdapterV3(
                est_a, zero_inactive=bool(self.zero_inactive_targets)
            )
            adapter_a.fit(X_a_fe, Y_a_aug_df.to_numpy(dtype=int))
            self.branch_a_ = adapter_a
            if self.clear_cuda_cache_after_branch:
                clear_cuda_cache()

            # Optional CompOnly auxiliary expert (fit on clean original Regime A rows only)
            if self.componly_estimator is not None and float(self.w_comp) > 0.0:
                Y_a_df = pd.DataFrame(
                    Y_a,
                    columns=TARGET_COLS if Y_a.shape[1] == len(TARGET_COLS) else None,
                    index=X_a.index,
                )
                fe_comp = (
                    clone(self.componly_feature_engineer)
                    if self.componly_feature_engineer is not None
                    else self._default_componly_fe()
                )
                X_comp_fe = self._sanitize_componly_output(fe_comp.fit_transform(X_a, Y_a_df))
                self.fe_comp_ = fe_comp
                est_comp = self._prepare_branch_estimator(self.componly_estimator)
                adapter_comp = _BranchTargetAdapterV3(
                    est_comp, zero_inactive=bool(self.zero_inactive_targets)
                )
                adapter_comp.fit(X_comp_fe, Y_a)
                self.componly_branch_ = adapter_comp
                if self.clear_cuda_cache_after_branch:
                    clear_cuda_cache()
            else:
                self.fe_comp_ = None
                self.componly_branch_ = None
        else:
            self.fe_a_ = None
            self.branch_a_ = None
            self.fe_comp_ = None
            self.componly_branch_ = None

        # --- Branch B (Ternary Phase Diagram Regime B, isolated from Regime A) ---
        if self.has_b_:
            X_b = X_raw.iloc[is_b].reset_index(drop=True)
            Y_b = Y_arr[is_b]
            Y_b_df = pd.DataFrame(
                Y_b,
                columns=TARGET_COLS if Y_b.shape[1] == len(TARGET_COLS) else None,
                index=X_b.index,
            )
            est_b = self._prepare_branch_estimator(self.estimator_b)
            if self.feature_engineer_b is not None:
                fe_b = clone(self.feature_engineer_b)
                X_b_fe = fe_b.fit_transform(X_b, Y_b_df)
                self.fe_b_ = fe_b
            elif isinstance(est_b, HTDropoutWrapper):
                self.fe_b_ = None
                X_b_fe = X_b
            else:
                fe_b = self._default_fe()
                X_b_fe = fe_b.fit_transform(X_b, Y_b_df)
                self.fe_b_ = fe_b

            adapter_b = _BranchTargetAdapterV3(
                est_b, zero_inactive=bool(self.zero_inactive_targets)
            )
            adapter_b.fit(X_b_fe, Y_b)
            self.branch_b_ = adapter_b
            if self.clear_cuda_cache_after_branch:
                clear_cuda_cache()
        else:
            self.fe_b_ = None
            self.branch_b_ = None

        return self

    def predict_primary_and_componly_proba(
        self, X: pd.DataFrame | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Return ``(P_primary, P_componly_full)`` where ``P_componly_full`` is computed on Regime A."""
        X_raw = _ensure_raw_df(X)
        n = len(X_raw)
        p_primary = np.zeros((n, self.n_targets_), dtype=float)
        if n == 0:
            return p_primary, None

        masks = get_regime_masks(X_raw)
        is_a = masks["A"]
        is_b = masks["B"]

        if np.any(is_a):
            X_sub = X_raw.iloc[is_a]
            if self.has_a_ and self.branch_a_ is not None:
                X_fe = self.fe_a_.transform(X_sub) if self.fe_a_ is not None else X_sub
                p_primary[is_a] = self.branch_a_.predict_proba(X_fe)
            elif self.has_b_ and self.branch_b_ is not None:
                X_fe = self.fe_b_.transform(X_sub) if self.fe_b_ is not None else X_sub
                p_primary[is_a] = self.branch_b_.predict_proba(X_fe)

        if np.any(is_b):
            X_sub = X_raw.iloc[is_b]
            if self.has_b_ and self.branch_b_ is not None:
                X_fe = self.fe_b_.transform(X_sub) if self.fe_b_ is not None else X_sub
                p_primary[is_b] = self.branch_b_.predict_proba(X_fe)
            elif self.has_a_ and self.branch_a_ is not None:
                X_fe = self.fe_a_.transform(X_sub) if self.fe_a_ is not None else X_sub
                p_primary[is_b] = self.branch_a_.predict_proba(X_fe)

        p_comp_full: np.ndarray | None = None
        if (
            self.componly_branch_ is not None
            and self.fe_comp_ is not None
            and np.any(is_a)
        ):
            p_comp_full = np.zeros((n, self.n_targets_), dtype=float)
            X_comp_fe = self._sanitize_componly_output(self.fe_comp_.transform(X_raw.iloc[is_a]))
            p_comp_full[is_a] = self.componly_branch_.predict_proba(X_comp_fe)

        if self.clear_cuda_cache_after_branch:
            clear_cuda_cache()
        return np.clip(p_primary, 0.0, 1.0), p_comp_full

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        X_raw = _ensure_raw_df(X)
        n = len(X_raw)
        out = np.zeros((n, self.n_targets_), dtype=float)
        if n == 0:
            return out

        masks = get_regime_masks(X_raw)
        is_a = masks["A"]
        is_a0 = masks["A0"]
        is_b = masks["B"]

        if np.any(is_a):
            X_sub = X_raw.iloc[is_a]
            if self.has_a_ and self.branch_a_ is not None:
                X_fe = self.fe_a_.transform(X_sub) if self.fe_a_ is not None else X_sub
                out[is_a] = self.branch_a_.predict_proba(X_fe)
            elif self.has_b_ and self.branch_b_ is not None:
                X_fe = self.fe_b_.transform(X_sub) if self.fe_b_ is not None else X_sub
                out[is_a] = self.branch_b_.predict_proba(X_fe)

        if np.any(is_b):
            X_sub = X_raw.iloc[is_b]
            if self.has_b_ and self.branch_b_ is not None:
                X_fe = self.fe_b_.transform(X_sub) if self.fe_b_ is not None else X_sub
                out[is_b] = self.branch_b_.predict_proba(X_fe)
            elif self.has_a_ and self.branch_a_ is not None:
                X_fe = self.fe_a_.transform(X_sub) if self.fe_a_ is not None else X_sub
                out[is_b] = self.branch_a_.predict_proba(X_fe)

        w = float(self.w_comp)
        if (
            w > 0.0
            and self.componly_branch_ is not None
            and self.fe_comp_ is not None
            and np.any(is_a0)
        ):
            X_comp_a0 = self._sanitize_componly_output(self.fe_comp_.transform(X_raw.iloc[is_a0]))
            p_comp_a0 = self.componly_branch_.predict_proba(X_comp_a0)
            w_clipped = float(np.clip(w, 0.0, 1.0))
            out[is_a0] = (1.0 - w_clipped) * out[is_a0] + w_clipped * p_comp_a0

        if self.clear_cuda_cache_after_branch:
            clear_cuda_cache()
        return np.clip(out, 0.0, 1.0)

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        X_raw = _ensure_raw_df(X)
        n = len(X_raw)
        out = np.zeros((n, self.n_targets_), dtype=int)
        if n == 0:
            return out

        probs = self.predict_proba(X_raw)
        thresh = np.asarray(self.threshold, dtype=float)
        if thresh.ndim == 0:
            Y_pred = (probs >= float(thresh)).astype(int)
        else:
            Y_pred = (probs >= thresh[None, :]).astype(int)

        masks = get_regime_masks(X_raw)
        is_a = masks["A"]
        is_a0 = masks["A0"]
        is_a1 = is_a & (~is_a0)
        is_b = masks["B"]
        thr_scalar = float(np.mean(thresh))

        has_a_rescue = (
            self.has_a_
            and self.branch_a_ is not None
            and hasattr(self.branch_a_.fitted_estimator_, "rescue_mode")
        )
        has_b_rescue = (
            self.has_b_
            and self.branch_b_ is not None
            and hasattr(self.branch_b_.fitted_estimator_, "rescue_mode")
        )

        # Preserve LabelPowersetHybrid non-empty rescue on Regime_A1 regardless of w_comp
        if np.any(is_a1):
            if has_a_rescue and self.branch_a_ is not None:
                X_sub = X_raw.iloc[is_a1]
                X_fe = self.fe_a_.transform(X_sub) if self.fe_a_ is not None else X_sub
                Y_pred[is_a1] = self.branch_a_.predict(X_fe, threshold=thr_scalar)
            elif (not self.has_a_) and has_b_rescue and self.branch_b_ is not None:
                X_sub = X_raw.iloc[is_a1]
                X_fe = self.fe_b_.transform(X_sub) if self.fe_b_ is not None else X_sub
                Y_pred[is_a1] = self.branch_b_.predict(X_fe, threshold=thr_scalar)

        # Preserve LabelPowersetHybrid non-empty rescue on Regime_B regardless of w_comp
        if np.any(is_b):
            if has_b_rescue and self.branch_b_ is not None:
                X_sub = X_raw.iloc[is_b]
                X_fe = self.fe_b_.transform(X_sub) if self.fe_b_ is not None else X_sub
                Y_pred[is_b] = self.branch_b_.predict(X_fe, threshold=thr_scalar)
            elif (not self.has_b_) and has_a_rescue and self.branch_a_ is not None:
                X_sub = X_raw.iloc[is_b]
                X_fe = self.fe_a_.transform(X_sub) if self.fe_a_ is not None else X_sub
                Y_pred[is_b] = self.branch_a_.predict(X_fe, threshold=thr_scalar)

        # Regime_A0: exact branch_a_.predict when w_comp <= 0.0; blended probs + top-1 rescue when w_comp > 0.0
        if np.any(is_a0):
            w = float(self.w_comp)
            if w <= 0.0 or self.componly_branch_ is None:
                if has_a_rescue and self.branch_a_ is not None:
                    X_sub = X_raw.iloc[is_a0]
                    X_fe = self.fe_a_.transform(X_sub) if self.fe_a_ is not None else X_sub
                    Y_pred[is_a0] = self.branch_a_.predict(X_fe, threshold=thr_scalar)
                elif (not self.has_a_) and has_b_rescue and self.branch_b_ is not None:
                    X_sub = X_raw.iloc[is_a0]
                    X_fe = self.fe_b_.transform(X_sub) if self.fe_b_ is not None else X_sub
                    Y_pred[is_a0] = self.branch_b_.predict(X_fe, threshold=thr_scalar)
            else:
                if has_a_rescue and self.branch_a_ is not None:
                    active_cols = self.branch_a_.active_cols_
                elif (not self.has_a_) and has_b_rescue and self.branch_b_ is not None:
                    active_cols = self.branch_b_.active_cols_
                else:
                    active_cols = np.array([], dtype=int)
                if len(active_cols) > 0:
                    for i in np.where(is_a0)[0]:
                        if Y_pred[i].sum() == 0:
                            best_sub = int(np.argmax(probs[i, active_cols]))
                            Y_pred[i, int(active_cols[best_sub])] = 1

        return Y_pred


# ---------------------------------------------------------------------------
# Outer stratified bagging + scaler wrapper for RealMLP_TD & TabM_D re-audit
# ---------------------------------------------------------------------------


class StratifiedBaggedDirectionBEstimator(ClassifierMixin, BaseEstimator):
    """Outer stratified bagging (n_cv=1) + Quantile/Standard scaling + RareClassGuard.

    Designed for stabilizing ``RealMLP_TD`` and ``TabM_D`` on small/rare-class
    multi-label datasets without ever invoking unguarded multi-fold pytabkit splits
    or passing ``sample_weight``.
    """

    def __init__(
        self,
        base_estimator: BaseEstimator,
        n_bag: int = 3,
        subsample_frac: float = 0.85,
        min_samples_for_val: int = 5,
        use_quantile_scaler: bool = True,
        n_quantiles: int = 100,
        clear_cuda_cache_per_label: bool = True,
        random_state: int = RANDOM_SEED,
        threshold: float = 0.5,
    ) -> None:
        self.base_estimator = base_estimator
        self.n_bag = n_bag
        self.subsample_frac = subsample_frac
        self.min_samples_for_val = min_samples_for_val
        self.use_quantile_scaler = use_quantile_scaler
        self.n_quantiles = n_quantiles
        self.clear_cuda_cache_per_label = clear_cuda_cache_per_label
        self.random_state = random_state
        self.threshold = threshold

    def _fit_transform_scaler(self, X_mat: np.ndarray) -> np.ndarray:
        n_samples = len(X_mat)
        if self.use_quantile_scaler and n_samples >= 4:
            n_q = max(2, min(int(self.n_quantiles), n_samples))
            self.quantile_ = QuantileTransformer(
                n_quantiles=n_q,
                output_distribution="normal",
                random_state=int(self.random_state),
            )
            X_q = self.quantile_.fit_transform(X_mat)
        else:
            self.quantile_ = None
            X_q = X_mat

        self.scaler_ = StandardScaler()
        return self.scaler_.fit_transform(X_q).astype(np.float32)

    def _transform_scaler(self, X_mat: np.ndarray) -> np.ndarray:
        X_q = self.quantile_.transform(X_mat) if self.quantile_ is not None else X_mat
        return self.scaler_.transform(X_q).astype(np.float32)

    def fit(self, X: Any, y: Any) -> "StratifiedBaggedDirectionBEstimator":
        X_mat = _to_numeric_matrix(X, dtype=np.float32)
        X_proc = self._fit_transform_scaler(X_mat)

        y_raw = np.asarray(y, dtype=int)
        if y_raw.ndim == 1:
            Y_arr = y_raw[:, None]
        else:
            Y_arr = y_raw

        self.n_targets_ = Y_arr.shape[1]
        self.classes_ = [np.array([0, 1], dtype=int) for _ in range(self.n_targets_)]
        self.target_bags_: list[list[RareClassGuardedBinaryEstimator]] = []

        n_bag = max(1, int(self.n_bag))
        min_val = int(self.min_samples_for_val)

        for j in range(self.n_targets_):
            yj = Y_arr[:, j]
            n_pos = int((yj == 1).sum())
            n_neg = int((yj == 0).sum())
            min_count = min(n_pos, n_neg)

            bags_j: list[RareClassGuardedBinaryEstimator] = []
            if min_count == 0 or np.unique(yj).size < 2:
                # Single-class constant guard (1 bag suffices)
                guarded = RareClassGuardedBinaryEstimator(
                    estimator=None,
                    min_samples_for_val=min_val,
                    random_state=int(self.random_state) + j,
                    clear_cache=bool(self.clear_cuda_cache_per_label),
                ).fit(X_proc, yj)
                bags_j.append(guarded)
            else:
                for b in range(n_bag):
                    bag_seed = int(self.random_state) + j * 100 + b * 17
                    est_b = _enforce_no_sample_weight(self.base_estimator)
                    if hasattr(est_b, "get_params"):
                        params = est_b.get_params(deep=False)
                        overrides: dict[str, Any] = {}
                        if "n_cv" in params:
                            overrides["n_cv"] = 1
                        if "random_state" in params:
                            overrides["random_state"] = bag_seed
                        if overrides:
                            est_b.set_params(**overrides)

                    guarded = RareClassGuardedBinaryEstimator(
                        estimator=est_b,
                        min_samples_for_val=min_val,
                        allow_no_val_fit=True,
                        random_state=bag_seed,
                        use_stratified_val_split=True,
                        clear_cache=bool(self.clear_cuda_cache_per_label),
                    )

                    use_sub = (
                        0.0 < float(self.subsample_frac) < 1.0
                        and min_count >= max(min_val + 2, 7)
                    )
                    if use_sub:
                        sss = StratifiedShuffleSplit(
                            n_splits=1,
                            train_size=float(self.subsample_frac),
                            random_state=bag_seed,
                        )
                        sub_idx, _ = next(sss.split(X_proc, yj))
                        y_sub = yj[sub_idx]
                        if min(int((y_sub == 1).sum()), int((y_sub == 0).sum())) >= min_val:
                            guarded.fit(X_proc[sub_idx], y_sub)
                        else:
                            guarded.fit(X_proc, yj)
                    else:
                        guarded.fit(X_proc, yj)

                    if _resolve_estimator_cuda_device(guarded) is not None:
                        _move_torch_estimator_state(guarded, "cpu")
                    bags_j.append(guarded)
                    if self.clear_cuda_cache_per_label:
                        gc.collect()
                        clear_cuda_cache()

            self.target_bags_.append(bags_j)

        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        X_mat = _to_numeric_matrix(X, dtype=np.float32)
        X_proc = self._transform_scaler(X_mat)
        n_samples = len(X_proc)
        probs = np.zeros((n_samples, self.n_targets_), dtype=float)

        for j, bags_j in enumerate(self.target_bags_):
            acc = np.zeros(n_samples, dtype=float)
            for guarded in bags_j:
                cuda_dev = _resolve_estimator_cuda_device(guarded)
                if cuda_dev is not None:
                    _move_torch_estimator_state(guarded, cuda_dev)
                try:
                    raw_p = np.asarray(guarded.predict_proba(X_proc), dtype=float)
                finally:
                    if cuda_dev is not None:
                        _move_torch_estimator_state(guarded, "cpu")
                est_classes = list(getattr(guarded, "classes_", [0, 1]))
                aligned = _align_binary_proba(raw_p, est_classes)
                acc += aligned[:, 1]
                if self.clear_cuda_cache_per_label:
                    gc.collect()
                    clear_cuda_cache()
            probs[:, j] = acc / float(len(bags_j))

        return np.clip(probs, 0.0, 1.0)

    def predict(self, X: Any) -> np.ndarray:
        probs = self.predict_proba(X)
        thresh = np.asarray(self.threshold, dtype=float)
        if thresh.ndim == 0:
            return (probs >= float(thresh)).astype(int)
        return (probs >= thresh[None, :]).astype(int)


# ---------------------------------------------------------------------------
# Tree & GBDT V3 Upgrades (Regime Routing + v3phys + CompOnlyHTBlend)
# ---------------------------------------------------------------------------


class CompOnlyHTBlendTreeEstimator(ClassifierMixin, BaseEstimator):
    """Tree/GBDT wrapper combining two-regime primary forest with Regime_A0 CompOnly blend."""

    _requires_full_targets = True

    def __init__(
        self,
        primary_estimator: RegimeRoutedForest | Any,
        componly_estimator: Any | None = None,
        componly_feature_engineer: Any | None = None,
        w_comp: float = 0.0,
        comp_weight_alpha: float = 0.5,
        random_state: int = RANDOM_SEED,
        threshold: float = 0.5,
    ) -> None:
        self.primary_estimator = primary_estimator
        self.componly_estimator = componly_estimator
        self.componly_feature_engineer = componly_feature_engineer
        self.w_comp = w_comp
        self.comp_weight_alpha = comp_weight_alpha
        self.random_state = random_state
        self.threshold = threshold

    def _sanitize_componly_df(self, X_fe: Any) -> Any:
        if isinstance(X_fe, pd.DataFrame):
            return strip_thermal_and_regime_features(X_fe)
        return X_fe

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.DataFrame | np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "CompOnlyHTBlendTreeEstimator":
        X_raw = _ensure_raw_df(X)
        Y_arr = _ensure_target_arr(y)
        self.n_targets_ = Y_arr.shape[1]
        self.classes_ = [np.array([0, 1], dtype=int) for _ in range(self.n_targets_)]

        prim = clone(self.primary_estimator)
        if sample_weight is not None:
            prim.fit(X_raw, Y_arr, sample_weight=sample_weight)
        else:
            prim.fit(X_raw, Y_arr)
        self.primary_estimator_ = prim

        flags = compute_regime_flags(X_raw)
        is_b = flags["is_ternary_phase_diagram"].to_numpy(dtype=float) > 0.5
        is_a = ~is_b
        self.has_a_ = bool(np.any(is_a))

        if self.has_a_ and self.componly_estimator is not None and float(self.w_comp) > 0.0:
            X_a = X_raw.iloc[is_a].reset_index(drop=True)
            Y_a = Y_arr[is_a]
            Y_a_df = pd.DataFrame(
                Y_a,
                columns=TARGET_COLS if Y_a.shape[1] == len(TARGET_COLS) else None,
                index=X_a.index,
            )
            fe_comp = (
                clone(self.componly_feature_engineer)
                if self.componly_feature_engineer is not None
                else GlassCeramicFeatureEngineerV3(
                    feature_set="wt_norm_27_componly",
                    screen_with_joint_cv=False,
                    random_state=int(self.random_state),
                )
            )
            X_comp_fe = self._sanitize_componly_df(fe_comp.fit_transform(X_a, Y_a_df))
            self.fe_comp_ = fe_comp

            sw_comp: np.ndarray | None = None
            if float(self.comp_weight_alpha) > 0.0:
                sw_comp = compute_inverse_composition_weights(
                    X_a, alpha=float(self.comp_weight_alpha)
                )
            if sample_weight is not None:
                sw_orig_a = np.asarray(sample_weight, dtype=float)[is_a]
                sw_comp = sw_orig_a if sw_comp is None else (sw_comp * sw_orig_a)
                if float(np.mean(sw_comp)) > 0.0:
                    sw_comp = sw_comp / float(np.mean(sw_comp))

            adapter = _BranchTargetAdapter(clone(self.componly_estimator), zero_inactive=True)
            adapter.fit(X_comp_fe, Y_a, sample_weight=sw_comp)
            self.componly_branch_ = adapter
        else:
            self.fe_comp_ = None
            self.componly_branch_ = None

        return self

    def predict_primary_and_componly_proba(
        self, X: pd.DataFrame | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray | None]:
        X_raw = _ensure_raw_df(X)
        p_prim = np.clip(extract_positive_probs(self.primary_estimator_, X_raw), 0.0, 1.0)
        p_comp: np.ndarray | None = None
        if self.componly_branch_ is not None and self.fe_comp_ is not None:
            masks = get_regime_masks(X_raw)
            if np.any(masks["A"]):
                p_comp = np.zeros_like(p_prim)
                X_comp_fe = self._sanitize_componly_df(
                    self.fe_comp_.transform(X_raw.iloc[masks["A"]])
                )
                p_comp[masks["A"]] = self.componly_branch_.predict_proba(X_comp_fe)
        return p_prim, p_comp

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        X_raw = _ensure_raw_df(X)
        out = np.clip(extract_positive_probs(self.primary_estimator_, X_raw), 0.0, 1.0)
        w = float(self.w_comp)
        if w > 0.0 and self.componly_branch_ is not None and self.fe_comp_ is not None:
            masks = get_regime_masks(X_raw)
            is_a0 = masks["A0"]
            if np.any(is_a0):
                X_comp_a0 = self._sanitize_componly_df(self.fe_comp_.transform(X_raw.iloc[is_a0]))
                p_comp_a0 = self.componly_branch_.predict_proba(X_comp_a0)
                w_clipped = float(np.clip(w, 0.0, 1.0))
                out[is_a0] = (1.0 - w_clipped) * out[is_a0] + w_clipped * p_comp_a0
        return np.clip(out, 0.0, 1.0)

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        thresh = np.asarray(self.threshold, dtype=float)
        if thresh.ndim == 0:
            return (probs >= float(thresh)).astype(int)
        return (probs >= thresh[None, :]).astype(int)


class CalibratedDirectionBEstimator(ClassifierMixin, BaseEstimator):
    """Wrap any Direction B estimator with strictly internal inner-CV RegimeAwareCalibrator."""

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
    ) -> "CalibratedDirectionBEstimator":
        X_raw = _ensure_raw_df(X)
        Y_df = pd.DataFrame(
            _ensure_target_arr(y),
            columns=TARGET_COLS,
            index=X_raw.index,
        )
        self.calibrator_ = fit_multiseed_calibrator(
            self.base_estimator,
            X_raw,
            Y_df,
            calibrator_template=self.calibrator_template,
            n_splits=int(self.n_inner_splits),
            seed=int(self.random_state),
        )
        est = clone(self.base_estimator)
        est.fit(X_raw, Y_df.to_numpy(dtype=int))
        self.fitted_base_ = est
        self.n_targets_ = Y_df.shape[1]
        self.classes_ = [np.array([0, 1], dtype=int) for _ in range(self.n_targets_)]
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        X_raw = _ensure_raw_df(X)
        p_raw = extract_positive_probs(self.fitted_base_, X_raw)
        return np.clip(self.calibrator_.calibrate_proba(p_raw, X_raw), 0.0, 1.0)

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        X_raw = _ensure_raw_df(X)
        p_raw = extract_positive_probs(self.fitted_base_, X_raw)
        return np.asarray(self.calibrator_.predict(p_raw, X_raw), dtype=int)


# ---------------------------------------------------------------------------
# Base Tree/GBDT Factories & High-Level V3 Model Builders
# ---------------------------------------------------------------------------


def make_v3_feature_engineer(
    fe_mode: str = "wt_norm_31_v3phys",
    selected_phys: Sequence[str] | None = None,
    screen_with_joint_cv: bool = False,
    random_state: int = RANDOM_SEED,
) -> GlassCeramicFeatureEngineerV3:
    """Create a GlassCeramicFeatureEngineerV3 configured for Direction B V3."""
    if fe_mode == "wt_norm_31_regime":
        return GlassCeramicFeatureEngineerV3(
            feature_set="wt_norm_31_regime",
            screen_with_joint_cv=False,
            random_state=random_state,
        )
    if fe_mode == "wt_norm_31_minphys_r2":
        return GlassCeramicFeatureEngineerV3(
            feature_set="wt_norm_31_minphys_r2",
            screen_with_joint_cv=False,
            random_state=random_state,
        )
    if fe_mode == "wt_norm_27_componly":
        comp_phys = (
            filter_composition_only_descriptors(selected_phys)
            if selected_phys is not None
            else None
        )
        return GlassCeramicFeatureEngineerV3(
            feature_set="wt_norm_27_componly",
            selected_phys_features=comp_phys,
            screen_with_joint_cv=screen_with_joint_cv,
            random_state=random_state,
        )
    return GlassCeramicFeatureEngineerV3(
        feature_set="wt_norm_31_v3phys",
        selected_phys_features=None if screen_with_joint_cv else list(selected_phys or []),
        screen_with_joint_cv=screen_with_joint_cv,
        random_state=random_state,
    )


def make_extratrees_core(
    n_estimators: int = 300,
    max_features: str | float = "sqrt",
    min_samples_leaf: int = 1,
    random_state: int = RANDOM_SEED,
    n_jobs: int = -1,
    **kwargs: Any,
) -> ExtraTreesClassifier:
    return ExtraTreesClassifier(
        n_estimators=int(n_estimators),
        max_features=max_features,
        min_samples_leaf=int(min_samples_leaf),
        random_state=int(random_state),
        n_jobs=n_jobs,
        **kwargs,
    )


def make_catboost_core(
    iterations: int = 400,
    depth: int = 6,
    learning_rate: float = 0.05,
    l2_leaf_reg: float = 5.0,
    thread_count: int = 8,
    random_state: int = RANDOM_SEED,
    **kwargs: Any,
) -> MultiOutputClassifier:
    return MultiOutputClassifier(
        _SampleWeightSafeBinaryEstimator(
            CatBoostClassifier(
                iterations=int(iterations),
                depth=int(depth),
                learning_rate=float(learning_rate),
                l2_leaf_reg=float(l2_leaf_reg),
                random_seed=int(random_state),
                verbose=0,
                thread_count=int(thread_count),
                **kwargs,
            )
        ),
        n_jobs=1,
    )


def make_lightgbm_core(
    n_estimators: int = 300,
    max_depth: int = 6,
    num_leaves: int = 31,
    learning_rate: float = 0.05,
    reg_lambda: float = 2.0,
    min_child_samples: int = 2,
    min_child_weight: float = 1e-4,
    random_state: int = RANDOM_SEED,
    **kwargs: Any,
) -> MultiOutputClassifier:
    return MultiOutputClassifier(
        _SampleWeightSafeBinaryEstimator(
            LGBMClassifier(
                n_estimators=int(n_estimators),
                max_depth=int(max_depth),
                num_leaves=int(num_leaves),
                learning_rate=float(learning_rate),
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=float(reg_lambda),
                min_child_samples=int(min_child_samples),
                min_child_weight=float(min_child_weight),
                random_state=int(random_state),
                verbose=-1,
                n_jobs=1,
                **kwargs,
            )
        ),
        n_jobs=1,
    )


def make_xgboost_core(
    n_estimators: int = 400,
    max_depth: int = 6,
    learning_rate: float = 0.05,
    reg_lambda: float = 2.0,
    min_child_weight: float = 0.01,
    random_state: int = RANDOM_SEED,
    **kwargs: Any,
) -> MultiOutputClassifier:
    return MultiOutputClassifier(
        _SampleWeightSafeBinaryEstimator(
            XGBClassifier(
                n_estimators=int(n_estimators),
                max_depth=int(max_depth),
                learning_rate=float(learning_rate),
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=float(reg_lambda),
                min_child_weight=float(min_child_weight),
                eval_metric="logloss",
                tree_method="hist",
                random_state=int(random_state),
                n_jobs=1,
                verbosity=0,
                **kwargs,
            )
        ),
        n_jobs=1,
    )


def build_tabpfn_v3_multilabel(
    device: str | None = "auto",
    fe_mode: str = "wt_norm_31_v3phys",
    selected_phys: Sequence[str] | None = None,
    ht_dropout_p: float = 0.15,
    w_comp: float = 0.0,
    n_estimators: int | str = "auto",
    random_state: int = RANDOM_SEED,
    ignore_pretraining_limits: bool = True,
) -> RegimeRoutedDirectionBEstimator:
    """Build B1_TabPFN_v3 with strict Regime A / Regime B isolation and optional CompOnly blend."""
    fe_a = make_v3_feature_engineer(fe_mode, selected_phys, random_state=random_state)
    fe_b = make_v3_feature_engineer(fe_mode, selected_phys, random_state=random_state)

    def _make_ml() -> MultiLabelDirectionBEstimator:
        base = make_tabpfn_v2_classifier(
            device=device,
            random_state=random_state,
            ignore_pretraining_limits=ignore_pretraining_limits,
            n_estimators=n_estimators,
        )
        return MultiLabelDirectionBEstimator(
            base_estimator=base,
            feature_engineer=None,
            ht_dropout_p=0.0,
            use_rare_class_guard=False,
            clear_cuda_cache_per_label=True,
            random_state=random_state,
            n_jobs=1,
        )

    componly_est = _make_ml() if float(w_comp) > 0.0 else None
    componly_fe = (
        make_v3_feature_engineer("wt_norm_27_componly", selected_phys, random_state=random_state)
        if float(w_comp) > 0.0
        else None
    )

    return RegimeRoutedDirectionBEstimator(
        estimator_a=_make_ml(),
        estimator_b=_make_ml(),
        feature_engineer_a=fe_a,
        feature_engineer_b=fe_b,
        componly_estimator=componly_est,
        componly_feature_engineer=componly_fe,
        w_comp=float(w_comp),
        ht_dropout_p=float(ht_dropout_p),
        use_sample_weight=False,
        zero_inactive_targets=True,
        clear_cuda_cache_after_branch=True,
        random_state=random_state,
    )


def build_tabicl_v3_multilabel(
    device: str | None = "auto",
    fe_mode: str = "wt_norm_31_v3phys",
    selected_phys: Sequence[str] | None = None,
    ht_dropout_p: float = 0.15,
    w_comp: float = 0.0,
    n_estimators: int = 8,
    kv_cache: bool | str = True,
    random_state: int = RANDOM_SEED,
) -> RegimeRoutedDirectionBEstimator:
    """Build B2_TabICL_v3_MO with strict Regime A / Regime B isolation and optional CompOnly blend."""
    fe_a = make_v3_feature_engineer(fe_mode, selected_phys, random_state=random_state)
    fe_b = make_v3_feature_engineer(fe_mode, selected_phys, random_state=random_state)

    def _make_ml() -> MultiLabelDirectionBEstimator:
        base = make_tabicl_v2_classifier(
            device=device,
            random_state=random_state,
            kv_cache=kv_cache,
            n_estimators=n_estimators,
        )
        return _OffloadableMultiLabelDirectionBEstimator(
            base_estimator=base,
            feature_engineer=None,
            ht_dropout_p=0.0,
            use_rare_class_guard=False,
            clear_cuda_cache_per_label=True,
            random_state=random_state,
            n_jobs=1,
        )

    componly_est = _make_ml() if float(w_comp) > 0.0 else None
    componly_fe = (
        make_v3_feature_engineer("wt_norm_27_componly", selected_phys, random_state=random_state)
        if float(w_comp) > 0.0
        else None
    )

    return RegimeRoutedDirectionBEstimator(
        estimator_a=_make_ml(),
        estimator_b=_make_ml(),
        feature_engineer_a=fe_a,
        feature_engineer_b=fe_b,
        componly_estimator=componly_est,
        componly_feature_engineer=componly_fe,
        w_comp=float(w_comp),
        ht_dropout_p=float(ht_dropout_p),
        use_sample_weight=False,
        zero_inactive_targets=True,
        clear_cuda_cache_after_branch=True,
        random_state=random_state,
    )


def build_tabicl_v3_lp23(
    device: str | None = "auto",
    fe_mode: str = "wt_norm_31_v3phys",
    selected_phys: Sequence[str] | None = None,
    ht_dropout_p: float = 0.15,
    w_comp: float = 0.0,
    lam: float = 0.65,
    n_estimators: int = 8,
    empty_conf_thresh: float = 0.50,
    random_state: int = RANDOM_SEED,
) -> RegimeRoutedDirectionBEstimator:
    """Build B2_TabICL_v3_LP23 with strict Regime A / Regime B isolation.

    LP heads use ``kv_cache=False, support_many_classes=True``; binary marginal heads
    use ``kv_cache=True``. Hard-enforces ``use_sample_weight=False``.
    """
    fe_a = make_v3_feature_engineer(fe_mode, selected_phys, random_state=random_state)
    fe_b = make_v3_feature_engineer(fe_mode, selected_phys, random_state=random_state)

    def _make_lp23() -> LabelPowersetHybridClassifier:
        # Keep batch_size bounded so 23-class LP with kv_cache=False never spills 8 GB VRAM
        lp_batch = 2 if int(n_estimators) >= 16 else 4
        marg_batch = 4 if int(n_estimators) >= 16 else 8
        lp_head = make_tabicl_v2_classifier(
            device=device,
            random_state=random_state,
            kv_cache=False,
            support_many_classes=True,
            n_estimators=n_estimators,
            batch_size=lp_batch,
        )
        marg_base = make_tabicl_v2_classifier(
            device=device,
            random_state=random_state,
            kv_cache=True,
            n_estimators=n_estimators,
            batch_size=marg_batch,
        )
        marg_head = _OffloadableMultiLabelDirectionBEstimator(
            base_estimator=marg_base,
            feature_engineer=None,
            ht_dropout_p=0.0,
            use_rare_class_guard=False,
            clear_cuda_cache_per_label=True,
            random_state=random_state,
            n_jobs=1,
        )
        return LabelPowersetHybridClassifier(
            lp_estimator=lp_head,
            marg_estimator=marg_head,
            feature_engineer=None,
            lam=float(lam),
            threshold=0.5,
            empty_conf_thresh=float(empty_conf_thresh),
            random_state=random_state,
        )

    componly_est = _make_lp23() if float(w_comp) > 0.0 else None
    componly_fe = (
        make_v3_feature_engineer("wt_norm_27_componly", selected_phys, random_state=random_state)
        if float(w_comp) > 0.0
        else None
    )

    return RegimeRoutedDirectionBEstimator(
        estimator_a=_make_lp23(),
        estimator_b=_make_lp23(),
        feature_engineer_a=fe_a,
        feature_engineer_b=fe_b,
        componly_estimator=componly_est,
        componly_feature_engineer=componly_fe,
        w_comp=float(w_comp),
        ht_dropout_p=float(ht_dropout_p),
        use_sample_weight=False,
        zero_inactive_targets=False,
        clear_cuda_cache_after_branch=True,
        random_state=random_state,
    )


def build_realmlp_td_v3_multilabel(
    device: str | None = "auto",
    fe_mode: str = "wt_norm_31_v3phys",
    selected_phys: Sequence[str] | None = None,
    ht_dropout_p: float = 0.15,
    n_bag: int = 3,
    subsample_frac: float = 0.85,
    min_samples_for_val: int = 5,
    n_epochs: int | None = None,
    random_state: int = RANDOM_SEED,
    verbosity: int = 0,
) -> RegimeRoutedDirectionBEstimator:
    """Build stabilized B3_RealMLP_TD_v3 (RegimeRouted + Quantile/Standard + outer bagging)."""
    fe_a = make_v3_feature_engineer(fe_mode, selected_phys, random_state=random_state)
    fe_b = make_v3_feature_engineer(fe_mode, selected_phys, random_state=random_state)

    def _make_bagged() -> StratifiedBaggedDirectionBEstimator:
        base = make_realmlp_td_classifier(
            device=device,
            random_state=random_state,
            verbosity=verbosity,
            n_cv=1,
            val_fraction=0.2,
            n_epochs=n_epochs,
        )
        return StratifiedBaggedDirectionBEstimator(
            base_estimator=base,
            n_bag=n_bag,
            subsample_frac=subsample_frac,
            min_samples_for_val=min_samples_for_val,
            use_quantile_scaler=True,
            clear_cuda_cache_per_label=True,
            random_state=random_state,
        )

    return RegimeRoutedDirectionBEstimator(
        estimator_a=_make_bagged(),
        estimator_b=_make_bagged(),
        feature_engineer_a=fe_a,
        feature_engineer_b=fe_b,
        w_comp=0.0,
        ht_dropout_p=float(ht_dropout_p),
        use_sample_weight=False,
        zero_inactive_targets=True,
        clear_cuda_cache_after_branch=True,
        random_state=random_state,
    )


def build_tabm_d_v3_multilabel(
    device: str | None = "auto",
    fe_mode: str = "wt_norm_31_v3phys",
    selected_phys: Sequence[str] | None = None,
    ht_dropout_p: float = 0.15,
    n_bag: int = 3,
    subsample_frac: float = 0.85,
    min_samples_for_val: int = 5,
    n_epochs: int | None = None,
    random_state: int = RANDOM_SEED,
    verbosity: int = 0,
) -> RegimeRoutedDirectionBEstimator:
    """Build stabilized B4_TabM_D_v3 (RegimeRouted + Quantile/Standard + outer bagging)."""
    fe_a = make_v3_feature_engineer(fe_mode, selected_phys, random_state=random_state)
    fe_b = make_v3_feature_engineer(fe_mode, selected_phys, random_state=random_state)

    def _make_bagged() -> StratifiedBaggedDirectionBEstimator:
        base = make_tabm_d_classifier(
            device=device,
            random_state=random_state,
            verbosity=verbosity,
            n_cv=1,
            val_fraction=0.2,
            n_epochs=n_epochs,
            val_metric_name="cross_entropy",
        )
        return StratifiedBaggedDirectionBEstimator(
            base_estimator=base,
            n_bag=n_bag,
            subsample_frac=subsample_frac,
            min_samples_for_val=min_samples_for_val,
            use_quantile_scaler=True,
            clear_cuda_cache_per_label=True,
            random_state=random_state,
        )

    return RegimeRoutedDirectionBEstimator(
        estimator_a=_make_bagged(),
        estimator_b=_make_bagged(),
        feature_engineer_a=fe_a,
        feature_engineer_b=fe_b,
        w_comp=0.0,
        ht_dropout_p=float(ht_dropout_p),
        use_sample_weight=False,
        zero_inactive_targets=True,
        clear_cuda_cache_after_branch=True,
        random_state=random_state,
    )


def build_tree_v3_estimator(
    tree_kind: Literal["extratrees", "catboost", "lightgbm", "xgboost"],
    fe_mode: str = "wt_norm_31_v3phys",
    selected_phys: Sequence[str] | None = None,
    p_drop: float = 0.20,
    copy_weight: float = 0.50,
    comp_weight_alpha: float = 0.50,
    w_comp: float = 0.40,
    random_state: int = RANDOM_SEED,
    core_kwargs: dict[str, Any] | None = None,
) -> CompOnlyHTBlendTreeEstimator:
    """Build B5..B8 Tree/GBDT V3 estimator (RegimeRouted + v3phys + CompOnlyHTBlend)."""
    kw = dict(core_kwargs or {})
    if tree_kind == "extratrees":
        make_core = lambda: make_extratrees_core(random_state=random_state, **kw)
    elif tree_kind == "catboost":
        make_core = lambda: make_catboost_core(random_state=random_state, **kw)
    elif tree_kind == "lightgbm":
        make_core = lambda: make_lightgbm_core(random_state=random_state, **kw)
    elif tree_kind == "xgboost":
        make_core = lambda: make_xgboost_core(random_state=random_state, **kw)
    else:
        raise ValueError(f"Unknown tree_kind: {tree_kind}")

    fe_a = make_v3_feature_engineer(fe_mode, selected_phys, random_state=random_state)
    fe_b = make_v3_feature_engineer(fe_mode, selected_phys, random_state=random_state)
    primary = RegimeRoutedForest(
        estimator_a=make_core(),
        estimator_b=make_core(),
        feature_engineer_a=fe_a,
        feature_engineer_b=fe_b,
        p_drop=float(p_drop),
        copy_weight=float(copy_weight),
        comp_weight_alpha=float(comp_weight_alpha),
        use_sample_weight=True,
        zero_inactive_targets=True,
        random_state=random_state,
    )

    fe_comp = make_v3_feature_engineer(
        "wt_norm_27_componly", selected_phys, random_state=random_state
    )
    return CompOnlyHTBlendTreeEstimator(
        primary_estimator=primary,
        componly_estimator=make_core(),
        componly_feature_engineer=fe_comp,
        w_comp=float(w_comp),
        comp_weight_alpha=float(comp_weight_alpha),
        random_state=random_state,
    )


# ---------------------------------------------------------------------------
# Config-driven factory exports (required by M4 src/run_stacking_v3.py)
# ---------------------------------------------------------------------------


def make_direction_b_v3_estimator(
    model_name: str,
    cfg: dict[str, Any] | None = None,
    selected_phys: Sequence[str] | None = None,
    device: str = "cuda",
    random_state: int = RANDOM_SEED,
    **overrides: Any,
) -> BaseEstimator:
    """Instantiate any Direction B V3 estimator from config dictionary + selected_phys."""
    dev = resolve_torch_device(device)
    model_cfgs = dict((cfg or {}).get("model_configs", {}))
    m_cfg: dict[str, Any] = dict(model_cfgs.get(model_name, {}))
    if not m_cfg and cfg is not None and model_name not in ("model_configs",):
        # Also allow direct per-model flat cfg dict
        if any(
            k in cfg
            for k in (
                "fe_mode",
                "ht_dropout_p",
                "p_drop",
                "w_comp",
                "lam",
                "n_estimators",
                "comp_weight_alpha",
                "n_bag",
            )
        ):
            m_cfg = dict(cfg)
    m_cfg.update(overrides)

    fe_mode = str(m_cfg.get("fe_mode", "wt_norm_31_v3phys"))
    phys = list(selected_phys) if selected_phys is not None else list((cfg or {}).get("selected_phys", []))

    if model_name == "B1_TabPFN_v3":
        return build_tabpfn_v3_multilabel(
            device=dev,
            fe_mode=fe_mode,
            selected_phys=phys,
            ht_dropout_p=float(m_cfg.get("ht_dropout_p", 0.15)),
            w_comp=float(m_cfg.get("w_comp", 0.0)),
            n_estimators=m_cfg.get("n_estimators", "auto"),
            random_state=random_state,
        )

    if model_name == "B2_TabICL_v3_MO":
        return build_tabicl_v3_multilabel(
            device=dev,
            fe_mode=fe_mode,
            selected_phys=phys,
            ht_dropout_p=float(m_cfg.get("ht_dropout_p", 0.15)),
            w_comp=float(m_cfg.get("w_comp", 0.0)),
            n_estimators=int(m_cfg.get("n_estimators", 8)),
            kv_cache=m_cfg.get("kv_cache", True),
            random_state=random_state,
        )

    if model_name == "B2_TabICL_v3_LP23":
        return build_tabicl_v3_lp23(
            device=dev,
            fe_mode=fe_mode,
            selected_phys=phys,
            ht_dropout_p=float(m_cfg.get("ht_dropout_p", 0.15)),
            w_comp=float(m_cfg.get("w_comp", 0.0)),
            lam=float(m_cfg.get("lam", 0.65)),
            n_estimators=int(m_cfg.get("n_estimators", 8)),
            empty_conf_thresh=float(m_cfg.get("empty_conf_thresh", 0.50)),
            random_state=random_state,
        )

    if model_name in ("B3_RealMLP_TD_v3", "B3_RealMLP_TD"):
        return build_realmlp_td_v3_multilabel(
            device=dev,
            fe_mode=fe_mode,
            selected_phys=phys,
            ht_dropout_p=float(m_cfg.get("ht_dropout_p", 0.15)),
            n_bag=int(m_cfg.get("n_bag", 3)),
            subsample_frac=float(m_cfg.get("subsample_frac", 0.85)),
            min_samples_for_val=int(m_cfg.get("min_samples_for_val", 5)),
            n_epochs=m_cfg.get("n_epochs", None),
            random_state=random_state,
        )

    if model_name in ("B4_TabM_D_v3", "B4_TabM_D"):
        return build_tabm_d_v3_multilabel(
            device=dev,
            fe_mode=fe_mode,
            selected_phys=phys,
            ht_dropout_p=float(m_cfg.get("ht_dropout_p", 0.15)),
            n_bag=int(m_cfg.get("n_bag", 3)),
            subsample_frac=float(m_cfg.get("subsample_frac", 0.85)),
            min_samples_for_val=int(m_cfg.get("min_samples_for_val", 5)),
            n_epochs=m_cfg.get("n_epochs", None),
            random_state=random_state,
        )

    tree_map: dict[str, Literal["extratrees", "catboost", "lightgbm", "xgboost"]] = {
        "B5_ExtraTrees_v3": "extratrees",
        "B6_CatBoost_v3": "catboost",
        "B7_LightGBM_v3": "lightgbm",
        "B8_XGBoost_v3": "xgboost",
    }
    if model_name in tree_map:
        return build_tree_v3_estimator(
            tree_kind=tree_map[model_name],
            fe_mode=fe_mode,
            selected_phys=phys,
            p_drop=float(m_cfg.get("p_drop", 0.20)),
            copy_weight=float(m_cfg.get("copy_weight", 0.50)),
            comp_weight_alpha=float(m_cfg.get("comp_weight_alpha", 0.50)),
            w_comp=float(m_cfg.get("w_comp", 0.40)),
            random_state=random_state,
            core_kwargs=m_cfg.get("core_kwargs", None),
        )

    if model_name in ("B5_ExtraTrees_v3_Cal", "B6_CatBoost_v3_Cal"):
        base_name = model_name.removesuffix("_Cal")
        base_est = make_direction_b_v3_estimator(
            base_name,
            cfg=cfg,
            selected_phys=phys,
            device=dev,
            random_state=random_state,
        )
        cal_cfg = dict(m_cfg.get("calibrator_cfg", {}))
        cal_tmpl = RegimeAwareCalibrator(
            method=cal_cfg.get("method", "regime_threshold"),
            reg_lambda=float(cal_cfg.get("reg_lambda", 0.05)),
            min_support=int(cal_cfg.get("min_support", 8)),
            rescue_floor=cal_cfg.get("rescue_floor", None),
        )
        return CalibratedDirectionBEstimator(
            base_estimator=base_est,
            calibrator_template=cal_tmpl,
            n_inner_splits=int(m_cfg.get("n_inner_splits", 3)),
            random_state=random_state,
        )

    raise ValueError(f"Unknown Direction B V3 model name: {model_name}")


def build_direction_b_v3_templates(
    best_cfg: dict[str, Any] | None = None,
    selected_phys: Sequence[str] | None = None,
    device: str = "cuda",
    random_state: int = RANDOM_SEED,
    include_retired: bool = False,
    **overrides: Any,
) -> dict[str, BaseEstimator]:
    """Build dict of active (and optionally retired) Direction B V3 estimator templates for M4."""
    cfg = dict(best_cfg or {})
    phys = list(selected_phys) if selected_phys is not None else list(cfg.get("selected_phys", []))

    default_active = [
        "B1_TabPFN_v3",
        "B2_TabICL_v3_MO",
        "B2_TabICL_v3_LP23",
        "B5_ExtraTrees_v3",
        "B6_CatBoost_v3",
        "B7_LightGBM_v3",
        "B8_XGBoost_v3",
    ]
    active_names = list(cfg.get("active_models", default_active))
    retired_names = list(cfg.get("retired_models", list(RETIRED_DIRECTION_B_MODELS_DEFAULT)))

    target_names = list(active_names)
    if include_retired:
        for rname in retired_names:
            if rname not in target_names:
                target_names.append(rname)

    templates: dict[str, BaseEstimator] = {}
    for name in target_names:
        templates[name] = make_direction_b_v3_estimator(
            model_name=name,
            cfg=cfg,
            selected_phys=phys,
            device=device,
            random_state=random_state,
            **overrides,
        )
    return templates

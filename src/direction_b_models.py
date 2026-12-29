"""Direction B: GPU SOTA tabular models, rare-class guards, and multi-label wrappers.

Provides non-interactive factories and sklearn-compatible multi-label wrappers for:
  - TabPFN v2 (``ModelVersion.V2``, Apache-2.0 open weights, no interactive browser auth)
  - TabICL v2 (``TabICLClassifier`` with ``kv_cache=True`` for binary heads, or
    ``kv_cache=False, support_many_classes=True`` for 23-class Label Powerset)
  - RealMLP-TD (``pytabkit.RealMLP_TD_Classifier``)
  - TabM-D (``pytabkit.TabM_D_Classifier``)

All multi-label Direction B estimators expose:
  - ``predict_proba(X) -> np.ndarray`` of shape ``(n_samples, n_targets)`` in ``[0, 1]``
  - ``predict(X) -> np.ndarray`` of shape ``(n_samples, n_targets)`` in ``{0, 1}``
and enforce CUDA memory safety (``n_jobs=1`` across targets, optional
``torch.cuda.empty_cache()``), unweighted HT-Dropout row replication (never passing
``sample_weight`` to models that do not support it), and rare-class safety for
``min(n_pos, n_neg) < 5`` (including single-class folds).
"""

from __future__ import annotations

import inspect
import os
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedShuffleSplit

from src.config import HEAT_TREATMENT_COLS, RANDOM_SEED, RAW_FEATURE_COLS, TARGET_COLS
from src.data_utils import SafeBinaryEstimator
from src.features_v2 import compute_regime_flags
from src.metrics import extract_positive_probs


# ---------------------------------------------------------------------------
# Device & CUDA memory helpers
# ---------------------------------------------------------------------------


def resolve_torch_device(device: str | None = "auto") -> str:
    """Resolve requested device ('auto', 'cuda', 'cpu', ...) without hard-failing."""
    import torch

    if device is None or device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return str(device)


def clear_cuda_cache() -> None:
    """Release cached PyTorch CUDA allocations if CUDA is available."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _ensure_raw_df(X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        if all(c in X.columns for c in RAW_FEATURE_COLS):
            return X[RAW_FEATURE_COLS].copy()
        return X.copy()
    arr = np.asarray(X, dtype=float)
    if arr.ndim == 2 and arr.shape[1] == len(RAW_FEATURE_COLS):
        return pd.DataFrame(arr, columns=RAW_FEATURE_COLS)
    return pd.DataFrame(arr)


def _ensure_target_arr(Y: pd.DataFrame | np.ndarray) -> np.ndarray:
    if isinstance(Y, pd.DataFrame):
        if all(c in Y.columns for c in TARGET_COLS):
            return Y[TARGET_COLS].to_numpy(dtype=int)
        return Y.to_numpy(dtype=int)
    return np.asarray(Y, dtype=int)


def _to_numeric_matrix(X: pd.DataFrame | np.ndarray, dtype: Any = np.float32) -> np.ndarray:
    if isinstance(X, pd.DataFrame):
        return X.to_numpy(dtype=dtype)
    return np.asarray(X, dtype=dtype)


# ---------------------------------------------------------------------------
# Unweighted HT-Dropout row replication (no sample_weight)
# ---------------------------------------------------------------------------


def apply_ht_dropout_replication(
    X: pd.DataFrame | np.ndarray,
    Y: pd.DataFrame | np.ndarray,
    p_drop: float = 0.20,
    random_state: int = RANDOM_SEED,
    n_replicates: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministically append HT=0 copies for multi-component rows without sample_weight.

    Must be applied to raw 33-col ``X`` *before* feature engineering so derived thermal
    features and regime flags (``is_ht_missing=1.0``, ``is_ternary_phase_diagram=0.0``)
    are recomputed consistently with ``HT-Masked-CV`` and ``Gen-29`` ``Regime A0``.
    """
    X_df = _ensure_raw_df(X)
    if isinstance(Y, pd.DataFrame):
        Y_df = Y.astype(int).copy()
    else:
        Y_arr = np.asarray(Y, dtype=int)
        cols = TARGET_COLS if Y_arr.ndim == 2 and Y_arr.shape[1] == len(TARGET_COLS) else None
        Y_df = pd.DataFrame(Y_arr, columns=cols, index=X_df.index)

    n_orig = len(X_df)
    if p_drop <= 0.0 or n_orig == 0 or n_replicates <= 0:
        return X_df, Y_df

    flags = compute_regime_flags(X_df)
    is_ternary = flags["is_ternary_phase_diagram"].to_numpy(dtype=float) > 0.5
    is_ht_missing = flags["is_ht_missing"].to_numpy(dtype=float) > 0.5
    mc_ht_present = (~is_ternary) & (~is_ht_missing)
    mc_indices = np.where(mc_ht_present)[0]

    if len(mc_indices) == 0:
        return X_df, Y_df

    n_drop = max(1, int(round(float(p_drop) * len(mc_indices))))
    n_drop = min(n_drop, len(mc_indices))

    rng = np.random.default_rng(int(random_state))
    chosen = np.sort(rng.choice(mc_indices, size=n_drop, replace=False))

    x_parts = [X_df]
    y_parts = [Y_df]
    for _ in range(int(n_replicates)):
        X_copies = X_df.iloc[chosen].copy()
        X_copies[HEAT_TREATMENT_COLS] = 0.0
        Y_copies = Y_df.iloc[chosen].copy()
        x_parts.append(X_copies)
        y_parts.append(Y_copies)

    X_aug = pd.concat(x_parts, axis=0, ignore_index=True)
    Y_aug = pd.concat(y_parts, axis=0, ignore_index=True)
    return X_aug, Y_aug


def make_ht_dropout_replication_fn(
    p_drop: float = 0.20,
    n_replicates: int = 1,
):
    """Return a ``ht_dropout_fn(X, Y, seed) -> (X_aug, Y_aug, None)`` for validation.py."""

    def _fn(
        X: pd.DataFrame,
        Y: pd.DataFrame,
        fold_seed: int,
    ) -> tuple[pd.DataFrame, pd.DataFrame, None]:
        X_aug, Y_aug = apply_ht_dropout_replication(
            X,
            Y,
            p_drop=p_drop,
            random_state=fold_seed,
            n_replicates=n_replicates,
        )
        return X_aug, Y_aug, None

    return _fn


# ---------------------------------------------------------------------------
# Rare-class guard for RealMLP / TabM & pytabkit internal validation splits
# ---------------------------------------------------------------------------


def _is_tabm_estimator(est: Any) -> bool:
    cls_name = type(est).__name__.lower()
    return "tabm" in cls_name


def _supports_no_val_fit(est: Any) -> bool:
    """Return True if estimator supports n_cv=1, val_fraction=0.0 without crashing."""
    if _is_tabm_estimator(est):
        # TabMSubSplitInterface explicitly raises ValueError when val_idxs is None.
        return False
    if hasattr(est, "get_params"):
        params = est.get_params(deep=False)
        return "val_fraction" in params and "n_cv" in params
    return False


def _align_binary_proba(raw_proba: np.ndarray, est_classes: list[Any]) -> np.ndarray:
    n_samples = len(raw_proba)
    proba = np.zeros((n_samples, 2), dtype=float)
    arr = np.asarray(raw_proba, dtype=float)
    if arr.ndim == 1:
        arr = np.column_stack([1.0 - arr, arr])

    if 1 in est_classes and 0 in est_classes and arr.shape[1] >= 2:
        idx0 = est_classes.index(0)
        idx1 = est_classes.index(1)
        proba[:, 0] = arr[:, idx0]
        proba[:, 1] = arr[:, idx1]
    elif 1 in est_classes:
        idx1 = est_classes.index(1)
        proba[:, 1] = arr[:, idx1]
        proba[:, 0] = 1.0 - proba[:, 1]
    else:
        idx0 = est_classes.index(0)
        proba[:, 0] = arr[:, idx0]
        proba[:, 1] = 1.0 - proba[:, 0]

    return np.clip(proba, 0.0, 1.0)


class RareClassGuardedBinaryEstimator(ClassifierMixin, BaseEstimator):
    """Binary wrapper guarding RealMLP/TabM against rare-class split failures.

    Behavior by minority class count ``min(n_pos, n_neg)``:
      - ``0`` (single-class training fold): deterministic constant predictor
        (matching ``SafeBinaryEstimator``), exposing ``classes_ = np.array([0, 1])``.
      - ``1 .. min_samples_for_val - 1`` (default ``< 5``, e.g., ``KMK`` or
        ``LiAlSi3O8`` in ``GroupCV-5``): disables internal stratified validation
        (``n_cv=1, val_fraction=0.0``) when supported (e.g., ``RealMLP`` when
        ``min_count >= 2`` and ``allow_no_val_fit=True``), or falls back cleanly
        to a deterministic regularized ``RandomForestClassifier`` (or user-provided
        ``fallback_estimator``).
      - ``>= min_samples_for_val``: clones ``estimator`` and, for ``pytabkit``
        estimators with ``n_cv == 1`` and ``val_fraction > 0``, supplies a
        deterministic ``StratifiedShuffleSplit`` ``val_idxs`` so neither train nor
        val loses all minority samples under unstratified random splitting.
    """

    def __init__(
        self,
        estimator: BaseEstimator | None = None,
        min_samples_for_val: int = 5,
        allow_no_val_fit: bool = True,
        fallback_estimator: BaseEstimator | None = None,
        random_state: int = RANDOM_SEED,
        use_stratified_val_split: bool = True,
        clear_cache: bool = True,
    ) -> None:
        self.estimator = estimator
        self.min_samples_for_val = min_samples_for_val
        self.allow_no_val_fit = allow_no_val_fit
        self.fallback_estimator = fallback_estimator
        self.random_state = random_state
        self.use_stratified_val_split = use_stratified_val_split
        self.clear_cache = clear_cache

    def _make_fallback(self) -> SafeBinaryEstimator:
        if self.fallback_estimator is not None:
            fb = clone(self.fallback_estimator)
        else:
            fb = RandomForestClassifier(
                n_estimators=200,
                max_features="sqrt",
                min_samples_leaf=2,
                random_state=self.random_state,
                n_jobs=1,
            )
        return SafeBinaryEstimator(fb)

    def fit(self, X: Any, y: Any) -> "RareClassGuardedBinaryEstimator":
        X_arr = _to_numeric_matrix(X, dtype=np.float32)
        y_arr = np.asarray(y).ravel().astype(int)
        self.classes_ = np.array([0, 1], dtype=int)

        n_pos = int((y_arr == 1).sum())
        n_neg = int((y_arr == 0).sum())
        min_count = min(n_pos, n_neg)

        if min_count == 0 or np.unique(y_arr).size < 2:
            self._mode_ = "constant"
            self._constant_class_ = 1 if n_pos > 0 else 0
            self.fitted_estimator_ = None
            return self

        if self.estimator is None:
            self._mode_ = "fallback"
            fb = self._make_fallback()
            fb.fit(X_arr, y_arr)
            self.fitted_estimator_ = fb
            return self

        if min_count < int(self.min_samples_for_val):
            # Try disabling internal stratified validation when supported & >= 2 minority samples
            if self.allow_no_val_fit and min_count >= 2 and _supports_no_val_fit(self.estimator):
                try:
                    est = clone(self.estimator)
                    params = est.get_params(deep=False)
                    override: dict[str, Any] = {"n_cv": 1, "val_fraction": 0.0}
                    if "n_refit" in params:
                        override["n_refit"] = 0
                    if "calibration_method" in params:
                        override["calibration_method"] = None
                    est.set_params(**override)
                    est.fit(X_arr, y_arr)
                    self._mode_ = "no_val"
                    self.fitted_estimator_ = est
                    if self.clear_cache:
                        clear_cuda_cache()
                    return self
                except Exception:
                    if self.clear_cache:
                        clear_cuda_cache()

            self._mode_ = "fallback"
            fb = self._make_fallback()
            fb.fit(X_arr, y_arr)
            self.fitted_estimator_ = fb
            return self

        # min_count >= min_samples_for_val: fit primary estimator with safe stratified val_idxs
        est = clone(self.estimator)
        fit_kwargs: dict[str, Any] = {}
        try:
            sig = inspect.signature(est.fit)
            if (
                self.use_stratified_val_split
                and "val_idxs" in sig.parameters
                and hasattr(est, "get_params")
            ):
                params = est.get_params(deep=False)
                n_cv = int(params.get("n_cv") or 1)
                val_frac = float(params.get("val_fraction") or 0.0)
                if n_cv == 1 and 0.0 < val_frac < 1.0:
                    n_val = max(2, int(round(len(y_arr) * val_frac)))
                    if n_val <= len(y_arr) - 2:
                        sss = StratifiedShuffleSplit(
                            n_splits=1,
                            test_size=n_val,
                            random_state=int(self.random_state),
                        )
                        _, val_idx = next(sss.split(X_arr, y_arr))
                        fit_kwargs["val_idxs"] = np.asarray(val_idx, dtype=np.int64)
        except Exception:
            fit_kwargs = {}

        est.fit(X_arr, y_arr, **fit_kwargs)
        self._mode_ = "primary"
        self.fitted_estimator_ = est
        if self.clear_cache:
            clear_cuda_cache()
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        X_arr = _to_numeric_matrix(X, dtype=np.float32)
        n_samples = len(X_arr)
        if self._mode_ == "constant":
            out = np.zeros((n_samples, 2), dtype=float)
            out[:, self._constant_class_] = 1.0
            return out

        raw = np.asarray(self.fitted_estimator_.predict_proba(X_arr), dtype=float)
        est_classes = list(getattr(self.fitted_estimator_, "classes_", [0, 1]))
        if self.clear_cache and self._mode_ in ("primary", "no_val"):
            clear_cuda_cache()
        return _align_binary_proba(raw, est_classes)

    def predict(self, X: Any) -> np.ndarray:
        probs = self.predict_proba(X)
        return (probs[:, 1] >= 0.5).astype(int)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        return tags


# ---------------------------------------------------------------------------
# Non-interactive SOTA base estimator factories
# ---------------------------------------------------------------------------


def make_tabpfn_v2_classifier(
    device: str | None = "auto",
    random_state: int = RANDOM_SEED,
    ignore_pretraining_limits: bool = True,
    n_estimators: int | str = "auto",
    fit_mode: str = "fit_preprocessors",
    **kwargs: Any,
) -> Any:
    """Create a non-interactive TabPFN v2 classifier (Apache-2.0 open weights)."""
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion

    dev = resolve_torch_device(device)
    os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
    return TabPFNClassifier.create_default_for_version(
        ModelVersion.V2,
        device=dev,
        random_state=random_state,
        ignore_pretraining_limits=ignore_pretraining_limits,
        n_estimators=n_estimators,
        fit_mode=fit_mode,
        n_preprocessing_jobs=1,
        show_progress_bar=False,
        **kwargs,
    )


def make_tabicl_v2_classifier(
    device: str | None = "auto",
    random_state: int = RANDOM_SEED,
    kv_cache: bool | str = True,
    n_estimators: int = 8,
    checkpoint_version: str = "tabicl-classifier-v2-20260212.ckpt",
    allow_auto_download: bool = True,
    support_many_classes: bool = True,
    batch_size: int | None = 8,
    verbose: bool = False,
    **kwargs: Any,
) -> Any:
    """Create a non-interactive TabICL v2 classifier."""
    from tabicl import TabICLClassifier

    dev = resolve_torch_device(device)
    return TabICLClassifier(
        n_estimators=n_estimators,
        kv_cache=kv_cache,
        checkpoint_version=checkpoint_version,
        allow_auto_download=allow_auto_download,
        support_many_classes=support_many_classes,
        batch_size=batch_size,
        device=dev,
        random_state=random_state,
        n_jobs=1,
        verbose=verbose,
        **kwargs,
    )


def make_realmlp_td_classifier(
    device: str | None = "auto",
    random_state: int = RANDOM_SEED,
    verbosity: int = 0,
    n_cv: int = 1,
    val_fraction: float = 0.2,
    n_epochs: int | None = None,
    **kwargs: Any,
) -> Any:
    """Create a pytabkit RealMLP-TD classifier with GPU/CPU safety."""
    from pytabkit import RealMLP_TD_Classifier

    dev = resolve_torch_device(device)
    init_kwargs: dict[str, Any] = {
        "device": dev,
        "random_state": random_state,
        "verbosity": verbosity,
        "n_cv": n_cv,
        "val_fraction": val_fraction,
    }
    if n_epochs is not None:
        init_kwargs["n_epochs"] = int(n_epochs)
    init_kwargs.update(kwargs)
    return RealMLP_TD_Classifier(**init_kwargs)


def make_tabm_d_classifier(
    device: str | None = "auto",
    random_state: int = RANDOM_SEED,
    verbosity: int = 0,
    n_cv: int = 1,
    val_fraction: float = 0.2,
    n_epochs: int | None = None,
    **kwargs: Any,
) -> Any:
    """Create a pytabkit TabM-D classifier with GPU/CPU safety."""
    from pytabkit import TabM_D_Classifier

    dev = resolve_torch_device(device)
    init_kwargs: dict[str, Any] = {
        "device": dev,
        "random_state": random_state,
        "verbosity": verbosity,
        "n_cv": n_cv,
        "val_fraction": val_fraction,
    }
    if n_epochs is not None:
        init_kwargs["n_epochs"] = int(n_epochs)
    init_kwargs.update(kwargs)
    return TabM_D_Classifier(**init_kwargs)


# ---------------------------------------------------------------------------
# Multi-label Direction B wrapper & ready-to-run model builders
# ---------------------------------------------------------------------------


def _wrap_binary_estimator(
    est: BaseEstimator,
    use_rare_class_guard: bool,
    min_samples_for_val: int,
    random_state: int,
    clear_cuda_cache_per_label: bool,
) -> BaseEstimator:
    if isinstance(est, (SafeBinaryEstimator, RareClassGuardedBinaryEstimator)):
        return clone(est)
    if use_rare_class_guard:
        return RareClassGuardedBinaryEstimator(
            estimator=clone(est),
            min_samples_for_val=min_samples_for_val,
            random_state=random_state,
            clear_cache=clear_cuda_cache_per_label,
        )
    return SafeBinaryEstimator(clone(est))


class MultiLabelDirectionBEstimator(ClassifierMixin, BaseEstimator):
    """Sequential per-label multi-label wrapper for GPU/foundation Direction B models.

    Features:
      - Never passes ``sample_weight`` to wrapped estimators.
      - Optional unweighted HT-Dropout row replication applied to raw 33-col ``X``
        before ``feature_engineer``.
      - Wraps each binary target head in ``RareClassGuardedBinaryEstimator`` or
        ``SafeBinaryEstimator`` so rare/single-class folds never crash.
      - Enforces sequential execution (``n_jobs=1``) and optional CUDA cache cleanup
        per target to stay well within 8 GB VRAM.
      - Returns ``(n_samples, n_targets)`` from ``predict_proba`` and ``predict``.
    """

    def __init__(
        self,
        base_estimator: BaseEstimator,
        feature_engineer: Any | None = None,
        ht_dropout_p: float = 0.0,
        ht_dropout_replicates: int = 1,
        use_rare_class_guard: bool = True,
        min_samples_for_val: int = 5,
        clear_cuda_cache_per_label: bool = True,
        threshold: float | np.ndarray = 0.5,
        random_state: int = RANDOM_SEED,
        n_jobs: int = 1,
    ) -> None:
        self.base_estimator = base_estimator
        self.feature_engineer = feature_engineer
        self.ht_dropout_p = ht_dropout_p
        self.ht_dropout_replicates = ht_dropout_replicates
        self.use_rare_class_guard = use_rare_class_guard
        self.min_samples_for_val = min_samples_for_val
        self.clear_cuda_cache_per_label = clear_cuda_cache_per_label
        self.threshold = threshold
        self.random_state = random_state
        # Enforced sequential GPU execution (n_jobs=1) for 8 GB VRAM safety
        self.n_jobs = 1 if n_jobs != 1 else n_jobs

    def fit(self, X: pd.DataFrame | np.ndarray, y: pd.DataFrame | np.ndarray) -> "MultiLabelDirectionBEstimator":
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
        self.estimators_: list[BaseEstimator] = []

        for j in range(self.n_targets_):
            head = _wrap_binary_estimator(
                self.base_estimator,
                use_rare_class_guard=bool(self.use_rare_class_guard),
                min_samples_for_val=int(self.min_samples_for_val),
                random_state=int(self.random_state) + j,
                clear_cuda_cache_per_label=bool(self.clear_cuda_cache_per_label),
            )
            # Never pass sample_weight to Direction B foundation/NN models
            head.fit(X_mat, Y_arr[:, j])
            self.estimators_.append(head)
            if self.clear_cuda_cache_per_label:
                clear_cuda_cache()

        return self

    def _transform_X(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if self.feature_engineer_ is not None:
            X_fe = self.feature_engineer_.transform(_ensure_raw_df(X))
        else:
            X_fe = X
        return _to_numeric_matrix(X_fe, dtype=np.float32)

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        X_mat = self._transform_X(X)
        n_samples = len(X_mat)
        probs = np.zeros((n_samples, self.n_targets_), dtype=float)
        for j, est in enumerate(self.estimators_):
            raw_p = np.asarray(est.predict_proba(X_mat), dtype=float)
            est_classes = list(getattr(est, "classes_", [0, 1]))
            aligned = _align_binary_proba(raw_p, est_classes)
            probs[:, j] = aligned[:, 1]
            if self.clear_cuda_cache_per_label:
                clear_cuda_cache()
        return np.clip(probs, 0.0, 1.0)

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        thresh = np.asarray(self.threshold, dtype=float)
        if thresh.ndim == 0:
            return (probs >= float(thresh)).astype(int)
        return (probs >= thresh[None, :]).astype(int)


# ---------------------------------------------------------------------------
# High-level Multi-Label Model Builders
# ---------------------------------------------------------------------------


def build_tabpfn_v2_multilabel(
    device: str | None = "auto",
    feature_engineer: Any | None = None,
    ht_dropout_p: float = 0.0,
    random_state: int = RANDOM_SEED,
    n_estimators: int | str = "auto",
    ignore_pretraining_limits: bool = True,
    **tabpfn_kwargs: Any,
) -> MultiLabelDirectionBEstimator:
    """Build B1_TabPFN_v2 multi-label estimator."""
    base = make_tabpfn_v2_classifier(
        device=device,
        random_state=random_state,
        ignore_pretraining_limits=ignore_pretraining_limits,
        n_estimators=n_estimators,
        **tabpfn_kwargs,
    )
    return MultiLabelDirectionBEstimator(
        base_estimator=base,
        feature_engineer=feature_engineer,
        ht_dropout_p=ht_dropout_p,
        use_rare_class_guard=False,  # SafeBinaryEstimator suffices for TabPFN ICL
        random_state=random_state,
        n_jobs=1,
    )


def build_tabicl_v2_multilabel(
    device: str | None = "auto",
    feature_engineer: Any | None = None,
    ht_dropout_p: float = 0.0,
    random_state: int = RANDOM_SEED,
    kv_cache: bool | str = True,
    n_estimators: int = 8,
    **tabicl_kwargs: Any,
) -> MultiLabelDirectionBEstimator:
    """Build B2_TabICL_v2_MO multi-label estimator (with kv_cache=True by default)."""
    base = make_tabicl_v2_classifier(
        device=device,
        random_state=random_state,
        kv_cache=kv_cache,
        n_estimators=n_estimators,
        **tabicl_kwargs,
    )
    return MultiLabelDirectionBEstimator(
        base_estimator=base,
        feature_engineer=feature_engineer,
        ht_dropout_p=ht_dropout_p,
        use_rare_class_guard=False,  # SafeBinaryEstimator suffices for TabICL ICL
        random_state=random_state,
        n_jobs=1,
    )


def build_tabicl_v2_lp23(
    device: str | None = "auto",
    feature_engineer: Any | None = None,
    lam: float = 0.6,
    threshold: float | np.ndarray = 0.5,
    empty_conf_thresh: float = 0.5,
    random_state: int = RANDOM_SEED,
    n_estimators: int = 8,
) -> Any:
    """Build B2_TabICL_v2_LP23 (23-class Label Powerset + TabICL marginal hybrid).

    Note: ``TabICLClassifier`` raises ValueError if ``kv_cache=True`` when
    ``n_classes > max_classes`` (e.g. 23 LP classes), so the LP head uses
    ``kv_cache=False, support_many_classes=True`` while the binary marginal heads
    use ``kv_cache=True``.
    """
    from src.direction_a_models import LabelPowersetHybridClassifier

    lp_head = make_tabicl_v2_classifier(
        device=device,
        random_state=random_state,
        kv_cache=False,
        support_many_classes=True,
        n_estimators=n_estimators,
    )
    marg_head = build_tabicl_v2_multilabel(
        device=device,
        feature_engineer=None,
        ht_dropout_p=0.0,
        random_state=random_state,
        kv_cache=True,
        n_estimators=n_estimators,
    )
    return LabelPowersetHybridClassifier(
        lp_estimator=lp_head,
        marg_estimator=marg_head,
        feature_engineer=feature_engineer,
        lam=lam,
        threshold=threshold,
        empty_conf_thresh=empty_conf_thresh,
        random_state=random_state,
    )


def build_realmlp_td_multilabel(
    device: str | None = "auto",
    feature_engineer: Any | None = None,
    ht_dropout_p: float = 0.0,
    random_state: int = RANDOM_SEED,
    min_samples_for_val: int = 5,
    verbosity: int = 0,
    **realmlp_kwargs: Any,
) -> MultiLabelDirectionBEstimator:
    """Build B3_RealMLP_TD multi-label estimator with RareClassGuardedBinaryEstimator."""
    base = make_realmlp_td_classifier(
        device=device,
        random_state=random_state,
        verbosity=verbosity,
        **realmlp_kwargs,
    )
    return MultiLabelDirectionBEstimator(
        base_estimator=base,
        feature_engineer=feature_engineer,
        ht_dropout_p=ht_dropout_p,
        use_rare_class_guard=True,
        min_samples_for_val=min_samples_for_val,
        random_state=random_state,
        n_jobs=1,
    )


def build_tabm_d_multilabel(
    device: str | None = "auto",
    feature_engineer: Any | None = None,
    ht_dropout_p: float = 0.0,
    random_state: int = RANDOM_SEED,
    min_samples_for_val: int = 5,
    verbosity: int = 0,
    **tabm_kwargs: Any,
) -> MultiLabelDirectionBEstimator:
    """Build B4_TabM_D multi-label estimator with RareClassGuardedBinaryEstimator."""
    base = make_tabm_d_classifier(
        device=device,
        random_state=random_state,
        verbosity=verbosity,
        **tabm_kwargs,
    )
    return MultiLabelDirectionBEstimator(
        base_estimator=base,
        feature_engineer=feature_engineer,
        ht_dropout_p=ht_dropout_p,
        use_rare_class_guard=True,
        min_samples_for_val=min_samples_for_val,
        random_state=random_state,
        n_jobs=1,
    )

"""Direction B + Direction A Strict Nested OOF Cross-Family Stacking Runner."""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from pathlib import Path
from typing import Any, Literal

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge

from src.config import MULTI_SEEDS, OUTPUTS_DIR, RANDOM_SEED, TARGET_COLS
from src.data_utils import (
    SafeBinaryEstimator,
    get_canonical_split,
    load_generalization_dataset,
    load_merged_dataset,
)
from src.direction_a_models import (
    CascadeForestClassifier,
    HTDropoutWrapper,
    RFProximityRefiner,
    RegimeRoutedForest,
    RotationForestClassifier,
)
from src.direction_b_models import (
    build_realmlp_td_multilabel,
    build_tabicl_v2_lp23,
    build_tabicl_v2_multilabel,
    build_tabm_d_multilabel,
    build_tabpfn_v2_multilabel,
    clear_cuda_cache,
)
from src.features_v2 import (
    GlassCeramicFeatureEngineerV2,
    compute_regime_flags,
    screen_minphys_features_groupcv,
)
from src.metrics import (
    evaluate_multilabel,
    extract_positive_probs,
    metrics_to_summary_row,
    save_json,
)
from src.models import apply_thresholds, tune_per_label_thresholds
from src.run_direction_b import _build_gbdt_models, _make_fe_v2
from src.validation import (
    compute_internal_score_breakdown,
    get_multicomponent_mask,
    get_train_cv5_splits,
    get_train_groupcv5_splits,
    mask_multicomponent_ht,
)

ContextMode = Literal["none", "ternary_only", "concat_htm_both"]


# ---------------------------------------------------------------------------
# Level-2 Meta-Learners (all zero-leakage, SafeBinaryEstimator guarded)
# ---------------------------------------------------------------------------


def _probs_to_logits(probs: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    clipped = np.clip(np.asarray(probs, dtype=float), eps, 1.0 - eps)
    return logit(clipped)


def _extract_context_features(X_raw: pd.DataFrame, mode: ContextMode) -> np.ndarray:
    if mode == "none":
        return np.empty((len(X_raw), 0), dtype=float)
    flags = compute_regime_flags(X_raw)
    if mode == "ternary_only":
        return flags[["is_ternary_phase_diagram"]].to_numpy(dtype=float)
    if mode == "concat_htm_both":
        return flags[["is_ht_missing", "is_ternary_phase_diagram"]].to_numpy(dtype=float)
    raise ValueError(f"Unknown context_mode: {mode}")


class SimplexBlendStacker(ClassifierMixin, BaseEstimator):
    """Meta-1: Per-label non-negative convex simplex blend optimizing log-loss."""

    def __init__(self, l2_reg: float = 1e-3) -> None:
        self.l2_reg = l2_reg

    def fit(self, P_stack: np.ndarray, Y: np.ndarray, X_raw: pd.DataFrame | None = None) -> "SimplexBlendStacker":
        # P_stack shape: (n_samples, n_models, n_targets)
        p_arr = np.clip(np.asarray(P_stack, dtype=float), 1e-6, 1.0 - 1e-6)
        y_arr = np.asarray(Y, dtype=float)
        _, n_models, n_targets = p_arr.shape
        self.n_models_ = n_models
        self.n_targets_ = n_targets
        self.weights_ = np.full((n_models, n_targets), 1.0 / n_models, dtype=float)

        w0 = np.full(n_models, 1.0 / n_models, dtype=float)
        bounds = [(0.0, 1.0)] * n_models
        constraints = {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}

        for j in range(n_targets):
            yj = y_arr[:, j]
            n_pos = int((yj > 0.5).sum())
            n_neg = int((yj <= 0.5).sum())
            if n_pos == 0 or n_neg == 0:
                continue

            Pj = p_arr[:, :, j]

            def _obj(w: np.ndarray) -> float:
                blend = np.clip(Pj @ w, 1e-6, 1.0 - 1e-6)
                nll = -float(np.mean(yj * np.log(blend) + (1.0 - yj) * np.log(1.0 - blend)))
                reg = float(self.l2_reg) * float(np.sum((w - w0) ** 2))
                return nll + reg

            res = minimize(
                _obj,
                w0,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"maxiter": 200, "ftol": 1e-9},
            )
            if res.success and np.all(np.isfinite(res.x)):
                w_opt = np.clip(res.x, 0.0, 1.0)
                s = float(np.sum(w_opt))
                self.weights_[:, j] = w_opt / s if s > 0 else w0

        return self

    def predict_proba(self, P_stack: np.ndarray, X_raw: pd.DataFrame | None = None) -> np.ndarray:
        p_arr = np.clip(np.asarray(P_stack, dtype=float), 0.0, 1.0)
        n_samples = p_arr.shape[0]
        out = np.zeros((n_samples, self.n_targets_), dtype=float)
        for j in range(self.n_targets_):
            out[:, j] = p_arr[:, :, j] @ self.weights_[:, j]
        return np.clip(out, 0.0, 1.0)

    def predict(self, P_stack: np.ndarray, X_raw: pd.DataFrame | None = None) -> np.ndarray:
        return (self.predict_proba(P_stack, X_raw=X_raw) >= 0.5).astype(int)


class PerLabelLogitStacker(ClassifierMixin, BaseEstimator):
    """Meta-2: Per-label SafeBinaryEstimator(LogisticRegression) on Level-1 logits + guarded context."""

    def __init__(
        self,
        C: float = 0.5,
        context_mode: ContextMode = "ternary_only",
        random_state: int = RANDOM_SEED,
    ) -> None:
        self.C = C
        self.context_mode = context_mode
        self.random_state = random_state

    def _build_meta_X_for_label(
        self, P_stack: np.ndarray, j: int, X_raw: pd.DataFrame | None
    ) -> np.ndarray:
        logits_j = _probs_to_logits(P_stack[:, :, j])
        if self.context_mode == "none" or X_raw is None:
            return logits_j
        ctx = _extract_context_features(X_raw, self.context_mode)
        return np.hstack([logits_j, ctx])

    def fit(
        self, P_stack: np.ndarray, Y: np.ndarray, X_raw: pd.DataFrame | None = None
    ) -> "PerLabelLogitStacker":
        p_arr = np.asarray(P_stack, dtype=float)
        y_arr = np.asarray(Y, dtype=int)
        _, self.n_models_, self.n_targets_ = p_arr.shape
        self.heads_: list[SafeBinaryEstimator] = []
        self.coef_matrix_ = np.zeros((self.n_models_, self.n_targets_), dtype=float)

        for j in range(self.n_targets_):
            Xj = self._build_meta_X_for_label(p_arr, j, X_raw)
            head = SafeBinaryEstimator(
                LogisticRegression(
                    C=float(self.C),
                    max_iter=1000,
                    random_state=int(self.random_state),
                )
            )
            head.fit(Xj, y_arr[:, j])
            self.heads_.append(head)
            if not head._is_constant and hasattr(head.fitted_estimator_, "coef_"):
                self.coef_matrix_[:, j] = head.fitted_estimator_.coef_[0, : self.n_models_]
        return self

    def predict_proba(self, P_stack: np.ndarray, X_raw: pd.DataFrame | None = None) -> np.ndarray:
        p_arr = np.asarray(P_stack, dtype=float)
        out = np.zeros((len(p_arr), self.n_targets_), dtype=float)
        for j, head in enumerate(self.heads_):
            Xj = self._build_meta_X_for_label(p_arr, j, X_raw)
            out[:, j] = head.predict_proba(Xj)[:, 1]
        return np.clip(out, 0.0, 1.0)

    def predict(self, P_stack: np.ndarray, X_raw: pd.DataFrame | None = None) -> np.ndarray:
        return (self.predict_proba(P_stack, X_raw=X_raw) >= 0.5).astype(int)


class CrossLabelStacker(ClassifierMixin, BaseEstimator):
    """Meta-3: Cross-label stacker on all M x 13 Level-1 features + guarded context."""

    def __init__(
        self,
        backend: Literal["logit", "ridge"] = "logit",
        C: float = 0.1,
        alpha: float = 25.0,
        context_mode: ContextMode = "ternary_only",
        random_state: int = RANDOM_SEED,
    ) -> None:
        self.backend = backend
        self.C = C
        self.alpha = alpha
        self.context_mode = context_mode
        self.random_state = random_state

    def _build_meta_X(self, P_stack: np.ndarray, X_raw: pd.DataFrame | None) -> np.ndarray:
        p_arr = np.asarray(P_stack, dtype=float)
        n_samples = p_arr.shape[0]
        flat = (
            _probs_to_logits(p_arr).reshape(n_samples, -1)
            if self.backend == "logit"
            else np.clip(p_arr, 0.0, 1.0).reshape(n_samples, -1)
        )
        if self.context_mode == "none" or X_raw is None:
            return flat
        ctx = _extract_context_features(X_raw, self.context_mode)
        return np.hstack([flat, ctx])

    def fit(
        self, P_stack: np.ndarray, Y: np.ndarray, X_raw: pd.DataFrame | None = None
    ) -> "CrossLabelStacker":
        p_arr = np.asarray(P_stack, dtype=float)
        y_arr = np.asarray(Y, dtype=int)
        _, self.n_models_, self.n_targets_ = p_arr.shape
        X_meta = self._build_meta_X(p_arr, X_raw)
        self.heads_: list[Any] = []
        self._is_constant_: list[bool] = []
        self._constant_val_: list[float] = []

        for j in range(self.n_targets_):
            yj = y_arr[:, j]
            if np.unique(yj).size < 2:
                self.heads_.append(None)
                self._is_constant_.append(True)
                self._constant_val_.append(float(yj[0]) if len(yj) > 0 else 0.0)
                continue
            self._is_constant_.append(False)
            self._constant_val_.append(0.0)
            if self.backend == "logit":
                head = SafeBinaryEstimator(
                    LogisticRegression(
                        C=float(self.C),
                        max_iter=1500,
                        random_state=int(self.random_state),
                    )
                )
                head.fit(X_meta, yj)
                self.heads_.append(head)
            else:
                head = Ridge(alpha=float(self.alpha), random_state=int(self.random_state))
                head.fit(X_meta, yj.astype(float))
                self.heads_.append(head)
        return self

    def predict_proba(self, P_stack: np.ndarray, X_raw: pd.DataFrame | None = None) -> np.ndarray:
        X_meta = self._build_meta_X(P_stack, X_raw)
        out = np.zeros((len(X_meta), self.n_targets_), dtype=float)
        for j, head in enumerate(self.heads_):
            if self._is_constant_[j]:
                out[:, j] = self._constant_val_[j]
            elif self.backend == "logit":
                out[:, j] = head.predict_proba(X_meta)[:, 1]
            else:
                out[:, j] = np.clip(head.predict(X_meta), 0.0, 1.0)
        return np.clip(out, 0.0, 1.0)

    def predict(self, P_stack: np.ndarray, X_raw: pd.DataFrame | None = None) -> np.ndarray:
        return (self.predict_proba(P_stack, X_raw=X_raw) >= 0.5).astype(int)


# ---------------------------------------------------------------------------
# Loading Saved Level-1 OOFs & Internal-Only Pool Selection
# ---------------------------------------------------------------------------


def load_all_level1_archives() -> dict[str, dict[str, np.ndarray]]:
    """Load saved Direction A and Direction B Level-1 .npz probability archives."""
    archives: dict[str, dict[str, np.ndarray]] = {}
    for prefix, glob_pat in [
        ("direction_a_oof_", "direction_a_oof_*.npz"),
        ("direction_b_oof_", "direction_b_oof_*.npz"),
    ]:
        for path in sorted(OUTPUTS_DIR.glob(glob_pat)):
            name = path.stem.replace(prefix, "", 1)
            with np.load(path, allow_pickle=False) as z:
                archives[name] = {k: z[k] for k in z.files}
    return archives


def score_level1_archives_internal(
    archives: dict[str, dict[str, np.ndarray]],
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Rank Level-1 models strictly on internal 3-way CV (no Test-151 / Gen-29)."""
    a_mask = get_multicomponent_mask(X_train)
    rows: list[dict[str, Any]] = []
    for name, data in archives.items():
        p_cv5 = data["oof_prob_cv5"]
        p_gcv5 = data["oof_prob_group_cv5"]
        p_htm = data["oof_prob_ht_masked"]
        pred_cv5 = data.get("oof_pred_cv5", (p_cv5 >= 0.5).astype(int))
        pred_gcv5 = data.get("oof_pred_group_cv5", (p_gcv5 >= 0.5).astype(int))
        pred_htm = data.get("oof_pred_ht_masked", (p_htm >= 0.5).astype(int))

        m_cv5 = evaluate_multilabel(Y_train, pred_cv5, Y_prob=p_cv5)
        m_gcv5 = evaluate_multilabel(Y_train, pred_gcv5, Y_prob=p_gcv5)
        m_htm_a = evaluate_multilabel(Y_train.iloc[a_mask], pred_htm[a_mask], Y_prob=p_htm[a_mask])
        bd = compute_internal_score_breakdown(m_cv5, m_gcv5, m_htm_a)
        rows.append(
            {
                "model": name,
                "route": "Direction_A" if name.startswith("A") else "Direction_B",
                "internal_score": bd["internal_score"],
                "cv5_comp": bd["cv5_comp"],
                "gcv5_comp": bd["gcv5_comp"],
                "htm_comp": bd["htm_comp"],
            }
        )
    rows.sort(key=lambda r: r["internal_score"], reverse=True)
    return rows


def select_level1_pools(ranking: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Construct diverse Level-1 model pools strictly from internal CV ranking."""
    family_map = {
        "A_combined_converged": "DirA-RF",
        "A4_rotation_rf": "DirA-RotRF",
        "A5_cascade_forest": "DirA-Cascade",
        "B1_TabPFN_v2": "Foundation-TabPFN",
        "B2_TabICL_v2_MO": "Foundation-TabICL",
        "B2_TabICL_v2_LP23": "Foundation-TabICL-LP",
        "B3_RealMLP_TD": "Deep-RealMLP",
        "B4_TabM_D": "Deep-TabM",
        "B5_ExtraTrees_v2": "Tree-ExtraTrees",
        "B6_CatBoost_v2": "GBDT-CatBoost",
        "B7_LightGBM_v2": "GBDT-LightGBM",
    }
    score_lookup = {r["model"]: r for r in ranking}

    diverse_strong: list[str] = []
    for m, fam in family_map.items():
        if m in score_lookup and score_lookup[m]["htm_comp"] >= 0.65 and score_lookup[m]["internal_score"] >= 0.85:
            diverse_strong.append(m)

    # Top-per-paradigm compact pool (only strong models internal >= 0.85)
    paradigm_groups = [
        ["A_combined_converged", "A4_rotation_rf", "A5_cascade_forest"],
        ["B1_TabPFN_v2"],
        ["B2_TabICL_v2_MO", "B2_TabICL_v2_LP23"],
        ["B3_RealMLP_TD", "B4_TabM_D"],
        ["B5_ExtraTrees_v2", "B6_CatBoost_v2", "B7_LightGBM_v2"],
    ]
    core_paradigm: list[str] = []
    for grp in paradigm_groups:
        cands = [
            m
            for m in grp
            if m in score_lookup
            and score_lookup[m]["htm_comp"] >= 0.65
            and score_lookup[m]["internal_score"] >= 0.85
        ]
        if cands:
            best_m = max(cands, key=lambda x: score_lookup[x]["internal_score"])
            core_paradigm.append(best_m)

    # Also include top-2 GBDT/ET if not already in core_paradigm
    top_gbdt_cands = [
        m
        for m in ["B5_ExtraTrees_v2", "B6_CatBoost_v2", "B7_LightGBM_v2"]
        if m in score_lookup and score_lookup[m]["htm_comp"] >= 0.65
    ]
    top_gbdt_cands.sort(key=lambda x: score_lookup[x]["internal_score"], reverse=True)
    for m in top_gbdt_cands[:2]:
        if m not in core_paradigm:
            core_paradigm.append(m)

    elite_cross_family = [
        m
        for m in [
            "B2_TabICL_v2_LP23",
            "B2_TabICL_v2_MO",
            "A_combined_converged",
            "B1_TabPFN_v2",
            "B6_CatBoost_v2",
            "B5_ExtraTrees_v2",
        ]
        if m in score_lookup
    ]
    elite_fast = [m for m in elite_cross_family if m != "B2_TabICL_v2_LP23"]

    return {
        "diverse_strong": diverse_strong,
        "elite_cross_family": elite_cross_family,
        "elite_fast": elite_fast,
        "core_paradigm": core_paradigm,
    }


def _stack_probs(
    archives: dict[str, dict[str, np.ndarray]],
    pool: list[str],
    key: str,
) -> np.ndarray:
    return np.stack([archives[m][key] for m in pool], axis=1)


# ---------------------------------------------------------------------------
# Nested OOF Evaluation for Level-2 Stackers (Cross-CV Safe + Regime A0 Guard)
# ---------------------------------------------------------------------------


def _apply_postproc(
    probs: np.ndarray,
    thresholds: np.ndarray | float = 0.5,
    rescue_floor: float | None = None,
) -> np.ndarray:
    pred = (
        (probs >= float(thresholds)).astype(int)
        if np.ndim(thresholds) == 0
        else apply_thresholds(probs, np.asarray(thresholds, dtype=float))
    )
    if rescue_floor is not None:
        zero_rows = np.where(pred.sum(axis=1) == 0)[0]
        for i in zero_rows:
            top_j = int(np.argmax(probs[i]))
            if float(probs[i, top_j]) >= float(rescue_floor):
                pred[i, top_j] = 1
    return pred


def evaluate_stacker_nested_3way(
    meta_template: Any,
    archives: dict[str, dict[str, np.ndarray]],
    pool: list[str],
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame,
    use_nested_thresholds: bool = False,
    rescue_floor: float | None = None,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Evaluate a Level-2 stacker strictly via nested OOF across all 3 internal CV views."""
    P_cv5 = _stack_probs(archives, pool, "oof_prob_cv5")
    P_gcv5 = _stack_probs(archives, pool, "oof_prob_group_cv5")
    P_htm = _stack_probs(archives, pool, "oof_prob_ht_masked")
    Y_arr = Y_train.to_numpy(dtype=int)

    cv5_splits = get_train_cv5_splits(X_train, Y_train, n_splits=5, seed=seed)
    gcv5_splits = get_train_groupcv5_splits(X_train, Y_train, n_splits=5, decimals=2)

    a_mask = get_multicomponent_mask(X_train)
    X_train_masked = mask_multicomponent_ht(X_train)

    n_samples, n_targets = Y_arr.shape
    oof_prob_cv5 = np.zeros((n_samples, n_targets), dtype=float)
    oof_pred_cv5 = np.zeros((n_samples, n_targets), dtype=int)
    oof_prob_htm = np.zeros((n_samples, n_targets), dtype=float)
    oof_pred_htm = np.zeros((n_samples, n_targets), dtype=int)
    oof_prob_gcv5 = np.zeros((n_samples, n_targets), dtype=float)
    oof_pred_gcv5 = np.zeros((n_samples, n_targets), dtype=int)

    ctx_mode: ContextMode = getattr(meta_template, "context_mode", "none")

    def _fit_fold_meta(
        P_tr: np.ndarray,
        Y_tr: np.ndarray,
        X_tr: pd.DataFrame,
        P_tr_htm: np.ndarray | None = None,
        X_tr_htm: pd.DataFrame | None = None,
        a_tr_mask: np.ndarray | None = None,
        force_ternary_in_gcv: bool = False,
    ) -> Any:
        m = clone(meta_template)
        if force_ternary_in_gcv and getattr(m, "context_mode", "none") == "concat_htm_both":
            # GroupCV-5 has no separate HT-masked GroupCV matrix; fall back safely to ternary_only
            m.set_params(context_mode="ternary_only")

        if (
            getattr(m, "context_mode", "none") == "concat_htm_both"
            and P_tr_htm is not None
            and X_tr_htm is not None
            and a_tr_mask is not None
            and np.any(a_tr_mask)
        ):
            P_fit = np.concatenate([P_tr, P_tr_htm[a_tr_mask]], axis=0)
            Y_fit = np.concatenate([Y_tr, Y_tr[a_tr_mask]], axis=0)
            X_fit = pd.concat([X_tr, X_tr_htm.iloc[a_tr_mask]], axis=0, ignore_index=True)
            m.fit(P_fit, Y_fit, X_raw=X_fit)
        else:
            m.fit(P_tr, Y_tr, X_raw=X_tr)
        return m

    # 1. Nested Train-CV-5 & HT-Masked-CV (fold-aligned)
    for tr_idx, va_idx in cv5_splits:
        X_tr_df = X_train.iloc[tr_idx]
        Y_tr_arr = Y_arr[tr_idx]
        X_tr_m_df = X_train_masked.iloc[tr_idx]
        a_tr = a_mask[tr_idx]

        meta_fold = _fit_fold_meta(
            P_cv5[tr_idx],
            Y_tr_arr,
            X_tr_df,
            P_tr_htm=P_htm[tr_idx],
            X_tr_htm=X_tr_m_df,
            a_tr_mask=a_tr,
        )
        va_p = meta_fold.predict_proba(P_cv5[va_idx], X_raw=X_train.iloc[va_idx])
        va_p_m = meta_fold.predict_proba(P_htm[va_idx], X_raw=X_train_masked.iloc[va_idx])
        oof_prob_cv5[va_idx] = va_p
        oof_prob_htm[va_idx] = va_p_m

        if use_nested_thresholds:
            # Inner CV inside tr_idx strictly on Level-1 OOF to avoid threshold overfitting
            in_cv = get_train_cv5_splits(X_tr_df, Y_train.iloc[tr_idx], n_splits=3, seed=seed + 50)
            in_oof = np.zeros_like(Y_tr_arr, dtype=float)
            for itr, iva in in_cv:
                m_in = _fit_fold_meta(
                    P_cv5[tr_idx][itr],
                    Y_tr_arr[itr],
                    X_tr_df.iloc[itr],
                    P_tr_htm=P_htm[tr_idx][itr],
                    X_tr_htm=X_tr_m_df.iloc[itr],
                    a_tr_mask=a_tr[itr],
                )
                in_oof[iva] = m_in.predict_proba(P_cv5[tr_idx][iva], X_raw=X_tr_df.iloc[iva])
            fold_th = tune_per_label_thresholds(Y_tr_arr, in_oof)
        else:
            fold_th = 0.5

        oof_pred_cv5[va_idx] = _apply_postproc(va_p, fold_th, rescue_floor=rescue_floor)
        oof_pred_htm[va_idx] = _apply_postproc(va_p_m, fold_th, rescue_floor=rescue_floor)

    # 2. Nested Train-GroupCV-5 (strictly isolated to GroupCV-5 Level-1 OOF!)
    for tr_idx, va_idx in gcv5_splits:
        X_tr_df = X_train.iloc[tr_idx]
        Y_tr_arr = Y_arr[tr_idx]
        meta_fold = _fit_fold_meta(
            P_gcv5[tr_idx],
            Y_tr_arr,
            X_tr_df,
            force_ternary_in_gcv=True,
        )
        va_p_g = meta_fold.predict_proba(P_gcv5[va_idx], X_raw=X_train.iloc[va_idx])
        oof_prob_gcv5[va_idx] = va_p_g

        if use_nested_thresholds:
            in_cv = get_train_cv5_splits(X_tr_df, Y_train.iloc[tr_idx], n_splits=3, seed=seed + 70)
            in_oof = np.zeros_like(Y_tr_arr, dtype=float)
            for itr, iva in in_cv:
                m_in = _fit_fold_meta(
                    P_gcv5[tr_idx][itr],
                    Y_tr_arr[itr],
                    X_tr_df.iloc[itr],
                    force_ternary_in_gcv=True,
                )
                in_oof[iva] = m_in.predict_proba(P_gcv5[tr_idx][iva], X_raw=X_tr_df.iloc[iva])
            fold_th = tune_per_label_thresholds(Y_tr_arr, in_oof)
        else:
            fold_th = 0.5

        oof_pred_gcv5[va_idx] = _apply_postproc(va_p_g, fold_th, rescue_floor=rescue_floor)

    cv5_metrics = evaluate_multilabel(Y_train, oof_pred_cv5, Y_prob=oof_prob_cv5)
    gcv5_metrics = evaluate_multilabel(Y_train, oof_pred_gcv5, Y_prob=oof_prob_gcv5)
    htm_a354_metrics = evaluate_multilabel(
        Y_train.iloc[a_mask], oof_pred_htm[a_mask], Y_prob=oof_prob_htm[a_mask]
    )
    htm_600_metrics = evaluate_multilabel(Y_train, oof_pred_htm, Y_prob=oof_prob_htm)
    bd = compute_internal_score_breakdown(cv5_metrics, gcv5_metrics, htm_a354_metrics)

    full_thresholds = (
        tune_per_label_thresholds(Y_arr, oof_prob_cv5)
        if use_nested_thresholds
        else np.full(n_targets, 0.5, dtype=float)
    )

    return {
        "train_cv5": cv5_metrics,
        "train_group_cv5": gcv5_metrics,
        "ht_masked_a354": htm_a354_metrics,
        "ht_masked_600": htm_600_metrics,
        "internal_score": bd["internal_score"],
        "score_breakdown": bd,
        "full_thresholds": full_thresholds,
        "oof": {
            "oof_prob_cv5": oof_prob_cv5,
            "oof_pred_cv5": oof_pred_cv5,
            "oof_prob_group_cv5": oof_prob_gcv5,
            "oof_pred_group_cv5": oof_pred_gcv5,
            "oof_prob_ht_masked": oof_prob_htm,
            "oof_pred_ht_masked": oof_pred_htm,
        },
    }


def fit_full_stacker_and_predict_blind(
    meta_template: Any,
    archives: dict[str, dict[str, np.ndarray]],
    pool: list[str],
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame,
    X_test: pd.DataFrame,
    Y_test: pd.DataFrame,
    X_gen: pd.DataFrame,
    Y_gen: pd.DataFrame,
    thresholds: np.ndarray | float = 0.5,
    rescue_floor: float | None = None,
) -> dict[str, Any]:
    """Fit Level-2 on full Train-600 OOF and predict once on blind Test-151 & Gen-29."""
    P_cv5 = _stack_probs(archives, pool, "oof_prob_cv5")
    P_htm = _stack_probs(archives, pool, "oof_prob_ht_masked")
    P_test = _stack_probs(archives, pool, "test_prob")
    P_gen = _stack_probs(archives, pool, "gen_prob")
    Y_arr = Y_train.to_numpy(dtype=int)

    m = clone(meta_template)
    if getattr(m, "context_mode", "none") == "concat_htm_both":
        a_mask = get_multicomponent_mask(X_train)
        X_train_m = mask_multicomponent_ht(X_train)
        P_fit = np.concatenate([P_cv5, P_htm[a_mask]], axis=0)
        Y_fit = np.concatenate([Y_arr, Y_arr[a_mask]], axis=0)
        X_fit = pd.concat([X_train, X_train_m.iloc[a_mask]], axis=0, ignore_index=True)
        m.fit(P_fit, Y_fit, X_raw=X_fit)
    else:
        m.fit(P_cv5, Y_arr, X_raw=X_train)

    test_prob = m.predict_proba(P_test, X_raw=X_test)
    gen_prob = m.predict_proba(P_gen, X_raw=X_gen)
    test_pred = _apply_postproc(test_prob, thresholds, rescue_floor=rescue_floor)
    gen_pred = _apply_postproc(gen_prob, thresholds, rescue_floor=rescue_floor)

    return {
        "fitted_meta": m,
        "test_151": evaluate_multilabel(Y_test, test_pred, Y_prob=test_prob),
        "gen_29": evaluate_multilabel(Y_gen, gen_pred, Y_prob=gen_prob),
        "preds": {
            "test_prob": test_prob,
            "test_pred": test_pred,
            "gen_prob": gen_prob,
            "gen_pred": gen_pred,
        },
    }


def save_stacking_oof_npz(
    name: str,
    internal_res: dict[str, Any],
    blind_res: dict[str, Any],
) -> Path:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUTS_DIR / f"stacking_oof_{name}.npz"
    oof = internal_res["oof"]
    preds = blind_res["preds"]
    np.savez_compressed(
        out_path,
        oof_prob_cv5=oof["oof_prob_cv5"],
        oof_pred_cv5=oof["oof_pred_cv5"],
        oof_prob_group_cv5=oof["oof_prob_group_cv5"],
        oof_pred_group_cv5=oof["oof_pred_group_cv5"],
        oof_prob_ht_masked=oof["oof_prob_ht_masked"],
        oof_pred_ht_masked=oof["oof_pred_ht_masked"],
        test_prob=preds["test_prob"],
        test_pred=preds["test_pred"],
        gen_prob=preds["gen_prob"],
        gen_pred=preds["gen_pred"],
        target_cols=np.asarray(TARGET_COLS),
    )
    return out_path


# ---------------------------------------------------------------------------
# Reconstruct Level-1 Model Templates for MultiSeed-5 (Zero Leakage per Seed)
# ---------------------------------------------------------------------------


def _build_a_combined_template(
    selected_phys: list[str] | None = None,
    screen_with_groupcv: bool = False,
) -> Any:
    cfg_path = OUTPUTS_DIR / "direction_a_best_config.json"
    st = {
        "p_drop": 0.25,
        "comp_weight_alpha": 0.5,
        "beta": 0.25,
    }
    if cfg_path.exists():
        try:
            st.update(json.loads(cfg_path.read_text(encoding="utf-8")).get("state", {}))
        except Exception:
            pass

    rf_base = RandomForestClassifier(
        n_estimators=200,
        max_features="sqrt",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    core = RFProximityRefiner(
        base_estimator=rf_base,
        beta=float(st.get("beta", 0.25)),
        top_k=15,
        power=2.0,
        random_state=RANDOM_SEED,
    )
    fe_a = _make_fe_v2("wt_norm_31_minphys", selected_phys, screen_with_groupcv=screen_with_groupcv)
    fe_b = _make_fe_v2("wt_norm_31_minphys", selected_phys, screen_with_groupcv=screen_with_groupcv)
    return RegimeRoutedForest(
        estimator_a=core,
        estimator_b=RandomForestClassifier(
            n_estimators=200, max_features="sqrt", random_state=RANDOM_SEED, n_jobs=-1
        ),
        feature_engineer_a=fe_a,
        feature_engineer_b=fe_b,
        p_drop=float(st.get("p_drop", 0.25)),
        copy_weight=0.5,
        comp_weight_alpha=float(st.get("comp_weight_alpha", 0.5)),
        random_state=RANDOM_SEED,
    )


def _build_level1_templates_for_multiseed(
    pool: list[str],
    selected_phys: list[str],
) -> dict[str, Any]:
    """Reconstruct leak-free Level-1 estimator templates for MultiSeed-5."""
    dir_b_cfg_path = OUTPUTS_DIR / "direction_b_best_config.json"
    tabpfn_cfg = {"fe_mode": "wt_norm_31_regime", "ht_dropout_p": 0.20}
    tabicl_fe_mode = "wt_norm_31_minphys"
    if dir_b_cfg_path.exists():
        try:
            d = json.loads(dir_b_cfg_path.read_text(encoding="utf-8"))
            tabpfn_cfg = d.get("tabpfn_selected_config", tabpfn_cfg)
            tabicl_fe_mode = d.get("tabicl_selected_fe_mode", tabicl_fe_mode)
        except Exception:
            pass

    fe_minphys_ms = _make_fe_v2("wt_norm_31_minphys", selected_phys, screen_with_groupcv=False)
    gbdt_ms = _build_gbdt_models(selected_phys, screen_with_groupcv=False)

    builders: dict[str, Any] = {
        "A_combined_converged": lambda: _build_a_combined_template(
            selected_phys=selected_phys, screen_with_groupcv=False
        ),
        "A4_rotation_rf": lambda: RegimeRoutedForest(
            estimator_a=RotationForestClassifier(
                n_estimators=60, subset_size=6, random_state=RANDOM_SEED, n_jobs=-1
            ),
            estimator_b=RandomForestClassifier(
                n_estimators=200, max_features="sqrt", random_state=RANDOM_SEED, n_jobs=-1
            ),
            feature_engineer_a=clone(fe_minphys_ms),
            feature_engineer_b=clone(fe_minphys_ms),
            p_drop=0.25,
            copy_weight=0.5,
            comp_weight_alpha=0.5,
            random_state=RANDOM_SEED,
        ),
        "A5_cascade_forest": lambda: RegimeRoutedForest(
            estimator_a=CascadeForestClassifier(
                n_estimators_per_forest=100, n_layers_max=4, patience=1, random_state=RANDOM_SEED, n_jobs=-1
            ),
            estimator_b=RandomForestClassifier(
                n_estimators=200, max_features="sqrt", random_state=RANDOM_SEED, n_jobs=-1
            ),
            feature_engineer_a=clone(fe_minphys_ms),
            feature_engineer_b=clone(fe_minphys_ms),
            p_drop=0.25,
            copy_weight=0.5,
            comp_weight_alpha=0.5,
            random_state=RANDOM_SEED,
        ),
        "B1_TabPFN_v2": lambda: build_tabpfn_v2_multilabel(
            device="cuda",
            feature_engineer=_make_fe_v2(
                tabpfn_cfg["fe_mode"], selected_phys, screen_with_groupcv=False
            ),
            ht_dropout_p=float(tabpfn_cfg["ht_dropout_p"]),
            n_estimators="auto",
            random_state=RANDOM_SEED,
        ),
        "B2_TabICL_v2_MO": lambda: build_tabicl_v2_multilabel(
            device="cuda",
            feature_engineer=_make_fe_v2(
                tabicl_fe_mode, selected_phys, screen_with_groupcv=False
            ),
            ht_dropout_p=0.20,
            kv_cache=True,
            n_estimators=8,
            random_state=RANDOM_SEED,
        ),
        "B2_TabICL_v2_LP23": lambda: HTDropoutWrapper(
            base_estimator=build_tabicl_v2_lp23(
                device="cuda",
                feature_engineer=None,
                lam=0.60,
                empty_conf_thresh=0.50,
                random_state=RANDOM_SEED,
                n_estimators=8,
            ),
            feature_engineer=_make_fe_v2(
                tabicl_fe_mode, selected_phys, screen_with_groupcv=False
            ),
            p_drop=0.20,
            use_sample_weight=False,
            random_state=RANDOM_SEED,
        ),
        "B3_RealMLP_TD": lambda: build_realmlp_td_multilabel(
            device="cuda",
            feature_engineer=clone(fe_minphys_ms),
            ht_dropout_p=0.20,
            random_state=RANDOM_SEED,
        ),
        "B4_TabM_D": lambda: build_tabm_d_multilabel(
            device="cuda",
            feature_engineer=clone(fe_minphys_ms),
            ht_dropout_p=0.20,
            val_metric_name="cross_entropy",
            random_state=RANDOM_SEED,
        ),
        "B5_ExtraTrees_v2": lambda: gbdt_ms["B5_ExtraTrees_v2"],
        "B6_CatBoost_v2": lambda: gbdt_ms["B6_CatBoost_v2"],
        "B7_LightGBM_v2": lambda: gbdt_ms["B7_LightGBM_v2"],
    }

    missing = [m for m in pool if m not in builders]
    if missing:
        raise ValueError(f"Unknown Level-1 models in MultiSeed pool: {missing}")
    return {m: builders[m]() for m in pool}


def run_multiseed_stacking(
    stackers_spec: list[dict[str, Any]],
    X_raw: pd.DataFrame,
    Y: pd.DataFrame,
    X_gen: pd.DataFrame,
    Y_gen: pd.DataFrame,
    archives_seed42: dict[str, dict[str, np.ndarray]],
) -> pd.DataFrame:
    """Run MultiSeed-5 refitting Level-1, Level-2, and thresholds strictly inside each 80% split."""
    # Collect union of Level-1 models needed across stackers_spec
    union_pool: list[str] = []
    for sp in stackers_spec:
        for m in sp["pool"]:
            if m not in union_pool:
                union_pool.append(m)

    rows: list[dict[str, Any]] = []

    for seed in MULTI_SEEDS:
        X_tr, X_te, Y_tr, Y_te = get_canonical_split(X_raw, Y, random_state=int(seed))
        n_tr, n_targets = Y_tr.shape

        if int(seed) == RANDOM_SEED:
            seed_archives = archives_seed42
        else:
            # Screen min_phys strictly inside this seed's 80% training split once (n_jobs=1 avoids loky overhead)
            screen_res = screen_minphys_features_groupcv(
                X_tr, Y_tr, n_estimators=100, random_state=int(seed), n_jobs=1
            )
            seed_phys = list(screen_res["selected_features"])
            l1_templates = _build_level1_templates_for_multiseed(union_pool, seed_phys)
            print(f"  [MultiSeed seed={seed}] phys={seed_phys} | Generating 5-fold Level-1 OOF + full-train blind preds for {len(union_pool)} models...", flush=True)
            cv_splits = get_train_cv5_splits(X_tr, Y_tr, n_splits=5, seed=int(seed))
            seed_archives = {}
            for m_name in union_pool:
                t_m = time.time()
                tmpl = l1_templates[m_name]
                oof_p = np.zeros((n_tr, n_targets), dtype=float)
                oof_pm = np.zeros((n_tr, n_targets), dtype=float)
                for tr_i, va_i in cv_splits:
                    est = clone(tmpl)
                    est.fit(X_tr.iloc[tr_i], Y_tr.iloc[tr_i])
                    oof_p[va_i] = extract_positive_probs(est, X_tr.iloc[va_i])
                    oof_pm[va_i] = extract_positive_probs(est, mask_multicomponent_ht(X_tr.iloc[va_i]))
                    del est
                    clear_cuda_cache()
                est_full = clone(tmpl)
                est_full.fit(X_tr, Y_tr)
                te_p = extract_positive_probs(est_full, X_te)
                ge_p = extract_positive_probs(est_full, X_gen)
                del est_full
                clear_cuda_cache()
                seed_archives[m_name] = {
                    "oof_prob_cv5": oof_p,
                    "oof_prob_ht_masked": oof_pm,
                    "test_prob": te_p,
                    "gen_prob": ge_p,
                }
                print(f"    seed={seed} L1 {m_name:<22s} done [{time.time()-t_m:.1f}s]", flush=True)

        # Fit & evaluate each stacker spec strictly inside this seed's training split
        for sp in stackers_spec:
            s_name = sp["name"]
            pool = sp["pool"]
            meta_tmpl = sp["meta"]
            use_th = bool(sp["use_nested_thresholds"])
            rescue_floor = sp.get("rescue_floor")

            P_oof = _stack_probs(seed_archives, pool, "oof_prob_cv5")
            P_oof_m = _stack_probs(seed_archives, pool, "oof_prob_ht_masked")
            P_te = _stack_probs(seed_archives, pool, "test_prob")
            P_ge = _stack_probs(seed_archives, pool, "gen_prob")
            Y_tr_arr = Y_tr.to_numpy(dtype=int)

            # Nested threshold tuning inside seed's training OOF if enabled
            if use_th:
                in_splits = get_train_cv5_splits(X_tr, Y_tr, n_splits=5, seed=int(seed) + 17)
                meta_oof = np.zeros_like(Y_tr_arr, dtype=float)
                a_tr_all = get_multicomponent_mask(X_tr)
                X_tr_m_all = mask_multicomponent_ht(X_tr)
                for itr, iva in in_splits:
                    m_in = clone(meta_tmpl)
                    if getattr(m_in, "context_mode", "none") == "concat_htm_both":
                        a_sub = a_tr_all[itr]
                        P_f = np.concatenate([P_oof[itr], P_oof_m[itr][a_sub]], axis=0)
                        Y_f = np.concatenate([Y_tr_arr[itr], Y_tr_arr[itr][a_sub]], axis=0)
                        X_f = pd.concat([X_tr.iloc[itr], X_tr_m_all.iloc[itr].iloc[a_sub]], axis=0, ignore_index=True)
                        m_in.fit(P_f, Y_f, X_raw=X_f)
                    else:
                        m_in.fit(P_oof[itr], Y_tr_arr[itr], X_raw=X_tr.iloc[itr])
                    meta_oof[iva] = m_in.predict_proba(P_oof[iva], X_raw=X_tr.iloc[iva])
                th = tune_per_label_thresholds(Y_tr_arr, meta_oof)
            else:
                th = 0.5

            # Fit final Level-2 on seed's full 600-sample Level-1 OOF
            m_final = clone(meta_tmpl)
            if getattr(m_final, "context_mode", "none") == "concat_htm_both":
                a_tr_all = get_multicomponent_mask(X_tr)
                X_tr_m_all = mask_multicomponent_ht(X_tr)
                P_f = np.concatenate([P_oof, P_oof_m[a_tr_all]], axis=0)
                Y_f = np.concatenate([Y_tr_arr, Y_tr_arr[a_tr_all]], axis=0)
                X_f = pd.concat([X_tr, X_tr_m_all.iloc[a_tr_all]], axis=0, ignore_index=True)
                m_final.fit(P_f, Y_f, X_raw=X_f)
            else:
                m_final.fit(P_oof, Y_tr_arr, X_raw=X_tr)

            te_prob = m_final.predict_proba(P_te, X_raw=X_te)
            ge_prob = m_final.predict_proba(P_ge, X_raw=X_gen)
            te_pred = _apply_postproc(te_prob, th, rescue_floor=rescue_floor)
            ge_pred = _apply_postproc(ge_prob, th, rescue_floor=rescue_floor)

            for split_tag, yt, yp, ypr in [
                ("test_20pct", Y_te, te_pred, te_prob),
                ("gen_29", Y_gen, ge_pred, ge_prob),
            ]:
                m = evaluate_multilabel(yt, yp, Y_prob=ypr)
                rows.append(metrics_to_summary_row(s_name, split_tag, m, extra={"seed": str(seed)}))

    df_seeds = pd.DataFrame(rows)
    metric_cols = [
        "subset_accuracy",
        "hamming_loss",
        "micro_f1",
        "macro_f1",
        "macro_f1_present",
        "samples_f1",
        "weighted_f1",
        "micro_pr_auc",
        "macro_pr_auc",
        "macro_pr_auc_present",
    ]
    summary_rows: list[dict[str, Any]] = []
    for (model_name, split_tag), grp in df_seeds.groupby(["model", "split"], sort=False):
        for agg_name, fn in [("mean", np.mean), ("std", np.std)]:
            row: dict[str, Any] = {
                "model": model_name,
                "split": split_tag,
                "n_samples": int(grp["n_samples"].iloc[0]),
                "seed": agg_name,
            }
            for col in metric_cols:
                vals = grp[col].to_numpy(dtype=float)
                row[col] = float(fn(vals, ddof=1) if agg_name == "std" else fn(vals))
            summary_rows.append(row)

    return pd.concat([df_seeds, pd.DataFrame(summary_rows)], ignore_index=True)


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Nested OOF Stacking Runner")
    parser.add_argument(
        "--skip-multiseed",
        action="store_true",
        help="Run Level-2 nested CV + blind eval + save artifacts, skipping MultiSeed-5",
    )
    args = parser.parse_args(argv)

    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    _, X_raw, Y = load_merged_dataset()
    _, X_gen, Y_gen = load_generalization_dataset()
    X_train, X_test, Y_train, Y_test = get_canonical_split(X_raw, Y)

    archives = load_all_level1_archives()
    l1_ranking = score_level1_archives_internal(archives, X_train, Y_train)
    pools = select_level1_pools(l1_ranking)

    print("=== Level-1 Internal 3-Way CV Ranking (Zero Blind Leakage) ===", flush=True)
    for r in l1_ranking:
        print(
            f"  {r['model']:<24s} ({r['route']}) | int={r['internal_score']:.4f} "
            f"(cv5={r['cv5_comp']:.4f}, gcv5={r['gcv5_comp']:.4f}, htm={r['htm_comp']:.4f})",
            flush=True,
        )
    print(f"Selected pools: {pools}", flush=True)

    # Candidate Level-2 Meta-Learners (strictly nested OOF evaluation)
    candidates: list[dict[str, Any]] = []
    for pool_name, pool_list in pools.items():
        if len(pool_list) < 2:
            continue
        candidates.extend(
            [
                {
                    "name": f"Meta1_SimplexBlend_Reg001__{pool_name}",
                    "family": "Meta1-Simplex",
                    "pool_name": pool_name,
                    "pool": pool_list,
                    "meta": SimplexBlendStacker(l2_reg=1e-3),
                    "use_nested_thresholds": False,
                    "rescue_floor": None,
                },
                {
                    "name": f"Meta1_SimplexBlend_Reg05__{pool_name}",
                    "family": "Meta1-Simplex",
                    "pool_name": pool_name,
                    "pool": pool_list,
                    "meta": SimplexBlendStacker(l2_reg=0.05),
                    "use_nested_thresholds": False,
                    "rescue_floor": None,
                },
                {
                    "name": f"Meta1_SimplexBlend_Reg20__{pool_name}",
                    "family": "Meta1-Simplex",
                    "pool_name": pool_name,
                    "pool": pool_list,
                    "meta": SimplexBlendStacker(l2_reg=0.20),
                    "use_nested_thresholds": False,
                    "rescue_floor": None,
                },
                {
                    "name": f"Meta2_LogitStack_NoCtx__{pool_name}",
                    "family": "Meta2-Logit",
                    "pool_name": pool_name,
                    "pool": pool_list,
                    "meta": PerLabelLogitStacker(C=0.2, context_mode="none"),
                    "use_nested_thresholds": False,
                    "rescue_floor": None,
                },
                {
                    "name": f"Meta2_LogitStack_TernaryCtx__{pool_name}",
                    "family": "Meta2-Logit-RegimeGuard",
                    "pool_name": pool_name,
                    "pool": pool_list,
                    "meta": PerLabelLogitStacker(C=0.2, context_mode="ternary_only"),
                    "use_nested_thresholds": False,
                    "rescue_floor": None,
                },
                {
                    "name": f"Meta2_LogitStack_ConcatHTM__{pool_name}",
                    "family": "Meta2-Logit-RegimeGuard",
                    "pool_name": pool_name,
                    "pool": pool_list,
                    "meta": PerLabelLogitStacker(C=0.2, context_mode="concat_htm_both"),
                    "use_nested_thresholds": False,
                    "rescue_floor": None,
                },
                {
                    "name": f"Meta3_CrossLabel_Logit_TernaryCtx__{pool_name}",
                    "family": "Meta3-CrossLabel",
                    "pool_name": pool_name,
                    "pool": pool_list,
                    "meta": CrossLabelStacker(backend="logit", C=0.03, context_mode="ternary_only"),
                    "use_nested_thresholds": False,
                    "rescue_floor": None,
                },
                {
                    "name": f"Meta3_CrossLabel_Logit_ConcatHTM__{pool_name}",
                    "family": "Meta3-CrossLabel",
                    "pool_name": pool_name,
                    "pool": pool_list,
                    "meta": CrossLabelStacker(backend="logit", C=0.03, context_mode="concat_htm_both"),
                    "use_nested_thresholds": False,
                    "rescue_floor": None,
                },
                {
                    "name": f"Meta3_CrossLabel_Ridge_TernaryCtx__{pool_name}",
                    "family": "Meta3-CrossLabel",
                    "pool_name": pool_name,
                    "pool": pool_list,
                    "meta": CrossLabelStacker(backend="ridge", alpha=50.0, context_mode="ternary_only"),
                    "use_nested_thresholds": False,
                    "rescue_floor": None,
                },
            ]
        )

    print("\n=== Nested 3-Way Internal CV Evaluation of Level-2 Meta-Learners ===", flush=True)
    evaluated_candidates: list[dict[str, Any]] = []
    for cand in candidates:
        int_res = evaluate_stacker_nested_3way(
            cand["meta"],
            archives,
            cand["pool"],
            X_train,
            Y_train,
            use_nested_thresholds=cand["use_nested_thresholds"],
            rescue_floor=cand["rescue_floor"],
        )
        cand_rec = dict(cand)
        cand_rec["internal_res"] = int_res
        evaluated_candidates.append(cand_rec)
        print(
            f"  {cand['name']:<48s} | int={int_res['internal_score']:.4f} "
            f"(cv5={int_res['score_breakdown']['cv5_comp']:.4f}, "
            f"gcv5={int_res['score_breakdown']['gcv5_comp']:.4f}, "
            f"htm={int_res['score_breakdown']['htm_comp']:.4f})",
            flush=True,
        )

    # Test post-processing (nested OOF thresholds + rescue) on top 2 base meta-learners strictly internally
    evaluated_candidates.sort(key=lambda c: c["internal_res"]["internal_score"], reverse=True)
    top_base = evaluated_candidates[0]
    for pp_name, use_th, r_floor in [
        (f"{top_base['name']}__NestedThresh", True, None),
        (f"{top_base['name']}__NestedThresh_Rescue35", True, 0.35),
    ]:
        int_res = evaluate_stacker_nested_3way(
            top_base["meta"],
            archives,
            top_base["pool"],
            X_train,
            Y_train,
            use_nested_thresholds=use_th,
            rescue_floor=r_floor,
        )
        evaluated_candidates.append(
            {
                "name": pp_name,
                "family": f"{top_base['family']}-PostProc",
                "pool_name": top_base["pool_name"],
                "pool": top_base["pool"],
                "meta": top_base["meta"],
                "use_nested_thresholds": use_th,
                "rescue_floor": r_floor,
                "internal_res": int_res,
            }
        )
        print(
            f"  {pp_name:<48s} | int={int_res['internal_score']:.4f} "
            f"(cv5={int_res['score_breakdown']['cv5_comp']:.4f}, "
            f"gcv5={int_res['score_breakdown']['gcv5_comp']:.4f}, "
            f"htm={int_res['score_breakdown']['htm_comp']:.4f})",
            flush=True,
        )

    # Rank strictly by internal_score BEFORE any blind evaluation
    evaluated_candidates.sort(key=lambda c: c["internal_res"]["internal_score"], reverse=True)
    winner = evaluated_candidates[0]
    print(f"\n>>> Selected Stacker-Best (Internal CV Only): {winner['name']} (internal_score={winner['internal_res']['internal_score']:.4f})", flush=True)

    # Blind evaluation on Test-151 and Gen-29 + Save Artifacts
    summary_rows: list[dict[str, Any]] = []
    json_records: list[dict[str, Any]] = []

    # Determine representative meta-learners to also save .npz archives for downstream audit
    rep_names: set[str] = {winner["name"]}
    for fam_prefix in ("Meta1_SimplexBlend", "Meta2_LogitStack", "Meta3_CrossLabel"):
        for c in evaluated_candidates:
            if c["name"].startswith(fam_prefix):
                rep_names.add(c["name"])
                break

    weights_rows: list[dict[str, Any]] = []

    print("\n=== Final Blind Evaluation of Stackers (Test-151 & Gen-29) ===", flush=True)
    for cand in evaluated_candidates:
        int_res = cand["internal_res"]
        blind_res = fit_full_stacker_and_predict_blind(
            cand["meta"],
            archives,
            cand["pool"],
            X_train,
            Y_train,
            X_test,
            Y_test,
            X_gen,
            Y_gen,
            thresholds=int_res["full_thresholds"],
            rescue_floor=cand["rescue_floor"],
        )

        if cand["name"] == winner["name"]:
            save_stacking_oof_npz("Stacker_Best", int_res, blind_res)
        if cand["name"] in rep_names:
            safe_slug = cand["name"].replace("__", "_")
            save_stacking_oof_npz(safe_slug, int_res, blind_res)

        fitted_m = blind_res["fitted_meta"]
        if isinstance(fitted_m, SimplexBlendStacker):
            for j, t_col in enumerate(TARGET_COLS):
                for m_idx, m_name in enumerate(cand["pool"]):
                    weights_rows.append(
                        {
                            "stacker": cand["name"],
                            "weight_type": "simplex_weight",
                            "target": t_col,
                            "level1_model": m_name,
                            "value": float(fitted_m.weights_[m_idx, j]),
                        }
                    )
        elif isinstance(fitted_m, PerLabelLogitStacker):
            for j, t_col in enumerate(TARGET_COLS):
                for m_idx, m_name in enumerate(cand["pool"]):
                    weights_rows.append(
                        {
                            "stacker": cand["name"],
                            "weight_type": "logit_coef",
                            "target": t_col,
                            "level1_model": m_name,
                            "value": float(fitted_m.coef_matrix_[m_idx, j]),
                        }
                    )

        all_splits = {
            "train_cv5": int_res["train_cv5"],
            "train_group_cv5": int_res["train_group_cv5"],
            "ht_masked_a354": int_res["ht_masked_a354"],
            "ht_masked_600": int_res["ht_masked_600"],
            "test_151": blind_res["test_151"],
            "gen_29": blind_res["gen_29"],
        }
        for split_name, metrics in all_splits.items():
            summary_rows.append(
                metrics_to_summary_row(
                    cand["name"],
                    split_name,
                    metrics,
                    extra={
                        "family": cand["family"],
                        "pool_name": cand["pool_name"],
                        "n_models": len(cand["pool"]),
                        "internal_score": int_res["internal_score"],
                        "cv5_comp": int_res["score_breakdown"]["cv5_comp"],
                        "gcv5_comp": int_res["score_breakdown"]["gcv5_comp"],
                        "htm_comp": int_res["score_breakdown"]["htm_comp"],
                    },
                )
            )
        json_records.append(
            {
                "model": cand["name"],
                "family": cand["family"],
                "pool": cand["pool"],
                "use_nested_thresholds": cand["use_nested_thresholds"],
                "rescue_floor": cand["rescue_floor"],
                "internal_score": int_res["internal_score"],
                "score_breakdown": int_res["score_breakdown"],
                "splits": all_splits,
            }
        )
        te = blind_res["test_151"]
        ge = blind_res["gen_29"]
        print(
            f"  {cand['name']:<48s} | Test151(acc={te['subset_accuracy']:.4f}, micro={te['micro_f1']:.4f}, macro_p={te['macro_f1_present']:.4f}) "
            f"| Gen29(acc={ge['subset_accuracy']:.4f}, micro={ge['micro_f1']:.4f}, macro_p={ge['macro_f1_present']:.4f})",
            flush=True,
        )

    pd.DataFrame(summary_rows).to_csv(
        OUTPUTS_DIR / "stacking_results.csv", index=False, encoding="utf-8"
    )
    pd.DataFrame(weights_rows).to_csv(
        OUTPUTS_DIR / "stacking_weights.csv", index=False, encoding="utf-8"
    )

    best_config = {
        "winning_stacker": winner["name"],
        "family": winner["family"],
        "pool_name": winner["pool_name"],
        "pool": winner["pool"],
        "use_nested_thresholds": winner["use_nested_thresholds"],
        "rescue_floor": winner["rescue_floor"],
        "winning_internal_score": float(winner["internal_res"]["internal_score"]),
        "score_breakdown": winner["internal_res"]["score_breakdown"],
        "level1_internal_ranking": l1_ranking,
        "best_level1_internal_score": float(l1_ranking[0]["internal_score"]),
        "stacking_gain_over_best_single": float(
            winner["internal_res"]["internal_score"] - l1_ranking[0]["internal_score"]
        ),
        "internal_metrics": {
            "train_cv5": winner["internal_res"]["train_cv5"],
            "train_group_cv5": winner["internal_res"]["train_group_cv5"],
            "ht_masked_a354": winner["internal_res"]["ht_masked_a354"],
            "ht_masked_600": winner["internal_res"]["ht_masked_600"],
        },
    }
    save_json(best_config, OUTPUTS_DIR / "stacking_best_config.json")
    save_json(
        {"best_config": best_config, "stackers": json_records},
        OUTPUTS_DIR / "stacking_results.json",
    )

    # ------------------------------------------------------------------
    # MultiSeed-5 Stability for Stacker-Best + SimplexBlend Reference
    # ------------------------------------------------------------------
    if args.skip_multiseed:
        print("\nSkipping MultiSeed-5 (--skip-multiseed).", flush=True)
        return
    print("\n=== Running Stacking MultiSeed-5 Stability ===", flush=True)
    ms_specs = [
        {
            "name": "Stacker_Best",
            "pool": winner["pool"],
            "meta": winner["meta"],
            "use_nested_thresholds": winner["use_nested_thresholds"],
            "rescue_floor": winner["rescue_floor"],
        }
    ]
    # Also include Meta2_LogitStack_ConcatHTM on the same pool (zero extra Level-1 fits!)
    ms_specs.append(
        {
            "name": f"Meta2_LogitStack_ConcatHTM__{winner['pool_name']}",
            "pool": winner["pool"],
            "meta": PerLabelLogitStacker(C=0.2, context_mode="concat_htm_both"),
            "use_nested_thresholds": False,
            "rescue_floor": None,
        }
    )
    if not winner["name"].startswith("Meta1_SimplexBlend"):
        ms_specs.append(
            {
                "name": f"Meta1_SimplexBlend_Reg20__{winner['pool_name']}",
                "pool": winner["pool"],
                "meta": SimplexBlendStacker(l2_reg=0.20),
                "use_nested_thresholds": False,
                "rescue_floor": None,
            }
        )

    ms_df = run_multiseed_stacking(
        ms_specs, X_raw, Y, X_gen, Y_gen, archives_seed42=archives
    )
    ms_df.to_csv(OUTPUTS_DIR / "stacking_multiseed.csv", index=False, encoding="utf-8")

    ms_summary = ms_df[ms_df["seed"].isin(["mean", "std"])]
    for sp in ms_specs:
        m_name = sp["name"]
        for split_tag in ("test_20pct", "gen_29"):
            sub = ms_summary[(ms_summary["model"] == m_name) & (ms_summary["split"] == split_tag)]
            mean_r = sub[sub["seed"] == "mean"].iloc[0]
            std_r = sub[sub["seed"] == "std"].iloc[0]
            print(
                f"[MultiSeed-5] {m_name:<36s} | {split_tag:<10s} | "
                f"acc={mean_r['subset_accuracy']:.4f}±{std_r['subset_accuracy']:.4f}, "
                f"micro={mean_r['micro_f1']:.4f}±{std_r['micro_f1']:.4f}, "
                f"macro_p={mean_r['macro_f1_present']:.4f}±{std_r['macro_f1_present']:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()

"""V2 minimal physical features, two-regime routing flags, and composition weights."""

from __future__ import annotations

from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold

from src.config import (
    COMPOSITION_COLS,
    HEAT_TREATMENT_COLS,
    N_CV_FOLDS,
    RANDOM_SEED,
    RAW_FEATURE_COLS,
    TARGET_COLS,
)
from src.data_utils import get_composition_groups
from src.features import (
    ACTIVE_COMP_COLS,
    compute_domain_descriptors,
    compute_wt_normalized,
)
from src.metrics import evaluate_multilabel, extract_positive_probs

FeatureSetV2Mode = Literal[
    "wt_norm_31",
    "wt_norm_31_regime",
    "wt_norm_31_minphys",
]

NON_LAS_COLS: list[str] = [c for c in COMPOSITION_COLS if c not in ("Al2O3", "SiO2", "Li2O")]

MINPHYS_CANDIDATE_POOL: list[str] = [
    "ratio_SiO2_Al2O3_mol",
    "ratio_Li2O_Al2O3_mol",
    "non_las_oxides_mol",
    "nbo_t",
    "optical_basicity",
    "mean_cation_field_strength",
    "delta_T",
    "stoich_dist_beta_spodumene",
    "stoich_dist_li2si2o5",
]

MAX_MINPHYS_FEATURES: int = 8


def _ensure_raw_df(X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        return X[RAW_FEATURE_COLS].copy()
    return pd.DataFrame(np.asarray(X, dtype=float), columns=RAW_FEATURE_COLS)


def compute_regime_flags(X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
    """Compute regime routing flags strictly from X without inspecting row indices.

    Flags:
        - ``is_ht_missing``: 1.0 when ``T_nucleation == 0.0`` and ``T_crystal == 0.0``.
        - ``is_ternary_phase_diagram``: 1.0 when ``ht_missing`` and ``non_las_wt <= 1e-6``.
    """
    X_df = _ensure_raw_df(X)
    wt_norm = compute_wt_normalized(X_df)
    non_las_wt = wt_norm[NON_LAS_COLS].sum(axis=1).to_numpy(dtype=float)

    t_nuc = X_df["T_nucleation"].to_numpy(dtype=float)
    t_crys = X_df["T_crystal"].to_numpy(dtype=float)
    ht_missing = (t_nuc == 0.0) & (t_crys == 0.0)

    return pd.DataFrame(
        {
            "is_ht_missing": ht_missing.astype(float),
            "is_ternary_phase_diagram": (ht_missing & (non_las_wt <= 1e-6)).astype(float),
        },
        index=X_df.index,
    )


def _build_base_regime_df(X_df: pd.DataFrame) -> pd.DataFrame:
    wt_df = compute_wt_normalized(X_df)
    ht_df = X_df[HEAT_TREATMENT_COLS].astype(float)
    regime_df = compute_regime_flags(X_df)
    return pd.concat([wt_df[ACTIVE_COMP_COLS], ht_df, regime_df], axis=1)


def prune_collinear_features(
    X: pd.DataFrame | np.ndarray,
    candidate_cols: Sequence[str] = MINPHYS_CANDIDATE_POOL,
    corr_threshold: float = 0.85,
    max_features: int = MAX_MINPHYS_FEATURES,
) -> list[str]:
    """Prune collinear physical features strictly using X (|r| < corr_threshold)."""
    if max_features < 0 or max_features > MAX_MINPHYS_FEATURES:
        raise ValueError(f"max_features must be in [0, {MAX_MINPHYS_FEATURES}], got {max_features}")
    if max_features == 0 or len(candidate_cols) == 0:
        return []

    X_df = _ensure_raw_df(X)
    cols = list(candidate_cols)
    dom_df = compute_domain_descriptors(X_df)[cols]
    stds = dom_df.std(axis=0, ddof=0)
    corr_mat = dom_df.corr().abs().fillna(0.0)

    selected: list[str] = []
    for col in cols:
        if float(stds[col]) <= 1e-12:
            continue
        if any(float(corr_mat.loc[col, s]) >= corr_threshold for s in selected):
            continue
        selected.append(col)
        if len(selected) >= max_features:
            break
    return selected


def screen_minphys_features_groupcv(
    X_train: pd.DataFrame | np.ndarray,
    Y_train: pd.DataFrame | np.ndarray,
    candidate_pool: Sequence[str] = MINPHYS_CANDIDATE_POOL,
    corr_threshold: float = 0.85,
    max_features: int = MAX_MINPHYS_FEATURES,
    n_splits: int = N_CV_FOLDS,
    decimals: int = 2,
    random_state: int = RANDOM_SEED,
    n_estimators: int = 200,
    min_gain: float = 0.0,
    n_jobs: int = -1,
) -> dict[str, Any]:
    """Greedy GroupCV-5 screening with |r| < corr_threshold pruning inside X_train."""
    if max_features < 0 or max_features > MAX_MINPHYS_FEATURES:
        raise ValueError(f"max_features must be in [0, {MAX_MINPHYS_FEATURES}], got {max_features}")

    X_df = _ensure_raw_df(X_train)
    if isinstance(Y_train, pd.DataFrame):
        Y_df = Y_train[TARGET_COLS].astype(int).copy()
    else:
        Y_df = pd.DataFrame(np.asarray(Y_train, dtype=int), columns=TARGET_COLS, index=X_df.index)

    pool = list(candidate_pool)
    base_df = _build_base_regime_df(X_df)
    dom_df = compute_domain_descriptors(X_df)[pool]
    stds = dom_df.std(axis=0, ddof=0)
    corr_mat = dom_df.corr().abs().fillna(0.0)

    groups = get_composition_groups(X_df, decimals=decimals)
    n_unique_groups = int(len(np.unique(groups)))
    n_splits_eff = min(int(n_splits), n_unique_groups)
    if n_splits_eff < 2:
        pruned = prune_collinear_features(
            X_df, pool, corr_threshold=corr_threshold, max_features=max_features
        )
        return {
            "selected_features": pruned,
            "base_score": float("nan"),
            "best_score": float("nan"),
            "history": [],
            "corr_matrix": corr_mat,
        }

    gcv_splits = list(GroupKFold(n_splits=n_splits_eff).split(X_df, Y_df, groups=groups))

    def _eval_cols(cols: Sequence[str]) -> tuple[float, dict[str, Any]]:
        feat_df = pd.concat([base_df, dom_df[list(cols)]], axis=1) if cols else base_df
        oof_prob = np.zeros((len(X_df), Y_df.shape[1]), dtype=float)
        for tr_idx, va_idx in gcv_splits:
            rf = RandomForestClassifier(
                n_estimators=int(n_estimators),
                max_features="sqrt",
                random_state=int(random_state),
                n_jobs=1,
            )
            rf.fit(feat_df.iloc[tr_idx], Y_df.iloc[tr_idx])
            oof_prob[va_idx] = extract_positive_probs(rf, feat_df.iloc[va_idx])
        pred = (oof_prob >= 0.5).astype(int)
        metrics = evaluate_multilabel(Y_df, pred, Y_prob=oof_prob)
        comp_score = 0.5 * float(metrics["micro_f1"]) + 0.5 * float(
            metrics["macro_f1_present"]
        )
        return comp_score, metrics

    base_score, base_metrics = _eval_cols([])
    best_score = base_score
    selected: list[str] = []
    remaining = [c for c in pool if float(stds[c]) > 1e-12]
    history: list[dict[str, Any]] = [
        {
            "step": 0,
            "added_feature": None,
            "selected_features": [],
            "gcv_comp_score": float(base_score),
            "micro_f1": float(base_metrics["micro_f1"]),
            "macro_f1_present": float(base_metrics["macro_f1_present"]),
        }
    ]

    step = 0
    while len(selected) < max_features and remaining:
        feasible = [
            c
            for c in remaining
            if not any(float(corr_mat.loc[c, s]) >= corr_threshold for s in selected)
        ]
        if not feasible:
            break

        if n_jobs == 1 or len(feasible) == 1:
            results = [_eval_cols(selected + [c]) for c in feasible]
        else:
            results = Parallel(n_jobs=n_jobs)(
                delayed(_eval_cols)(selected + [c]) for c in feasible
            )

        best_idx = max(range(len(feasible)), key=lambda i: results[i][0])
        top_feat = feasible[best_idx]
        top_score, top_metrics = results[best_idx]

        step += 1
        accepted = top_score > best_score + float(min_gain)
        history.append(
            {
                "step": step,
                "added_feature": top_feat,
                "selected_features": selected + [top_feat] if accepted else list(selected),
                "gcv_comp_score": float(top_score),
                "delta": float(top_score - best_score),
                "micro_f1": float(top_metrics["micro_f1"]),
                "macro_f1_present": float(top_metrics["macro_f1_present"]),
                "accepted": bool(accepted),
            }
        )
        if accepted:
            selected.append(top_feat)
            best_score = top_score
            remaining.remove(top_feat)
        else:
            break

    return {
        "selected_features": selected,
        "base_score": float(base_score),
        "best_score": float(best_score),
        "history": history,
        "corr_matrix": corr_mat,
    }


def compute_inverse_composition_weights(
    X: pd.DataFrame | np.ndarray,
    alpha: float = 0.5,
    decimals: int = 2,
) -> np.ndarray:
    """Compute normalized inverse-composition sample weights (mean == 1.0)."""
    X_df = _ensure_raw_df(X)
    if len(X_df) == 0:
        return np.empty(0, dtype=float)
    groups = get_composition_groups(X_df, decimals=decimals)
    counts = np.bincount(groups)
    weights = (1.0 / counts[groups].astype(float)) ** float(alpha)
    mean_w = float(np.mean(weights))
    if mean_w > 0.0:
        weights = weights / mean_w
    return weights.astype(float)


class GlassCeramicFeatureEngineerV2(BaseEstimator, TransformerMixin):
    """Leak-free V2 feature transformer with wt% normalization, regime flags, and minphys."""

    def __init__(
        self,
        feature_set: FeatureSetV2Mode = "wt_norm_31_minphys",
        candidate_pool: Sequence[str] | None = None,
        corr_threshold: float = 0.85,
        max_phys_features: int = MAX_MINPHYS_FEATURES,
        screen_with_groupcv: bool = True,
        selected_phys_features: Sequence[str] | None = None,
        screening_n_estimators: int = 200,
        screening_min_gain: float = 0.0,
        n_splits: int = N_CV_FOLDS,
        decimals: int = 2,
        random_state: int = RANDOM_SEED,
    ) -> None:
        self.feature_set = feature_set
        self.candidate_pool = candidate_pool
        self.corr_threshold = corr_threshold
        self.max_phys_features = max_phys_features
        self.screen_with_groupcv = screen_with_groupcv
        self.selected_phys_features = selected_phys_features
        self.screening_n_estimators = screening_n_estimators
        self.screening_min_gain = screening_min_gain
        self.n_splits = n_splits
        self.decimals = decimals
        self.random_state = random_state

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.DataFrame | np.ndarray | None = None,
    ) -> "GlassCeramicFeatureEngineerV2":
        if self.feature_set not in ("wt_norm_31", "wt_norm_31_regime", "wt_norm_31_minphys"):
            raise ValueError(f"Unknown feature_set mode: {self.feature_set}")
        if self.max_phys_features < 0 or self.max_phys_features > MAX_MINPHYS_FEATURES:
            raise ValueError(
                f"max_phys_features must be in [0, {MAX_MINPHYS_FEATURES}], got {self.max_phys_features}"
            )

        X_df = _ensure_raw_df(X)
        pool = (
            list(self.candidate_pool)
            if self.candidate_pool is not None
            else list(MINPHYS_CANDIDATE_POOL)
        )

        self.screening_result_: dict[str, Any] | None = None
        if self.feature_set in ("wt_norm_31", "wt_norm_31_regime"):
            self.selected_phys_features_ = []
        elif self.selected_phys_features is not None:
            self.selected_phys_features_ = prune_collinear_features(
                X_df,
                candidate_cols=list(self.selected_phys_features),
                corr_threshold=self.corr_threshold,
                max_features=self.max_phys_features,
            )
        elif self.screen_with_groupcv and y is not None and len(X_df) >= 2 * self.n_splits:
            groups = get_composition_groups(X_df, decimals=self.decimals)
            if len(np.unique(groups)) >= 2:
                res = screen_minphys_features_groupcv(
                    X_df,
                    y,
                    candidate_pool=pool,
                    corr_threshold=self.corr_threshold,
                    max_features=self.max_phys_features,
                    n_splits=self.n_splits,
                    decimals=self.decimals,
                    random_state=self.random_state,
                    n_estimators=self.screening_n_estimators,
                    min_gain=self.screening_min_gain,
                )
                self.screening_result_ = res
                self.selected_phys_features_ = list(res["selected_features"])
            else:
                self.selected_phys_features_ = prune_collinear_features(
                    X_df,
                    candidate_cols=pool,
                    corr_threshold=self.corr_threshold,
                    max_features=self.max_phys_features,
                )
        else:
            self.selected_phys_features_ = prune_collinear_features(
                X_df,
                candidate_cols=pool,
                corr_threshold=self.corr_threshold,
                max_features=self.max_phys_features,
            )

        self.feature_names_out_ = list(self.transform(X_df.iloc[:1]).columns)
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        X_df = _ensure_raw_df(X)
        wt_df = compute_wt_normalized(X_df)
        ht_df = X_df[HEAT_TREATMENT_COLS].astype(float)

        if self.feature_set == "wt_norm_31":
            return pd.concat([wt_df[ACTIVE_COMP_COLS], ht_df], axis=1)

        regime_df = compute_regime_flags(X_df)
        if self.feature_set == "wt_norm_31_regime":
            return pd.concat([wt_df[ACTIVE_COMP_COLS], ht_df, regime_df], axis=1)

        if self.feature_set == "wt_norm_31_minphys":
            if not hasattr(self, "selected_phys_features_"):
                raise RuntimeError("Call fit() before transform() for wt_norm_31_minphys.")
            parts = [wt_df[ACTIVE_COMP_COLS], ht_df, regime_df]
            if self.selected_phys_features_:
                dom_df = compute_domain_descriptors(X_df)[self.selected_phys_features_]
                parts.append(dom_df)
            return pd.concat(parts, axis=1)

        raise ValueError(f"Unknown feature_set mode: {self.feature_set}")

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if hasattr(self, "feature_names_out_"):
            return np.asarray(self.feature_names_out_, dtype=object)
        raise AttributeError("Call fit() before get_feature_names_out().")

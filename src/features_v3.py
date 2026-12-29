"""V3 domain descriptors, joint CV feature screening, and composition-only feature engineer."""

from __future__ import annotations

import os
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold

from src.config import (
    HEAT_TREATMENT_COLS,
    N_CV_FOLDS,
    RANDOM_SEED,
    TARGET_COLS,
)
from src.data_utils import get_composition_groups, get_multilabel_cv
from src.features import (
    ACTIVE_COMP_COLS,
    _safe_div,
    compute_domain_descriptors,
    compute_mol_pct,
    compute_wt_normalized,
)
from src.features_v2 import (
    MINPHYS_CANDIDATE_POOL,
    _build_base_regime_df,
    _ensure_raw_df,
    compute_regime_flags,
)
from src.metrics import evaluate_multilabel, extract_positive_probs

FeatureSetV3Mode = Literal[
    "wt_norm_31_regime",
    "wt_norm_31_minphys_r2",
    "wt_norm_31_v3phys",
    "wt_norm_27_componly",
]

MAX_V3_PHYS_FEATURES: int = 10

R2_CURATED_MINPHYS_FEATURES: list[str] = [
    "optical_basicity",
    "ratio_SiO2_Al2O3_mol",
    "non_las_oxides_mol",
    "nbo_t",
    "delta_T",
]

V3_EXTRA_DESCRIPTORS: list[str] = [
    "zro2_nucleator_share",
    "zro2_tio2_log_ratio",
    "ratio_Li2O_alkali_mol",
    "ratio_K2O_alkali_mol",
    "divalent_modifiers_mol",
    "excess_SiO2_spodumene_mol",
    "excess_Li2O_Al2O3_norm",
    "stoich_dist_keatite",
    "thermal_budget_ratio",
]

V3_CANDIDATE_POOL: list[str] = list(
    dict.fromkeys(
        list(MINPHYS_CANDIDATE_POOL)
        + [
            "stoich_dist_eucryptite",
            "nucleating_agents_mol",
            "ratio_alkali_Al2O3_mol",
            "ratio_AlSi_Li2O_mol",
            "shannon_entropy",
            "las_ternary_mol_frac",
        ]
        + V3_EXTRA_DESCRIPTORS
    )
)

REGIME_FLAG_COLS: tuple[str, ...] = ("is_ht_missing", "is_ternary_phase_diagram")

THERMAL_DESCRIPTOR_COLS: tuple[str, ...] = (
    "delta_T",
    "T_crystal_ratio",
    "thermal_budget_nuc",
    "thermal_budget_crys",
    "total_time",
    "thermal_budget_ratio",
)

_FORBIDDEN_COMPONLY_COLS: frozenset[str] = frozenset(
    list(HEAT_TREATMENT_COLS) + list(REGIME_FLAG_COLS) + list(THERMAL_DESCRIPTOR_COLS)
)


def is_thermal_or_regime_feature(col: str) -> bool:
    """Return True if a feature depends on heat-treatment schedule or regime flags."""
    if col in _FORBIDDEN_COMPONLY_COLS:
        return True
    if col.startswith("thermal_budget_") or col.startswith("T_"):
        return True
    return False


V3_COMPOSITION_ONLY_DESCRIPTORS: list[str] = [
    c for c in V3_CANDIDATE_POOL if not is_thermal_or_regime_feature(c)
]


def filter_composition_only_descriptors(cols: Sequence[str]) -> list[str]:
    """Filter a descriptor sequence down to strictly composition-dependent features."""
    return [str(c) for c in cols if not is_thermal_or_regime_feature(str(c))]


def strip_thermal_and_regime_features(df: pd.DataFrame) -> pd.DataFrame:
    """Drop all HEAT_TREATMENT_COLS, regime flags, and thermal descriptors from df."""
    keep_cols = [c for c in df.columns if not is_thermal_or_regime_feature(str(c))]
    return df[keep_cols].copy()


def compute_domain_descriptors_v3(X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
    """Compute Round 1-2 domain descriptors plus 9 zero-safe V3 physical descriptors."""
    X_df = _ensure_raw_df(X)
    base_dom = compute_domain_descriptors(X_df)
    mol_df = compute_mol_pct(X_df)

    sio2_m = mol_df["SiO2"].to_numpy(dtype=float)
    al2o3_m = mol_df["Al2O3"].to_numpy(dtype=float)
    li2o_m = mol_df["Li2O"].to_numpy(dtype=float)
    na2o_m = mol_df["Na2O"].to_numpy(dtype=float)
    k2o_m = mol_df["K2O"].to_numpy(dtype=float)
    zro2_m = mol_df["ZrO2"].to_numpy(dtype=float)
    tio2_m = mol_df["TiO2"].to_numpy(dtype=float)
    p2o5_m = mol_df["P2O5"].to_numpy(dtype=float)
    sno2_m = mol_df["SnO2"].to_numpy(dtype=float)

    alkali_m = li2o_m + na2o_m + k2o_m
    nuc_sum = zro2_m + tio2_m + p2o5_m + sno2_m

    zro2_nucleator_share = _safe_div(zro2_m, nuc_sum, fill=0.0)
    zro2_tio2_log_ratio = np.log((np.maximum(zro2_m, 0.0) + 0.05) / (np.maximum(tio2_m, 0.0) + 0.05))
    ratio_li2o_alkali_mol = _safe_div(li2o_m, alkali_m, fill=0.0)
    ratio_k2o_alkali_mol = _safe_div(k2o_m, alkali_m, fill=0.0)

    divalent_modifiers_mol = (
        mol_df["MgO"] + mol_df["ZnO"] + mol_df["BaO"] + mol_df["CaO"] + mol_df["SrO"]
    ).to_numpy(dtype=float)
    excess_sio2_spodumene_mol = (sio2_m - 4.0 * np.minimum(li2o_m, al2o3_m)) / 100.0
    excess_li2o_al2o3_norm = _safe_div(li2o_m - al2o3_m, li2o_m + al2o3_m, fill=0.0)

    las_sum = li2o_m + al2o3_m + sio2_m
    t_li = _safe_div(li2o_m, las_sum, fill=0.0)
    t_al = _safe_div(al2o3_m, las_sum, fill=0.0)
    t_si = _safe_div(sio2_m, las_sum, fill=0.0)
    dist_keatite = np.sqrt(
        (t_li - 1.0 / 8.0) ** 2 + (t_al - 1.0 / 8.0) ** 2 + (t_si - 6.0 / 8.0) ** 2
    )
    stoich_dist_keatite = np.where(las_sum > 1e-6, dist_keatite, 1.0)

    ht_missing = base_dom["is_ht_missing"].to_numpy(dtype=float) > 0.5
    tb_nuc = np.maximum(0.0, base_dom["thermal_budget_nuc"].to_numpy(dtype=float))
    tb_crys = np.maximum(0.0, base_dom["thermal_budget_crys"].to_numpy(dtype=float))
    thermal_budget_ratio = np.where(ht_missing, 0.0, _safe_div(tb_crys, tb_nuc + 1.0, fill=0.0))

    v3_df = pd.DataFrame(
        {
            "zro2_nucleator_share": zro2_nucleator_share,
            "zro2_tio2_log_ratio": zro2_tio2_log_ratio,
            "ratio_Li2O_alkali_mol": ratio_li2o_alkali_mol,
            "ratio_K2O_alkali_mol": ratio_k2o_alkali_mol,
            "divalent_modifiers_mol": divalent_modifiers_mol,
            "excess_SiO2_spodumene_mol": excess_sio2_spodumene_mol,
            "excess_Li2O_Al2O3_norm": excess_li2o_al2o3_norm,
            "stoich_dist_keatite": stoich_dist_keatite,
            "thermal_budget_ratio": thermal_budget_ratio,
        },
        index=X_df.index,
    )
    return pd.concat([base_dom, v3_df], axis=1)


def prune_collinear_v3_features(
    X: pd.DataFrame | np.ndarray,
    candidate_cols: Sequence[str] = V3_CANDIDATE_POOL,
    corr_threshold: float = 0.85,
    max_features: int = MAX_V3_PHYS_FEATURES,
) -> list[str]:
    """Prune collinear V3 physical features strictly using X (|r| < corr_threshold)."""
    if max_features < 0 or max_features > MAX_V3_PHYS_FEATURES:
        raise ValueError(
            f"max_features must be in [0, {MAX_V3_PHYS_FEATURES}], got {max_features}"
        )
    if max_features == 0 or len(candidate_cols) == 0:
        return []

    X_df = _ensure_raw_df(X)
    cols = list(candidate_cols)
    dom_df = compute_domain_descriptors_v3(X_df)[cols]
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


def screen_v3_features_joint_cv(
    X_train: pd.DataFrame | np.ndarray,
    Y_train: pd.DataFrame | np.ndarray,
    candidate_pool: Sequence[str] | None = None,
    corr_threshold: float = 0.85,
    max_features: int = MAX_V3_PHYS_FEATURES,
    n_splits: int = N_CV_FOLDS,
    decimals: int = 2,
    random_state: int = RANDOM_SEED,
    n_estimators: int = 100,
    gcv_weight: float = 0.7,
    cv_weight: float = 0.3,
    min_gain: float = 1e-4,
    patience: int = 2,
    composition_only: bool = False,
    n_jobs: int = -1,
) -> dict[str, Any]:
    """Greedy joint CV screening (0.7*GroupCV-5 + 0.3*CV-5) strictly inside X_train.

    Enforces |r| < corr_threshold collinearity pruning, max_features <= 10,
    explicit min_gain > 0, and a multi-step patience lookahead so screening does not
    halt prematurely on a single flat candidate when a two-step pair yields gain.
    """
    if max_features < 0 or max_features > MAX_V3_PHYS_FEATURES:
        raise ValueError(
            f"max_features must be in [0, {MAX_V3_PHYS_FEATURES}], got {max_features}"
        )
    if float(min_gain) <= 0.0:
        raise ValueError(f"min_gain must be strictly > 0, got {min_gain}")
    if int(patience) < 1:
        raise ValueError(f"patience must be >= 1, got {patience}")

    X_df = _ensure_raw_df(X_train)
    if isinstance(Y_train, pd.DataFrame):
        Y_df = Y_train[TARGET_COLS].astype(int).copy()
    else:
        Y_df = pd.DataFrame(
            np.asarray(Y_train, dtype=int), columns=TARGET_COLS, index=X_df.index
        )

    if candidate_pool is None:
        pool = (
            list(V3_COMPOSITION_ONLY_DESCRIPTORS)
            if composition_only
            else list(V3_CANDIDATE_POOL)
        )
    else:
        pool = (
            filter_composition_only_descriptors(candidate_pool)
            if composition_only
            else [str(c) for c in candidate_pool]
        )

    if composition_only:
        base_df = compute_wt_normalized(X_df)[ACTIVE_COMP_COLS]
    else:
        base_df = _build_base_regime_df(X_df)

    dom_df = compute_domain_descriptors_v3(X_df)[pool] if pool else pd.DataFrame(index=X_df.index)
    stds = dom_df.std(axis=0, ddof=0) if pool else pd.Series(dtype=float)
    corr_mat = dom_df.corr().abs().fillna(0.0) if pool else pd.DataFrame()

    groups = get_composition_groups(X_df, decimals=decimals)
    n_unique_groups = int(len(np.unique(groups)))
    n_splits_gcv = min(int(n_splits), n_unique_groups)
    n_splits_cv = min(int(n_splits), len(X_df))

    if n_splits_gcv < 2 or n_splits_cv < 2 or max_features == 0 or not pool:
        pruned = prune_collinear_v3_features(
            X_df,
            candidate_cols=pool,
            corr_threshold=corr_threshold,
            max_features=max_features,
        )
        return {
            "selected_features": pruned,
            "base_score": float("nan"),
            "best_score": float("nan"),
            "history": [],
            "corr_matrix": corr_mat,
            "gcv_weight": float(gcv_weight),
            "cv_weight": float(cv_weight),
            "min_gain": float(min_gain),
            "patience": int(patience),
        }

    gcv_splits = list(GroupKFold(n_splits=n_splits_gcv).split(X_df, Y_df, groups=groups))
    cv_splits = list(
        get_multilabel_cv(n_splits=n_splits_cv, random_state=int(random_state)).split(X_df, Y_df)
    )

    def _run_cv_oof(feat_df: pd.DataFrame, splits: list[tuple[np.ndarray, np.ndarray]]) -> tuple[float, dict[str, Any]]:
        oof_prob = np.zeros((len(X_df), Y_df.shape[1]), dtype=float)
        for tr_idx, va_idx in splits:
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
        comp = 0.5 * float(metrics["micro_f1"]) + 0.5 * float(metrics["macro_f1_present"])
        return comp, metrics

    def _eval_cols(cols: Sequence[str]) -> tuple[float, float, float, dict[str, Any], dict[str, Any]]:
        feat_df = pd.concat([base_df, dom_df[list(cols)]], axis=1) if cols else base_df
        gcv_comp, gcv_m = _run_cv_oof(feat_df, gcv_splits)
        cv_comp, cv_m = _run_cv_oof(feat_df, cv_splits)
        joint = float(gcv_weight) * gcv_comp + float(cv_weight) * cv_comp
        return joint, gcv_comp, cv_comp, gcv_m, cv_m

    base_joint, base_gcv, base_cv, base_gcv_m, base_cv_m = _eval_cols([])
    best_score = base_joint
    best_selected: list[str] = []
    working_selected: list[str] = []
    remaining = [c for c in pool if float(stds[c]) > 1e-12]

    history: list[dict[str, Any]] = [
        {
            "step": 0,
            "added_feature": None,
            "tentative_features": [],
            "best_selected_so_far": [],
            "joint_score": float(base_joint),
            "gcv_comp_score": float(base_gcv),
            "cv_comp_score": float(base_cv),
            "gcv_micro_f1": float(base_gcv_m["micro_f1"]),
            "gcv_macro_f1_present": float(base_gcv_m["macro_f1_present"]),
            "cv_micro_f1": float(base_cv_m["micro_f1"]),
            "cv_macro_f1_present": float(base_cv_m["macro_f1_present"]),
            "delta": 0.0,
            "improved": False,
            "no_improve_steps": 0,
        }
    ]

    step = 0
    no_improve_steps = 0
    while len(working_selected) < max_features and remaining:
        feasible = [
            c
            for c in remaining
            if not any(float(corr_mat.loc[c, s]) >= corr_threshold for s in working_selected)
        ]
        if not feasible:
            break

        if n_jobs == 1 or len(feasible) == 1:
            results = [_eval_cols(working_selected + [c]) for c in feasible]
        else:
            effective_jobs = (
                min(4, os.cpu_count() or 1) if int(n_jobs) < 0 else int(n_jobs)
            )
            if effective_jobs <= 1:
                results = [_eval_cols(working_selected + [c]) for c in feasible]
            else:
                results = Parallel(n_jobs=effective_jobs, prefer="threads")(
                    delayed(_eval_cols)(working_selected + [c]) for c in feasible
                )

        best_idx = max(range(len(feasible)), key=lambda i: results[i][0])
        top_feat = feasible[best_idx]
        top_joint, top_gcv, top_cv, top_gcv_m, top_cv_m = results[best_idx]

        step += 1
        delta = float(top_joint - best_score)
        improved = top_joint > best_score + float(min_gain)

        working_selected.append(top_feat)
        remaining.remove(top_feat)

        if improved:
            best_score = top_joint
            best_selected = list(working_selected)
            no_improve_steps = 0
        else:
            no_improve_steps += 1

        history.append(
            {
                "step": step,
                "added_feature": top_feat,
                "tentative_features": list(working_selected),
                "best_selected_so_far": list(best_selected),
                "joint_score": float(top_joint),
                "gcv_comp_score": float(top_gcv),
                "cv_comp_score": float(top_cv),
                "gcv_micro_f1": float(top_gcv_m["micro_f1"]),
                "gcv_macro_f1_present": float(top_gcv_m["macro_f1_present"]),
                "cv_micro_f1": float(top_cv_m["micro_f1"]),
                "cv_macro_f1_present": float(top_cv_m["macro_f1_present"]),
                "delta": delta,
                "improved": bool(improved),
                "no_improve_steps": int(no_improve_steps),
            }
        )

        if no_improve_steps >= int(patience):
            break

    return {
        "selected_features": list(best_selected),
        "base_score": float(base_joint),
        "best_score": float(best_score),
        "history": history,
        "corr_matrix": corr_mat,
        "gcv_weight": float(gcv_weight),
        "cv_weight": float(cv_weight),
        "min_gain": float(min_gain),
        "patience": int(patience),
    }


class GlassCeramicFeatureEngineerV3(BaseEstimator, TransformerMixin):
    """Leak-free V3 feature transformer supporting regime, minphys_r2, v3phys, and componly."""

    def __init__(
        self,
        feature_set: FeatureSetV3Mode = "wt_norm_31_v3phys",
        candidate_pool: Sequence[str] | None = None,
        corr_threshold: float = 0.85,
        max_phys_features: int = MAX_V3_PHYS_FEATURES,
        screen_with_joint_cv: bool = True,
        selected_phys_features: Sequence[str] | None = None,
        screening_n_estimators: int = 100,
        screening_min_gain: float = 1e-4,
        screening_patience: int = 2,
        gcv_weight: float = 0.7,
        cv_weight: float = 0.3,
        n_splits: int = N_CV_FOLDS,
        decimals: int = 2,
        random_state: int = RANDOM_SEED,
        composition_only: bool = False,
    ) -> None:
        self.feature_set = feature_set
        self.candidate_pool = candidate_pool
        self.corr_threshold = corr_threshold
        self.max_phys_features = max_phys_features
        self.screen_with_joint_cv = screen_with_joint_cv
        self.selected_phys_features = selected_phys_features
        self.screening_n_estimators = screening_n_estimators
        self.screening_min_gain = screening_min_gain
        self.screening_patience = screening_patience
        self.gcv_weight = gcv_weight
        self.cv_weight = cv_weight
        self.n_splits = n_splits
        self.decimals = decimals
        self.random_state = random_state
        self.composition_only = composition_only

    def _is_componly(self) -> bool:
        return bool(self.composition_only or self.feature_set == "wt_norm_27_componly")

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.DataFrame | np.ndarray | None = None,
    ) -> "GlassCeramicFeatureEngineerV3":
        valid_modes = (
            "wt_norm_31_regime",
            "wt_norm_31_minphys_r2",
            "wt_norm_31_v3phys",
            "wt_norm_27_componly",
        )
        if self.feature_set not in valid_modes:
            raise ValueError(f"Unknown feature_set mode: {self.feature_set}")
        if self.max_phys_features < 0 or self.max_phys_features > MAX_V3_PHYS_FEATURES:
            raise ValueError(
                f"max_phys_features must be in [0, {MAX_V3_PHYS_FEATURES}], got {self.max_phys_features}"
            )

        X_df = _ensure_raw_df(X)
        is_componly = self._is_componly()

        if self.candidate_pool is not None:
            pool = [str(c) for c in self.candidate_pool]
        elif self.feature_set == "wt_norm_31_minphys_r2":
            pool = list(MINPHYS_CANDIDATE_POOL)
        else:
            pool = list(V3_CANDIDATE_POOL)

        if is_componly:
            pool = filter_composition_only_descriptors(pool)

        self.screening_result_: dict[str, Any] | None = None

        if self.feature_set == "wt_norm_31_regime":
            self.selected_phys_features_ = []
        elif self.selected_phys_features is not None:
            cand = [str(c) for c in self.selected_phys_features]
            if is_componly:
                cand = filter_composition_only_descriptors(cand)
            self.selected_phys_features_ = prune_collinear_v3_features(
                X_df,
                candidate_cols=cand,
                corr_threshold=self.corr_threshold,
                max_features=self.max_phys_features,
            )
        elif self.feature_set == "wt_norm_31_minphys_r2" and self.candidate_pool is None:
            cand = list(R2_CURATED_MINPHYS_FEATURES)
            if is_componly:
                cand = filter_composition_only_descriptors(cand)
            self.selected_phys_features_ = prune_collinear_v3_features(
                X_df,
                candidate_cols=cand,
                corr_threshold=self.corr_threshold,
                max_features=self.max_phys_features,
            )
        elif self.screen_with_joint_cv and y is not None and len(X_df) >= 2 * self.n_splits:
            groups = get_composition_groups(X_df, decimals=self.decimals)
            if len(np.unique(groups)) >= 2:
                res = screen_v3_features_joint_cv(
                    X_df,
                    y,
                    candidate_pool=pool,
                    corr_threshold=self.corr_threshold,
                    max_features=self.max_phys_features,
                    n_splits=self.n_splits,
                    decimals=self.decimals,
                    random_state=self.random_state,
                    n_estimators=self.screening_n_estimators,
                    gcv_weight=self.gcv_weight,
                    cv_weight=self.cv_weight,
                    min_gain=self.screening_min_gain,
                    patience=self.screening_patience,
                    composition_only=is_componly,
                )
                self.screening_result_ = res
                self.selected_phys_features_ = list(res["selected_features"])
            else:
                self.selected_phys_features_ = prune_collinear_v3_features(
                    X_df,
                    candidate_cols=pool,
                    corr_threshold=self.corr_threshold,
                    max_features=self.max_phys_features,
                )
        else:
            self.selected_phys_features_ = prune_collinear_v3_features(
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
        is_componly = self._is_componly()

        if is_componly:
            if not hasattr(self, "selected_phys_features_"):
                raise RuntimeError("Call fit() before transform().")
            parts = [wt_df[ACTIVE_COMP_COLS]]
            comp_phys = filter_composition_only_descriptors(self.selected_phys_features_)
            if comp_phys:
                dom_df = compute_domain_descriptors_v3(X_df)[comp_phys]
                parts.append(dom_df)
            return pd.concat(parts, axis=1)

        ht_df = X_df[HEAT_TREATMENT_COLS].astype(float)
        regime_df = compute_regime_flags(X_df)

        if self.feature_set == "wt_norm_31_regime":
            return pd.concat([wt_df[ACTIVE_COMP_COLS], ht_df, regime_df], axis=1)

        if self.feature_set in ("wt_norm_31_minphys_r2", "wt_norm_31_v3phys"):
            if not hasattr(self, "selected_phys_features_"):
                raise RuntimeError(f"Call fit() before transform() for {self.feature_set}.")
            parts = [wt_df[ACTIVE_COMP_COLS], ht_df, regime_df]
            if self.selected_phys_features_:
                dom_df = compute_domain_descriptors_v3(X_df)[self.selected_phys_features_]
                parts.append(dom_df)
            return pd.concat(parts, axis=1)

        raise ValueError(f"Unknown feature_set mode: {self.feature_set}")

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if hasattr(self, "feature_names_out_"):
            return np.asarray(self.feature_names_out_, dtype=object)
        raise AttributeError("Call fit() before get_feature_names_out().")

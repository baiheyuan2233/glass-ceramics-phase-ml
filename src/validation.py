"""Shared zero-leakage internal 3-way CV protocol and MultiSeed-5 evaluation helpers."""

from __future__ import annotations

import inspect
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import GroupKFold

from src.config import (
    COMPOSITION_COLS,
    HEAT_TREATMENT_COLS,
    MULTI_SEEDS,
    N_CV_FOLDS,
    RANDOM_SEED,
    RAW_FEATURE_COLS,
    TARGET_COLS,
    TEST_SIZE,
)
from src.data_utils import get_canonical_split, get_composition_groups
from src.features import compute_wt_normalized
from src.metrics import evaluate_multilabel, extract_positive_probs
from src.models import apply_thresholds, tune_per_label_thresholds

MULTISEED_LIST: list[int] = list(MULTI_SEEDS)
NON_LAS_COLS: list[str] = [c for c in COMPOSITION_COLS if c not in ("Al2O3", "SiO2", "Li2O")]


def _ensure_raw_df(X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        return X[RAW_FEATURE_COLS].copy()
    return pd.DataFrame(np.asarray(X, dtype=float), columns=RAW_FEATURE_COLS)


def _ensure_target_df(Y: pd.DataFrame | np.ndarray) -> pd.DataFrame:
    if isinstance(Y, pd.DataFrame):
        return Y[TARGET_COLS].astype(int).copy()
    return pd.DataFrame(np.asarray(Y, dtype=int), columns=TARGET_COLS)


def get_train_cv5_splits(
    X_train: pd.DataFrame | np.ndarray,
    Y_train: pd.DataFrame | np.ndarray,
    n_splits: int = N_CV_FOLDS,
    seed: int = RANDOM_SEED,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return 5-fold MultilabelStratifiedKFold splits strictly inside X_train."""
    X_df = _ensure_raw_df(X_train)
    Y_df = _ensure_target_df(Y_train)
    splitter = MultilabelStratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=seed
    )
    return [
        (np.asarray(tr_idx, dtype=int), np.asarray(va_idx, dtype=int))
        for tr_idx, va_idx in splitter.split(X_df, Y_df)
    ]


def get_train_groupcv5_splits(
    X_train: pd.DataFrame | np.ndarray,
    Y_train: pd.DataFrame | np.ndarray | None = None,
    n_splits: int = N_CV_FOLDS,
    decimals: int = 2,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return 5-fold GroupKFold splits grouped by rounded oxide composition."""
    X_df = _ensure_raw_df(X_train)
    groups = get_composition_groups(X_df, decimals=decimals)
    splitter = GroupKFold(n_splits=n_splits)
    y_dummy = _ensure_target_df(Y_train) if Y_train is not None else np.zeros(len(X_df), dtype=int)
    return [
        (np.asarray(tr_idx, dtype=int), np.asarray(va_idx, dtype=int))
        for tr_idx, va_idx in splitter.split(X_df, y_dummy, groups=groups)
    ]


def get_multicomponent_mask(X: pd.DataFrame | np.ndarray, tol: float = 1e-6) -> np.ndarray:
    """Detect multi-component rows strictly from X via normalized non-LAS wt% > tol."""
    X_df = _ensure_raw_df(X)
    wt_norm = compute_wt_normalized(X_df)
    non_las_wt = wt_norm[NON_LAS_COLS].sum(axis=1).to_numpy(dtype=float)
    return non_las_wt > tol


def mask_multicomponent_ht(
    X: pd.DataFrame | np.ndarray, tol: float = 1e-6
) -> pd.DataFrame | np.ndarray:
    """Return a copy of X with HEAT_TREATMENT_COLS set to 0.0 on multi-component rows."""
    mask = get_multicomponent_mask(X, tol=tol)
    if isinstance(X, pd.DataFrame):
        X_masked = X.copy()
        X_masked.loc[mask, HEAT_TREATMENT_COLS] = 0.0
        return X_masked

    X_arr = np.asarray(X, dtype=float).copy()
    ht_start = len(COMPOSITION_COLS)
    ht_end = ht_start + len(HEAT_TREATMENT_COLS)
    X_arr[mask, ht_start:ht_end] = 0.0
    return X_arr


get_ht_masked_X = mask_multicomponent_ht


def compute_internal_score_breakdown(
    cv5_metrics: dict[str, Any],
    gcv5_metrics: dict[str, Any],
    ht_masked_a_metrics: dict[str, Any],
) -> dict[str, float]:
    """Compute component scores and weighted composite internal_score per SPEC.md §2.2."""
    cv5_comp = 0.5 * float(cv5_metrics["micro_f1"]) + 0.5 * float(
        cv5_metrics["macro_f1_present"]
    )
    gcv5_comp = 0.5 * float(gcv5_metrics["micro_f1"]) + 0.5 * float(
        gcv5_metrics["macro_f1_present"]
    )
    htm_comp = 0.5 * float(ht_masked_a_metrics["micro_f1"]) + 0.5 * float(
        ht_masked_a_metrics["macro_f1_present"]
    )
    internal_score = 0.40 * cv5_comp + 0.40 * gcv5_comp + 0.20 * htm_comp
    return {
        "cv5_comp": float(cv5_comp),
        "gcv5_comp": float(gcv5_comp),
        "htm_comp": float(htm_comp),
        "internal_score": float(internal_score),
    }


def compute_internal_score(
    cv5_metrics: dict[str, Any],
    gcv5_metrics: dict[str, Any],
    ht_masked_a_metrics: dict[str, Any],
) -> float:
    """Compute the exact 3-way internal blind selection score (SPEC.md §2.2)."""
    return compute_internal_score_breakdown(
        cv5_metrics, gcv5_metrics, ht_masked_a_metrics
    )["internal_score"]


def _instantiate(obj: Any) -> Any:
    if isinstance(obj, BaseEstimator):
        return clone(obj)
    if callable(obj):
        return obj()
    return clone(obj)


def _supports_sample_weight(estimator: Any) -> bool:
    try:
        sig = inspect.signature(estimator.fit)
        if "sample_weight" in sig.parameters:
            return True
        for p in sig.parameters.values():
            if p.kind == inspect.Parameter.VAR_KEYWORD:
                return True
        return False
    except (TypeError, ValueError):
        return False


def _fit_and_predict_fold(
    estimator_or_factory: Any,
    feature_engineer: Any | None,
    X_tr_raw: pd.DataFrame,
    Y_tr: pd.DataFrame,
    X_va_raw_list: Sequence[pd.DataFrame],
    fold_seed: int,
    sample_weight_fn: Callable[[pd.DataFrame, pd.DataFrame], np.ndarray] | None = None,
    ht_dropout_fn: Callable[
        [pd.DataFrame, pd.DataFrame, int],
        tuple[pd.DataFrame, pd.DataFrame, np.ndarray | None],
    ]
    | None = None,
) -> list[np.ndarray]:
    X_tr_use = X_tr_raw.copy()
    Y_tr_use = Y_tr.copy()
    sw: np.ndarray | None = None

    if ht_dropout_fn is not None:
        X_tr_use, Y_tr_use, dropout_sw = ht_dropout_fn(X_tr_use, Y_tr_use, fold_seed)
        if dropout_sw is not None:
            sw = np.asarray(dropout_sw, dtype=float)

    if sample_weight_fn is not None:
        comp_sw = np.asarray(sample_weight_fn(X_tr_use, Y_tr_use), dtype=float)
        sw = comp_sw if sw is None else (sw * comp_sw)
        if np.mean(sw) > 0:
            sw = sw / np.mean(sw)

    if feature_engineer is not None:
        fe = _instantiate(feature_engineer)
        X_tr_fe = fe.fit_transform(X_tr_use, Y_tr_use)
        X_va_fe_list = [fe.transform(Xv) for Xv in X_va_raw_list]
    else:
        X_tr_fe = X_tr_use
        X_va_fe_list = list(X_va_raw_list)

    est = _instantiate(estimator_or_factory)
    if sw is not None and _supports_sample_weight(est):
        est.fit(X_tr_fe, Y_tr_use, sample_weight=sw)
    else:
        est.fit(X_tr_fe, Y_tr_use)

    return [extract_positive_probs(est, Xv_fe) for Xv_fe in X_va_fe_list]


def _probs_to_pred(
    Y_prob: np.ndarray,
    threshold: float | np.ndarray,
    predict_from_probs_fn: Callable[[np.ndarray, pd.DataFrame | None], np.ndarray] | None = None,
    X_ref: pd.DataFrame | None = None,
) -> np.ndarray:
    if predict_from_probs_fn is not None:
        return np.asarray(predict_from_probs_fn(Y_prob, X_ref), dtype=int)
    if np.ndim(threshold) == 0:
        return (np.asarray(Y_prob, dtype=float) >= float(threshold)).astype(int)
    return apply_thresholds(Y_prob, np.asarray(threshold, dtype=float))


def evaluate_3way_internal_cv(
    estimator_or_factory: Any,
    X_train: pd.DataFrame | np.ndarray,
    Y_train: pd.DataFrame | np.ndarray,
    feature_engineer: Any | None = None,
    n_splits: int = N_CV_FOLDS,
    seed: int = RANDOM_SEED,
    decimals: int = 2,
    threshold: float | np.ndarray = 0.5,
    reuse_cv5_for_ht_masked: bool = True,
    sample_weight_fn: Callable[[pd.DataFrame, pd.DataFrame], np.ndarray] | None = None,
    ht_dropout_fn: Callable[
        [pd.DataFrame, pd.DataFrame, int],
        tuple[pd.DataFrame, pd.DataFrame, np.ndarray | None],
    ]
    | None = None,
    predict_from_probs_fn: Callable[[np.ndarray, pd.DataFrame | None], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run leak-free 3-way internal CV (Train-CV-5, Train-GroupCV-5, HT-Masked-CV)."""
    X_df = _ensure_raw_df(X_train)
    Y_df = _ensure_target_df(Y_train)
    n_samples, n_targets = Y_df.shape

    cv5_splits = get_train_cv5_splits(X_df, Y_df, n_splits=n_splits, seed=seed)
    gcv5_splits = get_train_groupcv5_splits(
        X_df, Y_df, n_splits=n_splits, decimals=decimals
    )

    oof_prob_cv5 = np.zeros((n_samples, n_targets), dtype=float)
    oof_prob_htm = np.zeros((n_samples, n_targets), dtype=float)
    oof_prob_gcv5 = np.zeros((n_samples, n_targets), dtype=float)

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
            oof_prob_cv5[va_idx] = p_va
            oof_prob_htm[va_idx] = p_va_m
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
            oof_prob_cv5[va_idx] = p_va
            oof_prob_htm[va_idx] = p_va_m

    for fold_idx, (tr_idx, va_idx) in enumerate(gcv5_splits):
        (p_va_g,) = _fit_and_predict_fold(
            estimator_or_factory,
            feature_engineer,
            X_df.iloc[tr_idx],
            Y_df.iloc[tr_idx],
            [X_df.iloc[va_idx]],
            fold_seed=seed + 200 + fold_idx,
            sample_weight_fn=sample_weight_fn,
            ht_dropout_fn=ht_dropout_fn,
        )
        oof_prob_gcv5[va_idx] = p_va_g

    oof_pred_cv5 = _probs_to_pred(
        oof_prob_cv5, threshold, predict_from_probs_fn=predict_from_probs_fn, X_ref=X_df
    )
    oof_pred_gcv5 = _probs_to_pred(
        oof_prob_gcv5, threshold, predict_from_probs_fn=predict_from_probs_fn, X_ref=X_df
    )
    X_df_masked = mask_multicomponent_ht(X_df)
    oof_pred_htm = _probs_to_pred(
        oof_prob_htm,
        threshold,
        predict_from_probs_fn=predict_from_probs_fn,
        X_ref=X_df_masked if isinstance(X_df_masked, pd.DataFrame) else X_df,
    )

    cv5_metrics = evaluate_multilabel(Y_df, oof_pred_cv5, Y_prob=oof_prob_cv5)
    gcv5_metrics = evaluate_multilabel(Y_df, oof_pred_gcv5, Y_prob=oof_prob_gcv5)
    a_mask = get_multicomponent_mask(X_df)

    if int(np.sum(a_mask)) > 0:
        ht_masked_a_metrics = evaluate_multilabel(
            Y_df.iloc[a_mask],
            oof_pred_htm[a_mask],
            Y_prob=oof_prob_htm[a_mask],
        )
    else:
        ht_masked_a_metrics = evaluate_multilabel(Y_df, oof_pred_htm, Y_prob=oof_prob_htm)

    ht_masked_all_metrics = evaluate_multilabel(Y_df, oof_pred_htm, Y_prob=oof_prob_htm)
    breakdown = compute_internal_score_breakdown(
        cv5_metrics, gcv5_metrics, ht_masked_a_metrics
    )

    return {
        "cv5": cv5_metrics,
        "group_cv5": gcv5_metrics,
        "ht_masked_a": ht_masked_a_metrics,
        "ht_masked_all": ht_masked_all_metrics,
        "internal_score": breakdown["internal_score"],
        "score_breakdown": breakdown,
        "oof_prob_cv5": oof_prob_cv5,
        "oof_prob_group_cv5": oof_prob_gcv5,
        "oof_prob_ht_masked": oof_prob_htm,
        "oof_pred_cv5": oof_pred_cv5,
        "oof_pred_group_cv5": oof_pred_gcv5,
        "oof_pred_ht_masked": oof_pred_htm,
        "multicomponent_mask": a_mask,
    }


def run_multiseed_eval(
    estimator_or_factory: Any,
    X_c: pd.DataFrame,
    Y_c: pd.DataFrame,
    X_gen: pd.DataFrame,
    Y_gen: pd.DataFrame,
    feature_engineer: Any | None = None,
    seeds: Sequence[int] = MULTISEED_LIST,
    test_size: float = TEST_SIZE,
    threshold: float | np.ndarray = 0.5,
    tune_thresholds_in_train: bool = False,
    n_cv_splits: int = N_CV_FOLDS,
    sample_weight_fn: Callable[[pd.DataFrame, pd.DataFrame], np.ndarray] | None = None,
    ht_dropout_fn: Callable[
        [pd.DataFrame, pd.DataFrame, int],
        tuple[pd.DataFrame, pd.DataFrame, np.ndarray | None],
    ]
    | None = None,
    predict_from_probs_fn: Callable[[np.ndarray, pd.DataFrame | None], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run MultiSeed-5 blind evaluation strictly refitting inside each seed's 80% split."""
    X_c_df = _ensure_raw_df(X_c)
    Y_c_df = _ensure_target_df(Y_c)
    X_gen_df = _ensure_raw_df(X_gen)
    Y_gen_df = _ensure_target_df(Y_gen)

    per_seed_records: list[dict[str, Any]] = []
    metric_keys = [
        "subset_accuracy",
        "hamming_loss",
        "micro_f1",
        "macro_f1_present",
        "samples_f1",
        "macro_pr_auc_present",
    ]

    for seed in seeds:
        X_tr, X_te, Y_tr, Y_te = get_canonical_split(
            X_c_df, Y_c_df, test_size=test_size, random_state=int(seed)
        )

        active_thresh: float | np.ndarray = threshold
        if tune_thresholds_in_train:
            cv_splits = get_train_cv5_splits(X_tr, Y_tr, n_splits=n_cv_splits, seed=int(seed))
            oof_prob = np.zeros((len(X_tr), Y_tr.shape[1]), dtype=float)
            for fold_idx, (tr_i, va_i) in enumerate(cv_splits):
                (p_va,) = _fit_and_predict_fold(
                    estimator_or_factory,
                    feature_engineer,
                    X_tr.iloc[tr_i],
                    Y_tr.iloc[tr_i],
                    [X_tr.iloc[va_i]],
                    fold_seed=int(seed) + fold_idx,
                    sample_weight_fn=sample_weight_fn,
                    ht_dropout_fn=ht_dropout_fn,
                )
                oof_prob[va_i] = p_va
            active_thresh = tune_per_label_thresholds(Y_tr, oof_prob)

        p_te, p_gen = _fit_and_predict_fold(
            estimator_or_factory,
            feature_engineer,
            X_tr,
            Y_tr,
            [X_te, X_gen_df],
            fold_seed=int(seed),
            sample_weight_fn=sample_weight_fn,
            ht_dropout_fn=ht_dropout_fn,
        )

        y_te_pred = _probs_to_pred(
            p_te, active_thresh, predict_from_probs_fn=predict_from_probs_fn, X_ref=X_te
        )
        y_gen_pred = _probs_to_pred(
            p_gen,
            active_thresh,
            predict_from_probs_fn=predict_from_probs_fn,
            X_ref=X_gen_df,
        )

        m_te = evaluate_multilabel(Y_te, y_te_pred, Y_prob=p_te)
        m_gen = evaluate_multilabel(Y_gen_df, y_gen_pred, Y_prob=p_gen)

        per_seed_records.append(
            {
                "seed": int(seed),
                "test_20pct": m_te,
                "gen_29": m_gen,
                "thresholds": np.asarray(active_thresh, dtype=float).tolist()
                if np.ndim(active_thresh) > 0
                else float(active_thresh),
            }
        )

    summary: dict[str, dict[str, dict[str, float]]] = {"test_20pct": {}, "gen_29": {}}
    ddof = 1 if len(seeds) > 1 else 0
    for split_key in ("test_20pct", "gen_29"):
        for mk in metric_keys:
            vals = np.array(
                [float(rec[split_key][mk]) for rec in per_seed_records], dtype=float
            )
            summary[split_key][mk] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=ddof)),
            }

    return {
        "seeds": [int(s) for s in seeds],
        "per_seed": per_seed_records,
        "summary": summary,
    }

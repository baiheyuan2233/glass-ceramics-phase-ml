"""Direction B V3 Experiment Runner: Dialectical Audit, Regime Isolation, V3 Trees & MultiSeed-5."""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from pathlib import Path
from typing import Any

# Suppress noisy HF symlink warnings and TabPFN telemetry
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")

import numpy as np
import pandas as pd
from sklearn.base import clone

from src.calibration_v3 import (
    RegimeAwareCalibrator,
    evaluate_3way_internal_cv_calibrated,
    get_inner_groupcv_splits,
)
from src.config import MULTI_SEEDS, OUTPUTS_DIR, RANDOM_SEED, TARGET_COLS
from src.data_utils import (
    get_canonical_split,
    load_generalization_dataset,
    load_merged_dataset,
)
from src.direction_b_models import clear_cuda_cache
from src.direction_b_v3 import (
    CalibratedDirectionBEstimator,
    RegimeRoutedDirectionBEstimator,
    build_direction_b_v3_templates,
    build_realmlp_td_v3_multilabel,
    build_tabicl_v3_lp23,
    build_tabicl_v3_multilabel,
    build_tabm_d_v3_multilabel,
    build_tabpfn_v3_multilabel,
    build_tree_v3_estimator,
    make_direction_b_v3_estimator,
    make_v3_feature_engineer,
)
from src.features_v3 import (
    filter_composition_only_descriptors,
    screen_v3_features_joint_cv,
)
from src.metrics import (
    evaluate_multilabel,
    extract_positive_probs,
    metrics_to_summary_row,
    save_json,
)
from src.validation import (
    _fit_and_predict_fold,
    compute_internal_score_breakdown,
    get_multicomponent_mask,
    get_train_cv5_splits,
    get_train_groupcv5_splits,
    mask_multicomponent_ht,
)

DEEP_TABULAR_PRUNE_THRESHOLD: float = 0.8850

R2_ANCHORS: dict[str, float] = {
    "B1_TabPFN_v2": 0.8921747639513135,
    "B2_TabICL_v2_MO": 0.9034793858808736,
    "B2_TabICL_v2_LP23": 0.9087082213933221,
    "B3_RealMLP_TD": 0.8442507125142567,
    "B4_TabM_D": 0.7735336187050849,
    "B5_ExtraTrees_v2": 0.8809079227183979,
    "B6_CatBoost_v2": 0.8861619406854563,
    "B7_LightGBM_v2": 0.8670333931182509,
}


# ---------------------------------------------------------------------------
# Internal 3-way CV & blind split evaluators
# ---------------------------------------------------------------------------


def evaluate_raw_estimator_3way(
    estimator_template: Any,
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Run leak-free 3-way internal CV (Train-CV-5, Train-GroupCV-5, HT-Masked-A354)."""
    cv5_splits = get_train_cv5_splits(X_train, Y_train, n_splits=5, seed=seed)
    gcv5_splits = get_train_groupcv5_splits(X_train, Y_train, n_splits=5, decimals=2)

    n_samples, n_targets = Y_train.shape
    oof_prob_cv5 = np.zeros((n_samples, n_targets), dtype=float)
    oof_pred_cv5 = np.zeros((n_samples, n_targets), dtype=int)
    oof_prob_htm = np.zeros((n_samples, n_targets), dtype=float)
    oof_pred_htm = np.zeros((n_samples, n_targets), dtype=int)
    oof_prob_gcv5 = np.zeros((n_samples, n_targets), dtype=float)
    oof_pred_gcv5 = np.zeros((n_samples, n_targets), dtype=int)

    for tr_idx, va_idx in cv5_splits:
        X_tr = X_train.iloc[tr_idx]
        Y_tr = Y_train.iloc[tr_idx]
        X_va = X_train.iloc[va_idx]
        X_va_masked = mask_multicomponent_ht(X_va)

        est = clone(estimator_template)
        est.fit(X_tr, Y_tr)

        oof_prob_cv5[va_idx] = extract_positive_probs(est, X_va)
        oof_pred_cv5[va_idx] = np.asarray(est.predict(X_va), dtype=int)
        oof_prob_htm[va_idx] = extract_positive_probs(est, X_va_masked)
        oof_pred_htm[va_idx] = np.asarray(est.predict(X_va_masked), dtype=int)
        del est
        clear_cuda_cache()

    for tr_idx, va_idx in gcv5_splits:
        X_tr = X_train.iloc[tr_idx]
        Y_tr = Y_train.iloc[tr_idx]
        X_va = X_train.iloc[va_idx]

        est = clone(estimator_template)
        est.fit(X_tr, Y_tr)

        oof_prob_gcv5[va_idx] = extract_positive_probs(est, X_va)
        oof_pred_gcv5[va_idx] = np.asarray(est.predict(X_va), dtype=int)
        del est
        clear_cuda_cache()

    cv5_metrics = evaluate_multilabel(Y_train, oof_pred_cv5, Y_prob=oof_prob_cv5)
    gcv5_metrics = evaluate_multilabel(Y_train, oof_pred_gcv5, Y_prob=oof_prob_gcv5)

    a_mask = get_multicomponent_mask(X_train)
    htm_a354_metrics = evaluate_multilabel(
        Y_train.iloc[a_mask], oof_pred_htm[a_mask], Y_prob=oof_prob_htm[a_mask]
    )
    htm_600_metrics = evaluate_multilabel(Y_train, oof_pred_htm, Y_prob=oof_prob_htm)
    breakdown = compute_internal_score_breakdown(cv5_metrics, gcv5_metrics, htm_a354_metrics)

    return {
        "train_cv5": cv5_metrics,
        "train_group_cv5": gcv5_metrics,
        "ht_masked_a354": htm_a354_metrics,
        "ht_masked_600": htm_600_metrics,
        "internal_score": breakdown["internal_score"],
        "score_breakdown": breakdown,
        "oof": {
            "oof_prob_cv5": oof_prob_cv5,
            "oof_pred_cv5": oof_pred_cv5,
            "oof_prob_group_cv5": oof_prob_gcv5,
            "oof_pred_group_cv5": oof_pred_gcv5,
            "oof_prob_ht_masked": oof_prob_htm,
            "oof_pred_ht_masked": oof_pred_htm,
        },
    }


def _evaluate_componly_regime_a_oof(
    componly_estimator_template: Any,
    selected_phys: list[str],
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame,
    seed: int = RANDOM_SEED,
) -> np.ndarray:
    """Compute strictly leak-free CV-5 CompOnly OOF on Regime A rows for w_comp ablation."""
    cv5_splits = get_train_cv5_splits(X_train, Y_train, n_splits=5, seed=seed)
    n_samples, n_targets = Y_train.shape
    oof_comp_htm = np.zeros((n_samples, n_targets), dtype=float)
    fe_comp = make_v3_feature_engineer("wt_norm_27_componly", selected_phys, random_state=seed)

    for tr_idx, va_idx in cv5_splits:
        X_tr = X_train.iloc[tr_idx]
        Y_tr = Y_train.iloc[tr_idx]
        X_va = X_train.iloc[va_idx]
        X_va_masked = mask_multicomponent_ht(X_va)

        # Wrap inside RegimeRoutedDirectionBEstimator with w_comp=0, ht_dropout_p=0,
        # using fe_comp on Regime A so Regime A is isolated cleanly without sample_weight
        routed_comp = RegimeRoutedDirectionBEstimator(
            estimator_a=clone(componly_estimator_template),
            estimator_b=None,
            feature_engineer_a=clone(fe_comp),
            feature_engineer_b=clone(fe_comp),
            w_comp=0.0,
            ht_dropout_p=0.0,
            use_sample_weight=False,
            zero_inactive_targets=not hasattr(componly_estimator_template, "lp_estimator"),
            random_state=seed,
        )
        routed_comp.fit(X_tr, Y_tr)
        oof_comp_htm[va_idx] = routed_comp.predict_proba(X_va_masked)
        del routed_comp
        clear_cuda_cache()

    return oof_comp_htm


def _score_componly_blend_w(
    primary_int_res: dict[str, Any],
    oof_comp_htm: np.ndarray,
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame,
    w_comp: float,
    rescue_empty: bool = False,
) -> dict[str, Any]:
    """Evaluate exact 3-way internal score when blending w_comp on Regime_A0 only."""
    w = float(w_comp)
    oof = primary_int_res["oof"]
    if w <= 0.0:
        return {
            "w_comp": 0.0,
            "internal_score": float(primary_int_res["internal_score"]),
            "score_breakdown": dict(primary_int_res["score_breakdown"]),
        }

    a_mask = get_multicomponent_mask(X_train)
    p_htm_blend = oof["oof_prob_ht_masked"].copy()
    p_htm_blend[a_mask] = np.clip(
        (1.0 - w) * p_htm_blend[a_mask] + w * oof_comp_htm[a_mask], 0.0, 1.0
    )
    pred_htm_blend = (p_htm_blend >= 0.5).astype(int)
    if rescue_empty:
        for i in np.where(a_mask)[0]:
            if pred_htm_blend[i].sum() == 0:
                pred_htm_blend[i, int(np.argmax(p_htm_blend[i]))] = 1
    htm_a354_metrics = evaluate_multilabel(
        Y_train.iloc[a_mask], pred_htm_blend[a_mask], Y_prob=p_htm_blend[a_mask]
    )
    breakdown = compute_internal_score_breakdown(
        primary_int_res["train_cv5"],
        primary_int_res["train_group_cv5"],
        htm_a354_metrics,
    )
    return {
        "w_comp": w,
        "internal_score": breakdown["internal_score"],
        "score_breakdown": breakdown,
    }


def _evaluate_calibrator_grid_nested(
    estimator_template: Any,
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame,
    calibrator_configs: list[tuple[str, float | None]],
    n_outer_splits: int = 5,
    n_inner_splits: int = 3,
    seed: int = RANDOM_SEED,
    decimals: int = 2,
) -> list[dict[str, Any]]:
    """Run nested outer+inner CV once and evaluate multiple RegimeAwareCalibrator configs."""
    n_samples, n_targets = Y_train.shape
    cv5_splits = get_train_cv5_splits(X_train, Y_train, n_splits=n_outer_splits, seed=seed)
    gcv5_splits = get_train_groupcv5_splits(
        X_train, Y_train, n_splits=n_outer_splits, decimals=decimals
    )

    oof_prob_cv5_raw = np.zeros((n_samples, n_targets), dtype=float)
    oof_prob_htm_raw = np.zeros((n_samples, n_targets), dtype=float)
    oof_prob_gcv5_raw = np.zeros((n_samples, n_targets), dtype=float)

    cv5_fold_cache: list[tuple[np.ndarray, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(cv5_splits):
        X_tr_raw = X_train.iloc[tr_idx]
        Y_tr_raw = Y_train.iloc[tr_idx]
        X_va_raw = X_train.iloc[va_idx]
        X_va_masked = mask_multicomponent_ht(X_va_raw)

        p_va, p_va_m = _fit_and_predict_fold(
            estimator_template,
            None,
            X_tr_raw,
            Y_tr_raw,
            [X_va_raw, X_va_masked],
            fold_seed=seed + fold_idx,
        )
        oof_prob_cv5_raw[va_idx] = p_va
        oof_prob_htm_raw[va_idx] = p_va_m

        inner_splits = get_train_cv5_splits(
            X_tr_raw,
            Y_tr_raw,
            n_splits=min(int(n_inner_splits), len(X_tr_raw)),
            seed=seed + 1000 + fold_idx,
        )
        inner_oof = np.zeros((len(X_tr_raw), n_targets), dtype=float)
        inner_htm = np.zeros((len(X_tr_raw), n_targets), dtype=float)
        for in_idx, (itr, iva) in enumerate(inner_splits):
            Xi_tr = X_tr_raw.iloc[itr]
            Yi_tr = Y_tr_raw.iloc[itr]
            Xi_va = X_tr_raw.iloc[iva]
            Xi_va_m = mask_multicomponent_ht(Xi_va)
            pi_va, pi_va_m = _fit_and_predict_fold(
                estimator_template,
                None,
                Xi_tr,
                Yi_tr,
                [Xi_va, Xi_va_m],
                fold_seed=seed + 2000 + fold_idx * 10 + in_idx,
            )
            inner_oof[iva] = pi_va
            inner_htm[iva] = pi_va_m
        cv5_fold_cache.append(
            (va_idx, X_tr_raw, Y_tr_raw, X_va_raw, X_va_masked, p_va, p_va_m, inner_oof, inner_htm)
        )

    gcv5_fold_cache: list[tuple[np.ndarray, pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray | None]] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(gcv5_splits):
        X_tr_raw = X_train.iloc[tr_idx]
        Y_tr_raw = Y_train.iloc[tr_idx]
        X_va_raw = X_train.iloc[va_idx]
        (p_va_g,) = _fit_and_predict_fold(
            estimator_template,
            None,
            X_tr_raw,
            Y_tr_raw,
            [X_va_raw],
            fold_seed=seed + 200 + fold_idx,
        )
        oof_prob_gcv5_raw[va_idx] = p_va_g

        inner_g_splits = get_inner_groupcv_splits(
            X_tr_raw, Y_tr_raw, n_splits=n_inner_splits, decimals=decimals
        )
        inner_g_oof: np.ndarray | None = None
        if len(inner_g_splits) >= 2:
            inner_g_oof = np.zeros((len(X_tr_raw), n_targets), dtype=float)
            for in_idx, (itr, iva) in enumerate(inner_g_splits):
                (pi_va,) = _fit_and_predict_fold(
                    estimator_template,
                    None,
                    X_tr_raw.iloc[itr],
                    Y_tr_raw.iloc[itr],
                    [X_tr_raw.iloc[iva]],
                    fold_seed=seed + 3000 + fold_idx * 10 + in_idx,
                )
                inner_g_oof[iva] = pi_va
        gcv5_fold_cache.append((va_idx, X_tr_raw, Y_tr_raw, X_va_raw, p_va_g, inner_g_oof))

    a_mask = get_multicomponent_mask(X_train)
    results: list[dict[str, Any]] = []
    for method, rescue_floor in calibrator_configs:
        cal_tmpl = RegimeAwareCalibrator(
            method=method,  # type: ignore[arg-type]
            reg_lambda=0.05,
            min_support=8,
            rescue_floor=rescue_floor,
        )
        oof_prob_cv5 = np.zeros((n_samples, n_targets), dtype=float)
        oof_prob_htm = np.zeros((n_samples, n_targets), dtype=float)
        oof_prob_gcv5 = np.zeros((n_samples, n_targets), dtype=float)
        oof_pred_cv5 = np.zeros((n_samples, n_targets), dtype=int)
        oof_pred_htm = np.zeros((n_samples, n_targets), dtype=int)
        oof_pred_gcv5 = np.zeros((n_samples, n_targets), dtype=int)

        for va_idx, X_tr_r, Y_tr_r, X_va_r, X_va_m, p_va, p_va_m, in_oof, in_htm in cv5_fold_cache:
            cal = clone(cal_tmpl)
            cal.fit(in_oof, X_tr_r, Y_tr_r, P_htm=in_htm)
            oof_prob_cv5[va_idx] = cal.calibrate_proba(p_va, X_va_r)
            oof_pred_cv5[va_idx] = cal.predict(p_va, X_va_r)
            oof_prob_htm[va_idx] = cal.calibrate_proba(p_va_m, X_va_m)
            oof_pred_htm[va_idx] = cal.predict(p_va_m, X_va_m)

        for va_idx, X_tr_r, Y_tr_r, X_va_r, p_va_g, in_g_oof in gcv5_fold_cache:
            cal_g = clone(cal_tmpl)
            if in_g_oof is not None:
                cal_g.fit(in_g_oof, X_tr_r, Y_tr_r, P_htm=None)
            else:
                cal_g.fit(np.full((len(X_tr_r), n_targets), 0.5), X_tr_r, Y_tr_r, P_htm=None)
            oof_prob_gcv5[va_idx] = cal_g.calibrate_proba(p_va_g, X_va_r)
            oof_pred_gcv5[va_idx] = cal_g.predict(p_va_g, X_va_r)

        cv5_m = evaluate_multilabel(Y_train, oof_pred_cv5, Y_prob=oof_prob_cv5)
        gcv5_m = evaluate_multilabel(Y_train, oof_pred_gcv5, Y_prob=oof_prob_gcv5)
        htm_a_m = evaluate_multilabel(
            Y_train.iloc[a_mask], oof_pred_htm[a_mask], Y_prob=oof_prob_htm[a_mask]
        )
        htm_600_m = evaluate_multilabel(Y_train, oof_pred_htm, Y_prob=oof_prob_htm)
        bd = compute_internal_score_breakdown(cv5_m, gcv5_m, htm_a_m)

        results.append(
            {
                "method": method,
                "rescue_floor": rescue_floor,
                "train_cv5": cv5_m,
                "train_group_cv5": gcv5_m,
                "ht_masked_a354": htm_a_m,
                "ht_masked_600": htm_600_m,
                "internal_score": bd["internal_score"],
                "score_breakdown": bd,
                "oof": {
                    "oof_prob_cv5": oof_prob_cv5,
                    "oof_pred_cv5": oof_pred_cv5,
                    "oof_prob_group_cv5": oof_prob_gcv5,
                    "oof_pred_group_cv5": oof_pred_gcv5,
                    "oof_prob_ht_masked": oof_prob_htm,
                    "oof_pred_ht_masked": oof_pred_htm,
                },
            }
        )
    return results


def evaluate_blind_splits(
    estimator_template: Any,
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame,
    X_test: pd.DataFrame,
    Y_test: pd.DataFrame,
    X_gen: pd.DataFrame,
    Y_gen: pd.DataFrame,
) -> dict[str, Any]:
    """Fit once on Train-600 and evaluate strictly on blind Test-151 and Gen-29."""
    est = clone(estimator_template)
    est.fit(X_train, Y_train)
    test_prob = extract_positive_probs(est, X_test)
    test_pred = np.asarray(est.predict(X_test), dtype=int)
    gen_prob = extract_positive_probs(est, X_gen)
    gen_pred = np.asarray(est.predict(X_gen), dtype=int)
    del est
    clear_cuda_cache()

    return {
        "test_151": evaluate_multilabel(Y_test, test_pred, Y_prob=test_prob),
        "gen_29": evaluate_multilabel(Y_gen, gen_pred, Y_prob=gen_prob),
        "preds": {
            "test_prob": test_prob,
            "test_pred": test_pred,
            "gen_prob": gen_prob,
            "gen_pred": gen_pred,
        },
    }


def save_direction_b_v3_oof_npz(
    name: str,
    internal_res: dict[str, Any],
    blind_res: dict[str, Any],
) -> Path:
    """Save OOF (CV5, GroupCV5, HT-Masked), Test-151, and Gen-29 probabilities."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUTS_DIR / f"v3_direction_b_oof_{name}.npz"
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
# MultiSeed-5 (re-screening v3phys inside each 80% X_tr split)
# ---------------------------------------------------------------------------


def run_multiseed_direction_b_v3(
    active_model_names: list[str],
    best_cfg: dict[str, Any],
    X_raw: pd.DataFrame,
    Y: pd.DataFrame,
    X_gen: pd.DataFrame,
    Y_gen: pd.DataFrame,
    seed42_blind_cache: dict[str, dict[str, Any]] | None = None,
    device: str = "cuda",
) -> pd.DataFrame:
    """Run MultiSeed-5 ([42, 0, 1, 2024, 2025]) strictly re-screening v3phys per seed."""
    rows: list[dict[str, Any]] = []
    for seed in MULTI_SEEDS:
        X_tr, X_te, Y_tr, Y_te = get_canonical_split(X_raw, Y, random_state=int(seed))
        if int(seed) == RANDOM_SEED and seed42_blind_cache and all(
            m in seed42_blind_cache for m in active_model_names
        ):
            seed_models = None
            seed_phys: list[str] = list(best_cfg.get("selected_phys", []))
        else:
            screen_res = screen_v3_features_joint_cv(
                X_tr,
                Y_tr,
                random_state=int(seed),
                n_estimators=100,
                n_jobs=-1,
            )
            seed_phys = list(screen_res["selected_features"])
            seed_models = build_direction_b_v3_templates(
                best_cfg=best_cfg,
                selected_phys=seed_phys,
                device=device,
                random_state=int(seed),
                include_retired=False,
            )
        print(f"  [MultiSeed seed={seed}] v3phys={seed_phys}", flush=True)

        for model_name in active_model_names:
            t0 = time.time()
            if (
                int(seed) == RANDOM_SEED
                and seed42_blind_cache
                and model_name in seed42_blind_cache
            ):
                blind = seed42_blind_cache[model_name]
                m_te = blind["test_151"]
                m_gen = blind["gen_29"]
            else:
                assert seed_models is not None
                est = clone(seed_models[model_name])
                est.fit(X_tr, Y_tr)
                te_prob = extract_positive_probs(est, X_te)
                te_pred = np.asarray(est.predict(X_te), dtype=int)
                ge_prob = extract_positive_probs(est, X_gen)
                ge_pred = np.asarray(est.predict(X_gen), dtype=int)
                del est
                clear_cuda_cache()
                m_te = evaluate_multilabel(Y_te, te_pred, Y_prob=te_prob)
                m_gen = evaluate_multilabel(Y_gen, ge_pred, Y_prob=ge_prob)

            print(
                f"    seed={seed} {model_name:<22s} | Test(acc={m_te['subset_accuracy']:.4f}, "
                f"micro={m_te['micro_f1']:.4f}) Gen(acc={m_gen['subset_accuracy']:.4f}, "
                f"micro={m_gen['micro_f1']:.4f}) [{time.time()-t0:.1f}s]",
                flush=True,
            )
            for split_tag, m in [("test_20pct", m_te), ("gen_29", m_gen)]:
                rows.append(
                    metrics_to_summary_row(model_name, split_tag, m, extra={"seed": str(seed)})
                )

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
# Main V3 Pipeline
# ---------------------------------------------------------------------------


def _refresh_lp23_only(
    X_raw: pd.DataFrame,
    Y: pd.DataFrame,
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame,
    X_test: pd.DataFrame,
    Y_test: pd.DataFrame,
    X_gen: pd.DataFrame,
    Y_gen: pd.DataFrame,
    device: str = "cuda",
) -> None:
    """Re-run ONLY B2_TabICL_v3_LP23 (w_comp selection, 3-way CV, blind eval, MultiSeed-5)."""
    sel_path = OUTPUTS_DIR / "v3_direction_b_selection_log.json"
    best_path = OUTPUTS_DIR / "v3_direction_b_best_config.json"
    res_json_path = OUTPUTS_DIR / "v3_direction_b_results.json"
    res_csv_path = OUTPUTS_DIR / "v3_direction_b_results.csv"
    ms_csv_path = OUTPUTS_DIR / "v3_direction_b_multiseed.csv"

    selection_log = json.loads(sel_path.read_text(encoding="utf-8"))
    best_config = json.loads(best_path.read_text(encoding="utf-8"))
    res_payload = json.loads(res_json_path.read_text(encoding="utf-8"))
    res_df_old = pd.read_csv(res_csv_path, encoding="utf-8")
    ms_df_old = pd.read_csv(ms_csv_path, encoding="utf-8")

    selected_v3phys = list(best_config["selected_phys"])
    lp_grid = [
        r for r in selection_log.get("tabicl_lp23_ablations", []) if r.get("stage") == "grid"
    ]
    if lp_grid:
        best_grid = max(lp_grid, key=lambda r: float(r["internal_score"]))
        best_lp_fe = str(best_grid["fe_mode"])
        best_lp_drop = float(best_grid["ht_dropout_p"])
        best_lp_lam = float(best_grid["lam"])
        best_lp_nest = int(best_grid["n_estimators"])
    else:
        lp_cfg_old = best_config["model_configs"]["B2_TabICL_v3_LP23"]
        best_lp_fe = str(lp_cfg_old["fe_mode"])
        best_lp_drop = float(lp_cfg_old["ht_dropout_p"])
        best_lp_lam = float(lp_cfg_old["lam"])
        best_lp_nest = int(lp_cfg_old["n_estimators"])

    print(
        f"--- [--refresh-lp23] Re-running B2_TabICL_v3_LP23 from w_comp=0.0 baseline "
        f"({best_lp_fe}, drop={best_lp_drop:.2f}, lam={best_lp_lam:.2f}, n={best_lp_nest}) ---",
        flush=True,
    )
    t0 = time.time()
    best_lp_est = build_tabicl_v3_lp23(
        device=device,
        fe_mode=best_lp_fe,
        selected_phys=selected_v3phys,
        ht_dropout_p=best_lp_drop,
        w_comp=0.0,
        lam=best_lp_lam,
        n_estimators=best_lp_nest,
        random_state=RANDOM_SEED,
    )
    best_lp_int = evaluate_raw_estimator_3way(best_lp_est, X_train, Y_train)
    best_lp_s3 = float(best_lp_int["internal_score"])
    print(
        f"  LP23 w_comp=0.00 baseline: int={best_lp_s3:.4f} "
        f"(cv5={best_lp_int['score_breakdown']['cv5_comp']:.4f}, "
        f"gcv5={best_lp_int['score_breakdown']['gcv5_comp']:.4f}, "
        f"htm={best_lp_int['score_breakdown']['htm_comp']:.4f}) [{time.time()-t0:.1f}s]",
        flush=True,
    )

    lp_comp_base = build_tabicl_v3_lp23(
        device=device,
        fe_mode="wt_norm_27_componly",
        selected_phys=selected_v3phys,
        ht_dropout_p=0.0,
        w_comp=0.0,
        lam=best_lp_lam,
        n_estimators=best_lp_nest,
        random_state=RANDOM_SEED,
    ).estimator_a
    lp_comp_oof = _evaluate_componly_regime_a_oof(
        lp_comp_base, selected_v3phys, X_train, Y_train, seed=RANDOM_SEED
    )

    componly_w_logs: list[dict[str, Any]] = []
    best_lp_w = 0.0
    best_lp_w_score = best_lp_s3
    for w_c in (0.0, 0.25, 0.40, 0.55):
        w_res = _score_componly_blend_w(
            best_lp_int, lp_comp_oof, X_train, Y_train, w_c, rescue_empty=True
        )
        componly_w_logs.append({"stage": "componly_w", **w_res})
        print(
            f"  LP23 componly_w probe w={w_c:.2f}: proj_int={w_res['internal_score']:.4f}",
            flush=True,
        )
        if w_res["internal_score"] > best_lp_w_score + 1e-4:
            best_lp_w_score = float(w_res["internal_score"])
            best_lp_w = float(w_c)

    if best_lp_w > 0.0:
        lp_cand_est = build_tabicl_v3_lp23(
            device=device,
            fe_mode=best_lp_fe,
            selected_phys=selected_v3phys,
            ht_dropout_p=best_lp_drop,
            w_comp=best_lp_w,
            lam=best_lp_lam,
            n_estimators=best_lp_nest,
            random_state=RANDOM_SEED,
        )
        lp_cand_int = evaluate_raw_estimator_3way(lp_cand_est, X_train, Y_train)
        cand_score = float(lp_cand_int["internal_score"])
        print(
            f"  LP23 full 3-way check w_comp={best_lp_w:.2f}: int={cand_score:.4f} "
            f"(cv5={lp_cand_int['score_breakdown']['cv5_comp']:.4f}, "
            f"gcv5={lp_cand_int['score_breakdown']['gcv5_comp']:.4f}, "
            f"htm={lp_cand_int['score_breakdown']['htm_comp']:.4f}) vs w=0.0 ({best_lp_s3:.4f})",
            flush=True,
        )
        if cand_score > best_lp_s3 + 1e-12:
            lp_final_est = lp_cand_est
            lp_final_int = lp_cand_int
        else:
            print(
                f"  LP23 w_comp={best_lp_w:.2f} did not strictly beat w_comp=0.0; reverting to w_comp=0.0",
                flush=True,
            )
            best_lp_w = 0.0
            lp_final_est = best_lp_est
            lp_final_int = best_lp_int
    else:
        lp_final_est = best_lp_est
        lp_final_int = best_lp_int

    lp_cfg_new = {
        "fe_mode": best_lp_fe,
        "ht_dropout_p": best_lp_drop,
        "lam": best_lp_lam,
        "n_estimators": best_lp_nest,
        "w_comp": best_lp_w,
    }
    lp_desc_new = (
        f"TabICL v3 LP23 (RegimeRouted, {best_lp_fe}, ht_drop={best_lp_drop:.2f}, "
        f"lam={best_lp_lam:.2f}, n={best_lp_nest}, w_comp={best_lp_w:.2f})"
    )

    selection_log["tabicl_lp23_ablations"] = lp_grid + componly_w_logs
    new_ranking: list[dict[str, Any]] = []
    for rec in selection_log["candidate_internal_ranking"]:
        if rec["model"] == "B2_TabICL_v3_LP23":
            new_ranking.append(
                {
                    "model": "B2_TabICL_v3_LP23",
                    "family": "Foundation-ICL-LP",
                    "description": lp_desc_new,
                    "status": "active",
                    "internal_score": float(lp_final_int["internal_score"]),
                    "score_breakdown": lp_final_int["score_breakdown"],
                }
            )
        else:
            new_ranking.append(rec)
    new_ranking = sorted(new_ranking, key=lambda r: float(r["internal_score"]), reverse=True)
    selection_log["candidate_internal_ranking"] = new_ranking

    best_config["model_configs"]["B2_TabICL_v3_LP23"] = lp_cfg_new
    best_config["internal_ranking"] = new_ranking
    active_ranking = [r for r in new_ranking if r["status"] == "active"]
    winner_rec = active_ranking[0]
    best_config["winning_model"] = winner_rec["model"]
    best_config["winning_internal_score"] = float(winner_rec["internal_score"])
    best_config["score_breakdown"] = dict(winner_rec["score_breakdown"])
    if winner_rec["model"] == "B2_TabICL_v3_LP23":
        best_config["internal_metrics"] = {
            "train_cv5": lp_final_int["train_cv5"],
            "train_group_cv5": lp_final_int["train_group_cv5"],
            "ht_masked_a354": lp_final_int["ht_masked_a354"],
            "ht_masked_600": lp_final_int["ht_masked_600"],
        }

    # Zero-leakage: save selection_log & best_config BEFORE blind eval
    save_json(selection_log, sel_path)
    save_json(best_config, best_path)
    print(
        f"  => Refreshed selection BEFORE blind eval: B2_TabICL_v3_LP23 int={lp_final_int['internal_score']:.4f} "
        f"cfg={lp_cfg_new} | Winner={best_config['winning_model']} ({best_config['winning_internal_score']:.4f})",
        flush=True,
    )

    # Blind evaluation & OOF export for B2_TabICL_v3_LP23
    t_b = time.time()
    blind_res = evaluate_blind_splits(
        lp_final_est, X_train, Y_train, X_test, Y_test, X_gen, Y_gen
    )
    save_direction_b_v3_oof_npz("B2_TabICL_v3_LP23", lp_final_int, blind_res)
    el_b = time.time() - t_b

    all_splits = {
        "train_cv5": lp_final_int["train_cv5"],
        "train_group_cv5": lp_final_int["train_group_cv5"],
        "ht_masked_a354": lp_final_int["ht_masked_a354"],
        "ht_masked_600": lp_final_int["ht_masked_600"],
        "test_151": blind_res["test_151"],
        "gen_29": blind_res["gen_29"],
    }
    lp_rows = [
        metrics_to_summary_row(
            "B2_TabICL_v3_LP23",
            split_name,
            metrics,
            extra={
                "family": "Foundation-ICL-LP",
                "status": "active",
                "internal_score": lp_final_int["internal_score"],
                "cv5_comp": lp_final_int["score_breakdown"]["cv5_comp"],
                "gcv5_comp": lp_final_int["score_breakdown"]["gcv5_comp"],
                "htm_comp": lp_final_int["score_breakdown"]["htm_comp"],
            },
        )
        for split_name, metrics in all_splits.items()
    ]
    lp_json_rec = {
        "model": "B2_TabICL_v3_LP23",
        "family": "Foundation-ICL-LP",
        "status": "active",
        "description": lp_desc_new,
        "internal_score": lp_final_int["internal_score"],
        "score_breakdown": lp_final_int["score_breakdown"],
        "splits": all_splits,
        "elapsed_sec": round(el_b, 2),
    }

    res_df_other = res_df_old[res_df_old["model"] != "B2_TabICL_v3_LP23"]
    rank_order = {r["model"]: idx for idx, r in enumerate(new_ranking)}
    split_order = {
        "train_cv5": 0,
        "train_group_cv5": 1,
        "ht_masked_a354": 2,
        "ht_masked_600": 3,
        "test_151": 4,
        "gen_29": 5,
    }
    res_df_new = pd.concat([res_df_other, pd.DataFrame(lp_rows)], ignore_index=True)
    res_df_new["_mo"] = res_df_new["model"].map(lambda m: rank_order.get(m, 999))
    res_df_new["_so"] = res_df_new["split"].map(lambda s: split_order.get(s, 999))
    res_df_new = res_df_new.sort_values(["_mo", "_so"]).drop(columns=["_mo", "_so"]).reset_index(drop=True)
    res_df_new.to_csv(res_csv_path, index=False, encoding="utf-8")

    models_new = [
        lp_json_rec if rec["model"] == "B2_TabICL_v3_LP23" else rec
        for rec in res_payload["models"]
    ]
    models_new = sorted(models_new, key=lambda rec: rank_order.get(rec["model"], 999))
    save_json({"best_config": best_config, "models": models_new}, res_json_path)

    te = blind_res["test_151"]
    ge = blind_res["gen_29"]
    print(
        f"  [B2_TabICL_v3_LP23 | active] int={lp_final_int['internal_score']:.4f} | "
        f"Test151(acc={te['subset_accuracy']:.4f}, micro={te['micro_f1']:.4f}, macro_p={te['macro_f1_present']:.4f}) | "
        f"Gen29(acc={ge['subset_accuracy']:.4f}, micro={ge['micro_f1']:.4f}, macro_p={ge['macro_f1_present']:.4f}) [{el_b:.1f}s]",
        flush=True,
    )

    # MultiSeed-5 refresh ONLY for B2_TabICL_v3_LP23
    ms_lp_df = run_multiseed_direction_b_v3(
        ["B2_TabICL_v3_LP23"],
        best_config,
        X_raw,
        Y,
        X_gen,
        Y_gen,
        seed42_blind_cache={"B2_TabICL_v3_LP23": blind_res},
        device=device,
    )
    ms_other = ms_df_old[ms_df_old["model"] != "B2_TabICL_v3_LP23"].copy()
    ms_other["seed"] = ms_other["seed"].astype(str)
    ms_lp_df["seed"] = ms_lp_df["seed"].astype(str)
    ms_combined = pd.concat([ms_other, ms_lp_df], ignore_index=True)

    active_order = {m: idx for idx, m in enumerate(best_config["active_models"])}
    seed_order = {str(s): idx for idx, s in enumerate(MULTI_SEEDS)}
    seed_order["mean"] = len(MULTI_SEEDS)
    seed_order["std"] = len(MULTI_SEEDS) + 1
    ms_combined["_is_agg"] = ms_combined["seed"].isin(["mean", "std"]).astype(int)
    ms_combined["_so"] = ms_combined["seed"].map(lambda s: seed_order.get(str(s), 999))
    ms_combined["_mo"] = ms_combined["model"].map(lambda m: active_order.get(m, 999))
    ms_combined["_sp"] = ms_combined["split"].map(lambda s: 0 if s == "test_20pct" else 1)
    ms_combined = (
        ms_combined.sort_values(["_is_agg", "_so", "_mo", "_sp"])
        .drop(columns=["_is_agg", "_so", "_mo", "_sp"])
        .reset_index(drop=True)
    )
    ms_combined.to_csv(ms_csv_path, index=False, encoding="utf-8")

    ms_summary = ms_lp_df[ms_lp_df["seed"].isin(["mean", "std"])]
    for split_tag in ("test_20pct", "gen_29"):
        sub = ms_summary[ms_summary["split"] == split_tag]
        mean_r = sub[sub["seed"] == "mean"].iloc[0]
        std_r = sub[sub["seed"] == "std"].iloc[0]
        print(
            f"  [MultiSeed-5] B2_TabICL_v3_LP23 | {split_tag:<10s} | "
            f"acc={mean_r['subset_accuracy']:.4f}+/-{std_r['subset_accuracy']:.4f}, "
            f"micro={mean_r['micro_f1']:.4f}+/-{std_r['micro_f1']:.4f}, "
            f"macro_p={mean_r['macro_f1_present']:.4f}+/-{std_r['macro_f1_present']:.4f}",
            flush=True,
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Direction B V3 Experiment Runner")
    parser.add_argument(
        "--multiseed-only",
        action="store_true",
        help="Skip Train-600 tuning/eval using saved v3_direction_b_best_config.json & v3_direction_b_results.json",
    )
    parser.add_argument(
        "--refresh-lp23",
        action="store_true",
        help="Re-run ONLY B2_TabICL_v3_LP23 (w_comp selection, 3-way CV, blind eval, MultiSeed-5) and update artifacts",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Torch device ('cuda', 'cpu', or 'auto')",
    )
    args = parser.parse_args(argv)

    warnings.filterwarnings("ignore", category=UserWarning)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    _, X_raw, Y = load_merged_dataset()
    _, X_gen, Y_gen = load_generalization_dataset()
    X_train, X_test, Y_train, Y_test = get_canonical_split(X_raw, Y)

    if args.refresh_lp23:
        _refresh_lp23_only(
            X_raw,
            Y,
            X_train,
            Y_train,
            X_test,
            Y_test,
            X_gen,
            Y_gen,
            device=args.device,
        )
        return

    if args.multiseed_only:
        best_cfg = json.loads(
            (OUTPUTS_DIR / "v3_direction_b_best_config.json").read_text(encoding="utf-8")
        )
        res_json = json.loads(
            (OUTPUTS_DIR / "v3_direction_b_results.json").read_text(encoding="utf-8")
        )
        active_models = list(best_cfg["active_models"])
        blind_results_map = {
            rec["model"]: {
                "test_151": rec["splits"]["test_151"],
                "gen_29": rec["splits"]["gen_29"],
            }
            for rec in res_json["models"]
            if rec["model"] in active_models
        }
        print("\n--- Running Direction B V3 MultiSeed-5 (--multiseed-only) ---", flush=True)
        ms_df = run_multiseed_direction_b_v3(
            active_models,
            best_cfg,
            X_raw,
            Y,
            X_gen,
            Y_gen,
            seed42_blind_cache=blind_results_map,
            device=args.device,
        )
        ms_df.to_csv(OUTPUTS_DIR / "v3_direction_b_multiseed.csv", index=False, encoding="utf-8")
        return

    print(
        f"Direction B V3 start: Train={len(X_train)}, Test={len(X_test)}, Gen={len(X_gen)}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Step 0: Screen v3phys strictly inside Train-600
    # ------------------------------------------------------------------
    t0_screen = time.time()
    screen_res = screen_v3_features_joint_cv(
        X_train,
        Y_train,
        random_state=RANDOM_SEED,
        n_estimators=100,
        n_jobs=-1,
    )
    selected_v3phys = list(screen_res["selected_features"])
    selected_componly_phys = filter_composition_only_descriptors(selected_v3phys)
    print(
        f"[0/5] Screened v3phys ({len(selected_v3phys)} features, "
        f"joint={screen_res['base_score']:.4f}->{screen_res['best_score']:.4f}, "
        f"{time.time()-t0_screen:.1f}s): {selected_v3phys}",
        flush=True,
    )

    selection_log: dict[str, Any] = {
        "selected_v3phys_from_train600": selected_v3phys,
        "selected_componly_v3phys": selected_componly_phys,
        "v3phys_screening_base_score": float(screen_res["base_score"]),
        "v3phys_screening_best_score": float(screen_res["best_score"]),
        "v3phys_screening_history": screen_res["history"],
        "deep_tabular_reaudit": [],
        "tree_gbdt_ablations": [],
        "tree_calibration_ablations": [],
        "tabpfn_ablations": [],
        "tabicl_mo_ablations": [],
        "tabicl_lp23_ablations": [],
        "candidate_internal_ranking": [],
        "active_models": [],
        "retired_models": [],
    }

    internal_results_map: dict[str, dict[str, Any]] = {}
    templates_map: dict[str, Any] = {}
    model_configs: dict[str, dict[str, Any]] = {}
    model_meta: dict[str, tuple[str, str, str]] = {}  # name -> (family, desc, status)

    # ------------------------------------------------------------------
    # Step 1: Dialectical Re-Audit of B3_RealMLP_TD_v3 & B4_TabM_D_v3
    # ------------------------------------------------------------------
    print("\n--- [1/5] Dialectical Re-Audit of Stabilized B3_RealMLP_TD & B4_TabM_D ---", flush=True)
    deep_specs = [
        (
            "B3_RealMLP_TD_v3",
            "B3_RealMLP_TD",
            "DeepTabular",
            "RealMLP-TD V3 (RegimeRouted + Quantile/Std + n_bag=3 + RareClassGuard, ht_drop=0.15)",
            build_realmlp_td_v3_multilabel(
                device=args.device,
                fe_mode="wt_norm_31_v3phys",
                selected_phys=selected_v3phys,
                ht_dropout_p=0.15,
                n_bag=3,
                subsample_frac=0.85,
                min_samples_for_val=5,
                n_epochs=64,
                random_state=RANDOM_SEED,
            ),
            {"fe_mode": "wt_norm_31_v3phys", "ht_dropout_p": 0.15, "n_bag": 3, "n_epochs": 64},
        ),
        (
            "B4_TabM_D_v3",
            "B4_TabM_D",
            "DeepTabular",
            "TabM-D V3 (RegimeRouted + Quantile/Std + n_bag=3 + RareClassGuard, ht_drop=0.15)",
            build_tabm_d_v3_multilabel(
                device=args.device,
                fe_mode="wt_norm_31_v3phys",
                selected_phys=selected_v3phys,
                ht_dropout_p=0.15,
                n_bag=3,
                subsample_frac=0.85,
                min_samples_for_val=5,
                n_epochs=128,
                random_state=RANDOM_SEED,
            ),
            {"fe_mode": "wt_norm_31_v3phys", "ht_dropout_p": 0.15, "n_bag": 3, "n_epochs": 128},
        ),
    ]

    retired_models: list[str] = []
    active_models: list[str] = []

    for name, r2_name, family, desc, est_tmpl, cfg_d in deep_specs:
        t0 = time.time()
        res = evaluate_raw_estimator_3way(est_tmpl, X_train, Y_train)
        elapsed = time.time() - t0
        r2_base = R2_ANCHORS[r2_name]
        delta_r2 = float(res["internal_score"] - r2_base)
        retained = bool(res["internal_score"] >= DEEP_TABULAR_PRUNE_THRESHOLD)
        status = "active" if retained else "retired"

        rationale = (
            f"Stabilized via RegimeRoutedDirectionBEstimator + Quantile/StandardScaler + outer "
            f"stratified bagging (n_bag=3, n_cv=1, min_samples_for_val=5). Internal score "
            f"{res['internal_score']:.4f} (R2={r2_base:.4f}, delta={delta_r2:+.4f}) is "
            f"{'>=' if retained else '<'} SPEC.md §3.3.1 threshold {DEEP_TABULAR_PRUNE_THRESHOLD:.4f}; "
            f"{'retained' if retained else 'dialectically retired from active V3 & stacking pool'}."
        )
        selection_log["deep_tabular_reaudit"].append(
            {
                "model": name,
                "r2_anchor": r2_name,
                "r2_internal_score": r2_base,
                "v3_internal_score": float(res["internal_score"]),
                "delta_vs_r2": delta_r2,
                "prune_threshold": DEEP_TABULAR_PRUNE_THRESHOLD,
                "retained": retained,
                "status": status,
                "score_breakdown": res["score_breakdown"],
                "rationale": rationale,
                "elapsed_sec": round(elapsed, 2),
            }
        )
        print(
            f"  [{name:<18s}] int={res['internal_score']:.4f} (R2={r2_base:.4f}, "
            f"delta={delta_r2:+.4f}) -> {status.upper()} [{elapsed:.1f}s]",
            flush=True,
        )

        internal_results_map[name] = res
        templates_map[name] = est_tmpl
        model_configs[name] = cfg_d
        model_meta[name] = (family, desc, status)
        if retained:
            active_models.append(name)
        else:
            retired_models.append(name)

    # ------------------------------------------------------------------
    # Step 2: Tree & GBDT V3 Upgrades (ExtraTrees, CatBoost, LightGBM, XGBoost)
    # ------------------------------------------------------------------
    print("\n--- [2/5] Tree & GBDT V3 Upgrades + Calibrated Check ---", flush=True)
    tree_specs: list[tuple[str, str, str]] = [
        ("B5_ExtraTrees_v3", "extratrees", "Regularized-Tree"),
        ("B6_CatBoost_v3", "catboost", "GBDT"),
        ("B7_LightGBM_v3", "lightgbm", "GBDT"),
        ("B8_XGBoost_v3", "xgboost", "GBDT"),
    ]

    for model_name, tree_kind, family in tree_specs:
        best_tree_score = -1.0
        best_tree_cfg: dict[str, Any] = {}
        best_tree_int: dict[str, Any] | None = None

        for p_drop in (0.15, 0.20):
            for comp_alpha in (0.25, 0.50):
                t0 = time.time()
                # Fit with w_comp=0.50 so componly_branch_ is trained alongside primary_estimator_,
                # then evaluate w_comp grid {0.0, 0.25, 0.40, 0.55, 0.70} cleanly on CV-5/HTM OOF
                est_probe = build_tree_v3_estimator(
                    tree_kind=tree_kind,  # type: ignore[arg-type]
                    fe_mode="wt_norm_31_v3phys",
                    selected_phys=selected_v3phys,
                    p_drop=p_drop,
                    copy_weight=0.50,
                    comp_weight_alpha=comp_alpha,
                    w_comp=0.50,
                    random_state=RANDOM_SEED,
                )
                # Run 3-way CV recording primary and componly OOFs directly
                cv5_splits = get_train_cv5_splits(X_train, Y_train, n_splits=5, seed=RANDOM_SEED)
                gcv5_splits = get_train_groupcv5_splits(
                    X_train, Y_train, n_splits=5, decimals=2
                )
                n_s, n_t = Y_train.shape
                p_cv5 = np.zeros((n_s, n_t), dtype=float)
                p_htm_prim = np.zeros((n_s, n_t), dtype=float)
                p_htm_comp = np.zeros((n_s, n_t), dtype=float)
                p_gcv5 = np.zeros((n_s, n_t), dtype=float)

                for tr_idx, va_idx in cv5_splits:
                    est_f = clone(est_probe)
                    est_f.fit(X_train.iloc[tr_idx], Y_train.iloc[tr_idx])
                    p_cv5[va_idx], _ = est_f.predict_primary_and_componly_proba(X_train.iloc[va_idx])
                    p_m_prim, p_m_comp = est_f.predict_primary_and_componly_proba(
                        mask_multicomponent_ht(X_train.iloc[va_idx])
                    )
                    p_htm_prim[va_idx] = p_m_prim
                    if p_m_comp is not None:
                        p_htm_comp[va_idx] = p_m_comp

                for tr_idx, va_idx in gcv5_splits:
                    est_g = clone(est_probe)
                    est_g.fit(X_train.iloc[tr_idx], Y_train.iloc[tr_idx])
                    p_gcv5[va_idx], _ = est_g.predict_primary_and_componly_proba(X_train.iloc[va_idx])

                cv5_m = evaluate_multilabel(Y_train, (p_cv5 >= 0.5).astype(int), Y_prob=p_cv5)
                gcv5_m = evaluate_multilabel(Y_train, (p_gcv5 >= 0.5).astype(int), Y_prob=p_gcv5)
                a_mask = get_multicomponent_mask(X_train)

                for w_comp in (0.0, 0.25, 0.40, 0.55, 0.70):
                    p_htm_w = p_htm_prim.copy()
                    if w_comp > 0.0:
                        p_htm_w[a_mask] = np.clip(
                            (1.0 - w_comp) * p_htm_prim[a_mask] + w_comp * p_htm_comp[a_mask],
                            0.0,
                            1.0,
                        )
                    htm_a_m = evaluate_multilabel(
                        Y_train.iloc[a_mask],
                        (p_htm_w[a_mask] >= 0.5).astype(int),
                        Y_prob=p_htm_w[a_mask],
                    )
                    bd = compute_internal_score_breakdown(cv5_m, gcv5_m, htm_a_m)
                    selection_log["tree_gbdt_ablations"].append(
                        {
                            "model": model_name,
                            "p_drop": p_drop,
                            "comp_weight_alpha": comp_alpha,
                            "w_comp": w_comp,
                            "internal_score": bd["internal_score"],
                            "score_breakdown": bd,
                        }
                    )
                    if bd["internal_score"] > best_tree_score:
                        best_tree_score = bd["internal_score"]
                        best_tree_cfg = {
                            "fe_mode": "wt_norm_31_v3phys",
                            "p_drop": p_drop,
                            "copy_weight": 0.50,
                            "comp_weight_alpha": comp_alpha,
                            "w_comp": w_comp,
                        }
                print(
                    f"  {model_name:<18s} drop={p_drop:.2f} alpha={comp_alpha:.2f} "
                    f"best_so_far={best_tree_score:.4f} [{time.time()-t0:.1f}s]",
                    flush=True,
                )

        final_tree_est = build_tree_v3_estimator(
            tree_kind=tree_kind,  # type: ignore[arg-type]
            fe_mode=best_tree_cfg["fe_mode"],
            selected_phys=selected_v3phys,
            p_drop=best_tree_cfg["p_drop"],
            copy_weight=best_tree_cfg["copy_weight"],
            comp_weight_alpha=best_tree_cfg["comp_weight_alpha"],
            w_comp=best_tree_cfg["w_comp"],
            random_state=RANDOM_SEED,
        )
        best_tree_int = evaluate_raw_estimator_3way(final_tree_est, X_train, Y_train)
        desc = (
            f"{tree_kind.upper()} V3 (RegimeRouted + v3phys, drop={best_tree_cfg['p_drop']:.2f}, "
            f"alpha={best_tree_cfg['comp_weight_alpha']:.2f}, w_comp={best_tree_cfg['w_comp']:.2f})"
        )
        internal_results_map[model_name] = best_tree_int
        templates_map[model_name] = final_tree_est
        model_configs[model_name] = best_tree_cfg
        model_meta[model_name] = (family, desc, "active")
        active_models.append(model_name)
        print(
            f"  => Selected {model_name}: int={best_tree_int['internal_score']:.4f} "
            f"(cv5={best_tree_int['score_breakdown']['cv5_comp']:.4f}, "
            f"gcv5={best_tree_int['score_breakdown']['gcv5_comp']:.4f}, "
            f"htm={best_tree_int['score_breakdown']['htm_comp']:.4f}) cfg={best_tree_cfg}",
            flush=True,
        )

    # Calibrated Fast Tree Check on B5_ExtraTrees_v3 & B6_CatBoost_v3 (nested n_inner=3)
    for base_name in ("B5_ExtraTrees_v3", "B6_CatBoost_v3"):
        base_int_score = float(internal_results_map[base_name]["internal_score"])
        base_tmpl = templates_map[base_name]
        best_cal_score = -1.0
        best_cal_cfg: dict[str, Any] | None = None
        best_cal_res: dict[str, Any] | None = None

        t0_cal = time.time()
        cal_trials = _evaluate_calibrator_grid_nested(
            base_tmpl,
            X_train,
            Y_train,
            calibrator_configs=[
                ("regime_threshold", None),
                ("regime_threshold", 0.35),
                ("logit_bias_shrink", 0.35),
            ],
            n_outer_splits=5,
            n_inner_splits=3,
            seed=RANDOM_SEED,
        )
        cal_elapsed = time.time() - t0_cal
        for cal_res in cal_trials:
            method = cal_res["method"]
            rescue_floor = cal_res["rescue_floor"]
            accepted = bool(cal_res["internal_score"] > base_int_score + 1e-4)
            selection_log["tree_calibration_ablations"].append(
                {
                    "base_model": base_name,
                    "method": method,
                    "rescue_floor": rescue_floor,
                    "base_internal_score": base_int_score,
                    "calibrated_internal_score": float(cal_res["internal_score"]),
                    "delta": float(cal_res["internal_score"] - base_int_score),
                    "score_breakdown": cal_res["score_breakdown"],
                    "accepted": accepted,
                    "elapsed_sec": round(cal_elapsed, 2),
                }
            )
            print(
                f"  [CalCheck] {base_name} ({method}, rescue={rescue_floor}) "
                f"int={cal_res['internal_score']:.4f} vs base={base_int_score:.4f} "
                f"({'GAIN' if accepted else 'NO GAIN'}) [{cal_elapsed:.1f}s]",
                flush=True,
            )
            if accepted and cal_res["internal_score"] > best_cal_score:
                best_cal_score = float(cal_res["internal_score"])
                best_cal_cfg = {
                    "method": method,
                    "reg_lambda": 0.05,
                    "min_support": 8,
                    "rescue_floor": rescue_floor,
                }
                best_cal_res = cal_res

        if best_cal_cfg is not None and best_cal_res is not None:
            cal_name = f"{base_name}_Cal"
            cal_est_tmpl = CalibratedDirectionBEstimator(
                base_estimator=clone(base_tmpl),
                calibrator_template=RegimeAwareCalibrator(**best_cal_cfg),
                n_inner_splits=3,
                random_state=RANDOM_SEED,
            )
            # Store compatible dict structure
            internal_results_map[cal_name] = best_cal_res
            templates_map[cal_name] = cal_est_tmpl
            cfg_copy = dict(model_configs[base_name])
            cfg_copy["calibrator_cfg"] = best_cal_cfg
            cfg_copy["n_inner_splits"] = 3
            model_configs[cal_name] = cfg_copy
            fam_base = model_meta[base_name][0]
            model_meta[cal_name] = (
                f"{fam_base}-Cal",
                f"{base_name} + nested RegimeAwareCalibrator({best_cal_cfg['method']}, rescue={best_cal_cfg['rescue_floor']})",
                "active",
            )
            active_models.append(cal_name)

    # ------------------------------------------------------------------
    # Step 3: Foundation / ICL V3 Upgrades (TabPFN, TabICL_MO, TabICL_LP23)
    # ------------------------------------------------------------------
    print("\n--- [3/5] Foundation / ICL V3 Regime-Isolated Ablations ---", flush=True)

    # 3A. B1_TabPFN_v3 (n_estimators=4 proxy for ablation, then n_estimators="auto")
    best_pfn_score = -1.0
    best_pfn_cfg: dict[str, Any] = {"fe_mode": "wt_norm_31_v3phys", "ht_dropout_p": 0.15, "w_comp": 0.0}
    best_pfn_proxy_int: dict[str, Any] | None = None

    for fe_mode in ("wt_norm_31_v3phys", "wt_norm_31_minphys_r2"):
        for p_drop in (0.10, 0.15, 0.20):
            t0 = time.time()
            est = build_tabpfn_v3_multilabel(
                device=args.device,
                fe_mode=fe_mode,
                selected_phys=selected_v3phys,
                ht_dropout_p=p_drop,
                w_comp=0.0,
                n_estimators=4,
                random_state=RANDOM_SEED,
            )
            res = evaluate_raw_estimator_3way(est, X_train, Y_train)
            elapsed = time.time() - t0
            selection_log["tabpfn_ablations"].append(
                {
                    "stage": "fe_x_htdrop",
                    "fe_mode": fe_mode,
                    "ht_dropout_p": p_drop,
                    "w_comp": 0.0,
                    "n_estimators": 4,
                    "internal_score": res["internal_score"],
                    "score_breakdown": res["score_breakdown"],
                    "elapsed_sec": round(elapsed, 2),
                }
            )
            print(
                f"  TabPFN_v3[{fe_mode}, drop={p_drop:.2f}] int={res['internal_score']:.4f} "
                f"(cv5={res['score_breakdown']['cv5_comp']:.4f}, "
                f"gcv5={res['score_breakdown']['gcv5_comp']:.4f}, "
                f"htm={res['score_breakdown']['htm_comp']:.4f}) [{elapsed:.1f}s]",
                flush=True,
            )
            if res["internal_score"] > best_pfn_score:
                best_pfn_score = res["internal_score"]
                best_pfn_cfg = {"fe_mode": fe_mode, "ht_dropout_p": p_drop, "w_comp": 0.0}
                best_pfn_proxy_int = res

    # CompOnly auxiliary check for TabPFN_v3 on Regime_A0
    assert best_pfn_proxy_int is not None
    pfn_comp_base = build_tabpfn_v3_multilabel(
        device=args.device,
        fe_mode="wt_norm_27_componly",
        selected_phys=selected_v3phys,
        ht_dropout_p=0.0,
        w_comp=0.0,
        n_estimators=4,
        random_state=RANDOM_SEED,
    ).estimator_a
    pfn_comp_oof = _evaluate_componly_regime_a_oof(
        pfn_comp_base, selected_v3phys, X_train, Y_train, seed=RANDOM_SEED
    )
    best_pfn_w = 0.0
    best_pfn_w_score = float(best_pfn_proxy_int["internal_score"])
    for w_c in (0.0, 0.25, 0.40, 0.55):
        w_res = _score_componly_blend_w(best_pfn_proxy_int, pfn_comp_oof, X_train, Y_train, w_c)
        selection_log["tabpfn_ablations"].append({"stage": "componly_w", **w_res})
        if w_res["internal_score"] > best_pfn_w_score + 1e-4:
            best_pfn_w_score = w_res["internal_score"]
            best_pfn_w = w_c
    best_pfn_cfg["w_comp"] = best_pfn_w

    t0 = time.time()
    pfn_final_est = build_tabpfn_v3_multilabel(
        device=args.device,
        fe_mode=best_pfn_cfg["fe_mode"],
        selected_phys=selected_v3phys,
        ht_dropout_p=best_pfn_cfg["ht_dropout_p"],
        w_comp=best_pfn_cfg["w_comp"],
        n_estimators="auto",
        random_state=RANDOM_SEED,
    )
    pfn_final_int = evaluate_raw_estimator_3way(pfn_final_est, X_train, Y_train)
    internal_results_map["B1_TabPFN_v3"] = pfn_final_int
    templates_map["B1_TabPFN_v3"] = pfn_final_est
    model_configs["B1_TabPFN_v3"] = {**best_pfn_cfg, "n_estimators": "auto"}
    model_meta["B1_TabPFN_v3"] = (
        "Foundation-ICL",
        f"TabPFN v3 (RegimeRouted, {best_pfn_cfg['fe_mode']}, ht_drop={best_pfn_cfg['ht_dropout_p']:.2f}, w_comp={best_pfn_cfg['w_comp']:.2f}, n_est=auto)",
        "active",
    )
    active_models.append("B1_TabPFN_v3")
    print(
        f"  => Selected B1_TabPFN_v3: int={pfn_final_int['internal_score']:.4f} "
        f"cfg={model_configs['B1_TabPFN_v3']} [{time.time()-t0:.1f}s]",
        flush=True,
    )

    # 3B. B2_TabICL_v3_MO
    best_icl_mo_score = -1.0
    best_icl_mo_cfg: dict[str, Any] = {"fe_mode": "wt_norm_31_v3phys", "ht_dropout_p": 0.15, "w_comp": 0.0}
    best_icl_mo_int: dict[str, Any] | None = None
    best_icl_mo_est: Any = None

    for fe_mode in ("wt_norm_31_v3phys", "wt_norm_31_minphys_r2"):
        for p_drop in (0.10, 0.15, 0.20):
            t0 = time.time()
            est = build_tabicl_v3_multilabel(
                device=args.device,
                fe_mode=fe_mode,
                selected_phys=selected_v3phys,
                ht_dropout_p=p_drop,
                w_comp=0.0,
                n_estimators=8,
                kv_cache=True,
                random_state=RANDOM_SEED,
            )
            res = evaluate_raw_estimator_3way(est, X_train, Y_train)
            elapsed = time.time() - t0
            selection_log["tabicl_mo_ablations"].append(
                {
                    "stage": "fe_x_htdrop",
                    "fe_mode": fe_mode,
                    "ht_dropout_p": p_drop,
                    "w_comp": 0.0,
                    "n_estimators": 8,
                    "internal_score": res["internal_score"],
                    "score_breakdown": res["score_breakdown"],
                    "elapsed_sec": round(elapsed, 2),
                }
            )
            print(
                f"  TabICL_MO_v3[{fe_mode}, drop={p_drop:.2f}] int={res['internal_score']:.4f} "
                f"(cv5={res['score_breakdown']['cv5_comp']:.4f}, "
                f"gcv5={res['score_breakdown']['gcv5_comp']:.4f}, "
                f"htm={res['score_breakdown']['htm_comp']:.4f}) [{elapsed:.1f}s]",
                flush=True,
            )
            if res["internal_score"] > best_icl_mo_score:
                best_icl_mo_score = res["internal_score"]
                best_icl_mo_cfg = {"fe_mode": fe_mode, "ht_dropout_p": p_drop, "w_comp": 0.0}
                best_icl_mo_int = res
                best_icl_mo_est = est

    assert best_icl_mo_int is not None
    icl_mo_comp_base = build_tabicl_v3_multilabel(
        device=args.device,
        fe_mode="wt_norm_27_componly",
        selected_phys=selected_v3phys,
        ht_dropout_p=0.0,
        w_comp=0.0,
        n_estimators=8,
        kv_cache=True,
        random_state=RANDOM_SEED,
    ).estimator_a
    icl_mo_comp_oof = _evaluate_componly_regime_a_oof(
        icl_mo_comp_base, selected_v3phys, X_train, Y_train, seed=RANDOM_SEED
    )
    best_icl_mo_w = 0.0
    best_icl_mo_w_score = float(best_icl_mo_int["internal_score"])
    for w_c in (0.0, 0.25, 0.40, 0.55):
        w_res = _score_componly_blend_w(best_icl_mo_int, icl_mo_comp_oof, X_train, Y_train, w_c)
        selection_log["tabicl_mo_ablations"].append({"stage": "componly_w", **w_res})
        if w_res["internal_score"] > best_icl_mo_w_score + 1e-4:
            best_icl_mo_w_score = w_res["internal_score"]
            best_icl_mo_w = w_c
    best_icl_mo_cfg["w_comp"] = best_icl_mo_w

    if best_icl_mo_w > 0.0:
        icl_mo_final_est = build_tabicl_v3_multilabel(
            device=args.device,
            fe_mode=best_icl_mo_cfg["fe_mode"],
            selected_phys=selected_v3phys,
            ht_dropout_p=best_icl_mo_cfg["ht_dropout_p"],
            w_comp=best_icl_mo_cfg["w_comp"],
            n_estimators=8,
            kv_cache=True,
            random_state=RANDOM_SEED,
        )
        icl_mo_final_int = evaluate_raw_estimator_3way(icl_mo_final_est, X_train, Y_train)
    else:
        icl_mo_final_est = best_icl_mo_est
        icl_mo_final_int = best_icl_mo_int

    internal_results_map["B2_TabICL_v3_MO"] = icl_mo_final_int
    templates_map["B2_TabICL_v3_MO"] = icl_mo_final_est
    model_configs["B2_TabICL_v3_MO"] = {**best_icl_mo_cfg, "n_estimators": 8, "kv_cache": True}
    model_meta["B2_TabICL_v3_MO"] = (
        "Foundation-ICL",
        f"TabICL v3 MO (RegimeRouted, {best_icl_mo_cfg['fe_mode']}, ht_drop={best_icl_mo_cfg['ht_dropout_p']:.2f}, w_comp={best_icl_mo_cfg['w_comp']:.2f})",
        "active",
    )
    active_models.append("B2_TabICL_v3_MO")
    print(
        f"  => Selected B2_TabICL_v3_MO: int={icl_mo_final_int['internal_score']:.4f} "
        f"cfg={model_configs['B2_TabICL_v3_MO']}",
        flush=True,
    )

    # 3C. B2_TabICL_v3_LP23 (Staged coordinate search: fe_mode x ht_dropout -> lam -> n_estimators -> w_comp)
    lp_cache: dict[tuple[str, float, float, int], tuple[Any, dict[str, Any]]] = {}

    def _run_lp(fe_mode: str, p_drop: float, lam: float, n_est: int) -> tuple[Any, dict[str, Any]]:
        key = (fe_mode, float(p_drop), float(lam), int(n_est))
        if key in lp_cache:
            return lp_cache[key]
        t0 = time.time()
        est = build_tabicl_v3_lp23(
            device=args.device,
            fe_mode=fe_mode,
            selected_phys=selected_v3phys,
            ht_dropout_p=p_drop,
            w_comp=0.0,
            lam=lam,
            n_estimators=n_est,
            random_state=RANDOM_SEED,
        )
        res = evaluate_raw_estimator_3way(est, X_train, Y_train)
        elapsed = time.time() - t0
        lp_cache[key] = (est, res)
        selection_log["tabicl_lp23_ablations"].append(
            {
                "stage": "grid",
                "fe_mode": fe_mode,
                "ht_dropout_p": float(p_drop),
                "lam": float(lam),
                "n_estimators": int(n_est),
                "w_comp": 0.0,
                "internal_score": res["internal_score"],
                "score_breakdown": res["score_breakdown"],
                "elapsed_sec": round(elapsed, 2),
            }
        )
        print(
            f"  TabICL_LP23_v3[{fe_mode}, drop={p_drop:.2f}, lam={lam:.2f}, n={n_est}] "
            f"int={res['internal_score']:.4f} (cv5={res['score_breakdown']['cv5_comp']:.4f}, "
            f"gcv5={res['score_breakdown']['gcv5_comp']:.4f}, "
            f"htm={res['score_breakdown']['htm_comp']:.4f}) [{elapsed:.1f}s]",
            flush=True,
        )
        return est, res

    # Stage 1: fe_mode x ht_dropout_p at (lam=0.65, n_estimators=8)
    best_lp_fe = "wt_norm_31_v3phys"
    best_lp_drop = 0.15
    best_lp_s1 = -1.0
    for fe_mode in ("wt_norm_31_v3phys", "wt_norm_31_minphys_r2"):
        for p_drop in (0.15, 0.20):
            _, r = _run_lp(fe_mode, p_drop, 0.65, 8)
            if r["internal_score"] > best_lp_s1:
                best_lp_s1 = r["internal_score"]
                best_lp_fe = fe_mode
                best_lp_drop = p_drop

    # Stage 2: lam in {0.50, 0.65, 0.75}
    best_lp_lam = 0.65
    best_lp_s2 = best_lp_s1
    for lam in (0.50, 0.65, 0.75):
        _, r = _run_lp(best_lp_fe, best_lp_drop, lam, 8)
        if r["internal_score"] > best_lp_s2:
            best_lp_s2 = r["internal_score"]
            best_lp_lam = lam

    # Stage 3: n_estimators in {8, 16}
    best_lp_nest = 8
    best_lp_est, best_lp_int = _run_lp(best_lp_fe, best_lp_drop, best_lp_lam, 8)
    best_lp_s3 = float(best_lp_int["internal_score"])
    est_16, res_16 = _run_lp(best_lp_fe, best_lp_drop, best_lp_lam, 16)
    if res_16["internal_score"] > best_lp_s3 + 1e-4:
        best_lp_nest = 16
        best_lp_est = est_16
        best_lp_int = res_16
        best_lp_s3 = float(res_16["internal_score"])

    # Stage 4: CompOnly blend on Regime_A0
    lp_comp_base = build_tabicl_v3_lp23(
        device=args.device,
        fe_mode="wt_norm_27_componly",
        selected_phys=selected_v3phys,
        ht_dropout_p=0.0,
        w_comp=0.0,
        lam=best_lp_lam,
        n_estimators=best_lp_nest,
        random_state=RANDOM_SEED,
    ).estimator_a
    lp_comp_oof = _evaluate_componly_regime_a_oof(
        lp_comp_base, selected_v3phys, X_train, Y_train, seed=RANDOM_SEED
    )
    best_lp_w = 0.0
    best_lp_w_score = best_lp_s3
    for w_c in (0.0, 0.25, 0.40, 0.55):
        w_res = _score_componly_blend_w(
            best_lp_int, lp_comp_oof, X_train, Y_train, w_c, rescue_empty=True
        )
        selection_log["tabicl_lp23_ablations"].append({"stage": "componly_w", **w_res})
        if w_res["internal_score"] > best_lp_w_score + 1e-4:
            best_lp_w_score = w_res["internal_score"]
            best_lp_w = w_c

    if best_lp_w > 0.0:
        lp_cand_est = build_tabicl_v3_lp23(
            device=args.device,
            fe_mode=best_lp_fe,
            selected_phys=selected_v3phys,
            ht_dropout_p=best_lp_drop,
            w_comp=best_lp_w,
            lam=best_lp_lam,
            n_estimators=best_lp_nest,
            random_state=RANDOM_SEED,
        )
        lp_cand_int = evaluate_raw_estimator_3way(lp_cand_est, X_train, Y_train)
        if float(lp_cand_int["internal_score"]) > best_lp_s3 + 1e-12:
            lp_final_est = lp_cand_est
            lp_final_int = lp_cand_int
        else:
            best_lp_w = 0.0
            lp_final_est = best_lp_est
            lp_final_int = best_lp_int
    else:
        lp_final_est = best_lp_est
        lp_final_int = best_lp_int

    internal_results_map["B2_TabICL_v3_LP23"] = lp_final_int
    templates_map["B2_TabICL_v3_LP23"] = lp_final_est
    model_configs["B2_TabICL_v3_LP23"] = {
        "fe_mode": best_lp_fe,
        "ht_dropout_p": best_lp_drop,
        "lam": best_lp_lam,
        "n_estimators": best_lp_nest,
        "w_comp": best_lp_w,
    }
    model_meta["B2_TabICL_v3_LP23"] = (
        "Foundation-ICL-LP",
        f"TabICL v3 LP23 (RegimeRouted, {best_lp_fe}, ht_drop={best_lp_drop:.2f}, lam={best_lp_lam:.2f}, n={best_lp_nest}, w_comp={best_lp_w:.2f})",
        "active",
    )
    active_models.append("B2_TabICL_v3_LP23")
    print(
        f"  => Selected B2_TabICL_v3_LP23: int={lp_final_int['internal_score']:.4f} "
        f"cfg={model_configs['B2_TabICL_v3_LP23']}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Step 4: Finalize Selection Log & Best Config STRICTLY BEFORE Blind Eval
    # ------------------------------------------------------------------
    for mname, int_res in internal_results_map.items():
        fam, desc, status = model_meta[mname]
        selection_log["candidate_internal_ranking"].append(
            {
                "model": mname,
                "family": fam,
                "description": desc,
                "status": status,
                "internal_score": float(int_res["internal_score"]),
                "score_breakdown": int_res["score_breakdown"],
            }
        )

    selection_log["candidate_internal_ranking"] = sorted(
        selection_log["candidate_internal_ranking"],
        key=lambda r: r["internal_score"],
        reverse=True,
    )
    selection_log["active_models"] = list(active_models)
    selection_log["retired_models"] = list(retired_models)

    active_ranking = [
        r for r in selection_log["candidate_internal_ranking"] if r["status"] == "active"
    ]
    winner_rec = active_ranking[0]
    winner_name = winner_rec["model"]
    winner_int = internal_results_map[winner_name]

    best_config: dict[str, Any] = {
        "winning_model": winner_name,
        "winning_internal_score": float(winner_int["internal_score"]),
        "score_breakdown": winner_int["score_breakdown"],
        "selected_phys": selected_v3phys,
        "selected_componly_phys": selected_componly_phys,
        "active_models": list(active_models),
        "retired_models": list(retired_models),
        "model_configs": model_configs,
        "internal_ranking": selection_log["candidate_internal_ranking"],
        "internal_metrics": {
            "train_cv5": winner_int["train_cv5"],
            "train_group_cv5": winner_int["train_group_cv5"],
            "ht_masked_a354": winner_int["ht_masked_a354"],
            "ht_masked_600": winner_int["ht_masked_600"],
        },
    }

    # Zero-leakage invariant: save selection_log & best_config BEFORE touching Test-151 or Gen-29
    save_json(selection_log, OUTPUTS_DIR / "v3_direction_b_selection_log.json")
    save_json(best_config, OUTPUTS_DIR / "v3_direction_b_best_config.json")
    print(
        f"\n--- [4/5] Finalized selection BEFORE blind eval: Winner={winner_name} "
        f"(int={winner_int['internal_score']:.4f}) ---",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Step 5: Post-Selection Blind Evaluation (Test-151 & Gen-29) & OOF Saving
    # ------------------------------------------------------------------
    print("\n--- [5/5] Blind Evaluation (Test-151, Gen-29) & OOF Export ---", flush=True)
    summary_rows: list[dict[str, Any]] = []
    json_records: list[dict[str, Any]] = []
    blind_results_map: dict[str, dict[str, Any]] = {}

    ordered_models = [r["model"] for r in selection_log["candidate_internal_ranking"]]
    for name in ordered_models:
        t0 = time.time()
        int_res = internal_results_map[name]
        est_tmpl = templates_map[name]
        fam, desc, status = model_meta[name]

        blind_res = evaluate_blind_splits(
            est_tmpl, X_train, Y_train, X_test, Y_test, X_gen, Y_gen
        )
        save_direction_b_v3_oof_npz(name, int_res, blind_res)
        blind_results_map[name] = blind_res
        elapsed = time.time() - t0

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
                    name,
                    split_name,
                    metrics,
                    extra={
                        "family": fam,
                        "status": status,
                        "internal_score": int_res["internal_score"],
                        "cv5_comp": int_res["score_breakdown"]["cv5_comp"],
                        "gcv5_comp": int_res["score_breakdown"]["gcv5_comp"],
                        "htm_comp": int_res["score_breakdown"]["htm_comp"],
                    },
                )
            )
        json_records.append(
            {
                "model": name,
                "family": fam,
                "status": status,
                "description": desc,
                "internal_score": int_res["internal_score"],
                "score_breakdown": int_res["score_breakdown"],
                "splits": all_splits,
                "elapsed_sec": round(elapsed, 2),
            }
        )
        te = blind_res["test_151"]
        ge = blind_res["gen_29"]
        print(
            f"  [{name:<22s} | {status:<7s}] int={int_res['internal_score']:.4f} "
            f"(cv5={int_res['score_breakdown']['cv5_comp']:.4f}, "
            f"gcv5={int_res['score_breakdown']['gcv5_comp']:.4f}, "
            f"htm={int_res['score_breakdown']['htm_comp']:.4f}) | "
            f"Test151(acc={te['subset_accuracy']:.4f}, micro={te['micro_f1']:.4f}, macro_p={te['macro_f1_present']:.4f}) | "
            f"Gen29(acc={ge['subset_accuracy']:.4f}, micro={ge['micro_f1']:.4f}, macro_p={ge['macro_f1_present']:.4f}) [{elapsed:.1f}s]",
            flush=True,
        )

    pd.DataFrame(summary_rows).to_csv(
        OUTPUTS_DIR / "v3_direction_b_results.csv", index=False, encoding="utf-8"
    )
    save_json(
        {"best_config": best_config, "models": json_records},
        OUTPUTS_DIR / "v3_direction_b_results.json",
    )

    # ------------------------------------------------------------------
    # Step 6: MultiSeed-5 Evaluation for Retained Active Models
    # ------------------------------------------------------------------
    print("\n--- [6/6] Running Direction B V3 MultiSeed-5 (Active Models Only) ---", flush=True)
    ms_df = run_multiseed_direction_b_v3(
        active_models,
        best_config,
        X_raw,
        Y,
        X_gen,
        Y_gen,
        seed42_blind_cache=blind_results_map,
        device=args.device,
    )
    ms_df.to_csv(OUTPUTS_DIR / "v3_direction_b_multiseed.csv", index=False, encoding="utf-8")

    ms_summary = ms_df[ms_df["seed"].isin(["mean", "std"])]
    for model_name in active_models:
        for split_tag in ("test_20pct", "gen_29"):
            sub = ms_summary[
                (ms_summary["model"] == model_name) & (ms_summary["split"] == split_tag)
            ]
            mean_r = sub[sub["seed"] == "mean"].iloc[0]
            std_r = sub[sub["seed"] == "std"].iloc[0]
            print(
                f"  [MultiSeed-5] {model_name:<22s} | {split_tag:<10s} | "
                f"acc={mean_r['subset_accuracy']:.4f}+/-{std_r['subset_accuracy']:.4f}, "
                f"micro={mean_r['micro_f1']:.4f}+/-{std_r['micro_f1']:.4f}, "
                f"macro_p={mean_r['macro_f1_present']:.4f}+/-{std_r['macro_f1_present']:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()

"""Direction A V3 Experiment Runner: Pure-RF V3 Ablations, Nested Calibration & MultiSeed-5."""

from __future__ import annotations

import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier

from src.calibration_v3 import (
    RegimeAwareCalibrator,
    evaluate_3way_internal_cv_calibrated,
    get_inner_groupcv_splits,
    get_regime_masks,
)
from src.config import MULTI_SEEDS, N_CV_FOLDS, OUTPUTS_DIR, RANDOM_SEED, TARGET_COLS
from src.data_utils import (
    get_canonical_split,
    load_generalization_dataset,
    load_merged_dataset,
)
from src.direction_a_models import (
    LabelPowersetHybridClassifier,
    RFProximityRefiner,
    RegimeRoutedForest,
)
from src.direction_a_v3 import (
    CompOnlyHTBlendForest,
    RARE_EXPERT_TARGET_INDICES,
    RFProximityRefinerV3,
    RareExpertBlendForest,
    build_direction_a_v3_templates,
    make_direction_a_v3_estimator,
)
from src.features_v2 import GlassCeramicFeatureEngineerV2
from src.features_v3 import (
    GlassCeramicFeatureEngineerV3,
    MAX_V3_PHYS_FEATURES,
    R2_CURATED_MINPHYS_FEATURES,
    screen_v3_features_joint_cv,
)
from src.metrics import (
    evaluate_multilabel,
    extract_positive_probs,
    metrics_to_summary_row,
    save_json,
)
from src.validation import (
    compute_internal_score_breakdown,
    get_multicomponent_mask,
    get_train_cv5_splits,
    get_train_groupcv5_splits,
    mask_multicomponent_ht,
)


def _assert_no_blind_keys(obj: Any, path: str = "root") -> None:
    """Recursively verify that selection logs / configs contain no test_151 or gen_29 keys."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            k_low = str(k).lower()
            if "test_151" in k_low or "gen_29" in k_low:
                raise AssertionError(f"Zero-leakage violation: blind key '{k}' found at {path}")
            _assert_no_blind_keys(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            _assert_no_blind_keys(item, f"{path}[{i}]")


def _format_log_line(name: str, res: dict[str, Any], dt: float) -> str:
    cv = res["train_cv5"]
    gc = res["train_group_cv5"]
    hm = res["ht_masked_a354"]
    return (
        f"[Internal3Way] {name:<26s} | score={res['internal_score']:.4f} "
        f"| CV5={cv['micro_f1']:.4f}/{cv['macro_f1_present']:.4f} "
        f"| GCV5={gc['micro_f1']:.4f}/{gc['macro_f1_present']:.4f} "
        f"| HTM_A354={hm['micro_f1']:.4f}/{hm['macro_f1_present']:.4f} ({dt:.1f}s)"
    )


def evaluate_raw_estimator_3way(
    estimator_template: Any,
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Run leak-free 3-way internal CV (Train-CV-5, Train-GroupCV-5, HT-Masked-A354)."""
    cv5_splits = get_train_cv5_splits(X_train, Y_train, n_splits=N_CV_FOLDS, seed=seed)
    gcv5_splits = get_train_groupcv5_splits(X_train, Y_train, n_splits=N_CV_FOLDS, decimals=2)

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

    for tr_idx, va_idx in gcv5_splits:
        X_tr = X_train.iloc[tr_idx]
        Y_tr = Y_train.iloc[tr_idx]
        X_va = X_train.iloc[va_idx]

        est = clone(estimator_template)
        est.fit(X_tr, Y_tr)

        oof_prob_gcv5[va_idx] = extract_positive_probs(est, X_va)
        oof_pred_gcv5[va_idx] = np.asarray(est.predict(X_va), dtype=int)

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


def evaluate_blind_splits(
    estimator_template: Any,
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame,
    X_test: pd.DataFrame,
    Y_test: pd.DataFrame,
    X_gen: pd.DataFrame,
    Y_gen: pd.DataFrame,
    fitted_calibrator: RegimeAwareCalibrator | None = None,
) -> dict[str, Any]:
    """Fit once on Train-600 and evaluate strictly on blind Test-151 and Gen-29."""
    est = clone(estimator_template)
    est.fit(X_train, Y_train)
    test_prob = extract_positive_probs(est, X_test)
    gen_prob = extract_positive_probs(est, X_gen)

    if fitted_calibrator is not None:
        test_prob_cal = fitted_calibrator.calibrate_proba(test_prob, X_test)
        test_pred = fitted_calibrator.predict(test_prob, X_test)
        gen_prob_cal = fitted_calibrator.calibrate_proba(gen_prob, X_gen)
        gen_pred = fitted_calibrator.predict(gen_prob, X_gen)
        test_prob, gen_prob = test_prob_cal, gen_prob_cal
    else:
        test_pred = np.asarray(est.predict(X_test), dtype=int)
        gen_pred = np.asarray(est.predict(X_gen), dtype=int)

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


def save_v3_oof_npz(
    name: str,
    internal_res: dict[str, Any],
    blind_res: dict[str, Any],
) -> None:
    """Save V3 OOF (CV5, GroupCV5, HT-Masked), Test-151, and Gen-29 probabilities."""
    out_path = OUTPUTS_DIR / f"v3_direction_a_oof_{name}.npz"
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


def _score_prob_pred_3way(
    Y_train: pd.DataFrame,
    a_mask: np.ndarray,
    prob_cv5: np.ndarray,
    pred_cv5: np.ndarray,
    prob_gcv5: np.ndarray,
    pred_gcv5: np.ndarray,
    prob_htm: np.ndarray,
    pred_htm: np.ndarray,
) -> dict[str, Any]:
    cv5_m = evaluate_multilabel(Y_train, pred_cv5, Y_prob=prob_cv5)
    gcv5_m = evaluate_multilabel(Y_train, pred_gcv5, Y_prob=prob_gcv5)
    htm_a_m = evaluate_multilabel(Y_train.iloc[a_mask], pred_htm[a_mask], Y_prob=prob_htm[a_mask])
    breakdown = compute_internal_score_breakdown(cv5_m, gcv5_m, htm_a_m)
    return {
        "internal_score": breakdown["internal_score"],
        "score_breakdown": breakdown,
        "train_cv5": cv5_m,
        "train_group_cv5": gcv5_m,
        "ht_masked_a354": htm_a_m,
    }


def _collect_nested_raw_oofs(
    estimator_template: Any,
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame,
    n_outer_splits: int = N_CV_FOLDS,
    n_inner_splits: int = 3,
    seed: int = RANDOM_SEED,
    decimals: int = 2,
) -> dict[str, Any]:
    """Collect outer + nested inner OOF raw probabilities once for calibrator screening."""
    n_samples, n_targets = Y_train.shape
    cv5_splits = get_train_cv5_splits(X_train, Y_train, n_splits=n_outer_splits, seed=seed)
    gcv5_splits = get_train_groupcv5_splits(
        X_train, Y_train, n_splits=n_outer_splits, decimals=decimals
    )

    oof_prob_cv5_raw = np.zeros((n_samples, n_targets), dtype=float)
    oof_prob_htm_raw = np.zeros((n_samples, n_targets), dtype=float)
    oof_prob_gcv5_raw = np.zeros((n_samples, n_targets), dtype=float)

    cv5_folds: list[dict[str, Any]] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(cv5_splits):
        X_tr_raw = X_train.iloc[tr_idx]
        Y_tr_raw = Y_train.iloc[tr_idx]
        X_va_raw = X_train.iloc[va_idx]
        X_va_m = mask_multicomponent_ht(X_va_raw)

        est = clone(estimator_template)
        est.fit(X_tr_raw, Y_tr_raw)
        p_va = extract_positive_probs(est, X_va_raw)
        p_va_m = extract_positive_probs(est, X_va_m)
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
        for itr, iva in inner_splits:
            est_in = clone(estimator_template)
            est_in.fit(X_tr_raw.iloc[itr], Y_tr_raw.iloc[itr])
            Xi_va = X_tr_raw.iloc[iva]
            inner_oof[iva] = extract_positive_probs(est_in, Xi_va)
            inner_htm[iva] = extract_positive_probs(est_in, mask_multicomponent_ht(Xi_va))

        cv5_folds.append(
            {
                "tr_idx": tr_idx,
                "va_idx": va_idx,
                "inner_oof": inner_oof,
                "inner_htm": inner_htm,
                "p_va": p_va,
                "p_va_m": p_va_m,
            }
        )

    gcv5_folds: list[dict[str, Any]] = []
    for tr_idx, va_idx in gcv5_splits:
        X_tr_raw = X_train.iloc[tr_idx]
        Y_tr_raw = Y_train.iloc[tr_idx]
        X_va_raw = X_train.iloc[va_idx]

        est = clone(estimator_template)
        est.fit(X_tr_raw, Y_tr_raw)
        p_va_g = extract_positive_probs(est, X_va_raw)
        oof_prob_gcv5_raw[va_idx] = p_va_g

        inner_g_splits = get_inner_groupcv_splits(
            X_tr_raw, Y_tr_raw, n_splits=n_inner_splits, decimals=decimals
        )
        inner_g_oof = np.zeros((len(X_tr_raw), n_targets), dtype=float)
        for itr, iva in inner_g_splits:
            est_in = clone(estimator_template)
            est_in.fit(X_tr_raw.iloc[itr], Y_tr_raw.iloc[itr])
            inner_g_oof[iva] = extract_positive_probs(est_in, X_tr_raw.iloc[iva])

        gcv5_folds.append(
            {
                "tr_idx": tr_idx,
                "va_idx": va_idx,
                "inner_g_oof": inner_g_oof,
                "p_va_g": p_va_g,
            }
        )

    return {
        "cv5_folds": cv5_folds,
        "gcv5_folds": gcv5_folds,
        "oof_prob_cv5_raw": oof_prob_cv5_raw,
        "oof_prob_htm_raw": oof_prob_htm_raw,
        "oof_prob_gcv5_raw": oof_prob_gcv5_raw,
    }


def _eval_calibrator_on_nested_cache(
    cal_template: RegimeAwareCalibrator,
    cache: dict[str, Any],
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame,
) -> dict[str, Any]:
    n_samples, n_targets = Y_train.shape
    prob_cv5 = np.zeros((n_samples, n_targets), dtype=float)
    pred_cv5 = np.zeros((n_samples, n_targets), dtype=int)
    prob_htm = np.zeros((n_samples, n_targets), dtype=float)
    pred_htm = np.zeros((n_samples, n_targets), dtype=int)
    prob_gcv5 = np.zeros((n_samples, n_targets), dtype=float)
    pred_gcv5 = np.zeros((n_samples, n_targets), dtype=int)

    for fd in cache["cv5_folds"]:
        tr_idx, va_idx = fd["tr_idx"], fd["va_idx"]
        X_va = X_train.iloc[va_idx]
        X_va_m = mask_multicomponent_ht(X_va)
        cal = clone(cal_template)
        cal.fit(
            fd["inner_oof"],
            X_train.iloc[tr_idx],
            Y_train.iloc[tr_idx],
            P_htm=fd["inner_htm"],
        )
        prob_cv5[va_idx] = cal.calibrate_proba(fd["p_va"], X_va)
        pred_cv5[va_idx] = cal.predict(fd["p_va"], X_va)
        prob_htm[va_idx] = cal.calibrate_proba(fd["p_va_m"], X_va_m)
        pred_htm[va_idx] = cal.predict(fd["p_va_m"], X_va_m)

    for fd in cache["gcv5_folds"]:
        tr_idx, va_idx = fd["tr_idx"], fd["va_idx"]
        X_va = X_train.iloc[va_idx]
        cal_g = clone(cal_template)
        cal_g.fit(
            fd["inner_g_oof"],
            X_train.iloc[tr_idx],
            Y_train.iloc[tr_idx],
            P_htm=None,
        )
        prob_gcv5[va_idx] = cal_g.calibrate_proba(fd["p_va_g"], X_va)
        pred_gcv5[va_idx] = cal_g.predict(fd["p_va_g"], X_va)

    a_mask = get_multicomponent_mask(X_train)
    return _score_prob_pred_3way(
        Y_train, a_mask, prob_cv5, pred_cv5, prob_gcv5, pred_gcv5, prob_htm, pred_htm
    )


def run_multiseed_v3(
    best_cfg: dict[str, Any],
    X_raw: pd.DataFrame,
    Y: pd.DataFrame,
    X_gen: pd.DataFrame,
    Y_gen: pd.DataFrame,
    seed42_phys: list[str],
    seed42_blind_cache: dict[str, dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Run MultiSeed-5 ([42, 0, 1, 2024, 2025]) re-screening v3phys inside each 80% X_tr split."""
    rows: list[dict[str, Any]] = []

    for seed in MULTI_SEEDS:
        X_tr, X_te, Y_tr, Y_te = get_canonical_split(X_raw, Y, random_state=int(seed))
        if int(seed) == RANDOM_SEED:
            seed_phys = list(seed42_phys)
        else:
            screen_res = screen_v3_features_joint_cv(
                X_tr,
                Y_tr,
                max_features=MAX_V3_PHYS_FEATURES,
                n_estimators=100,
                min_gain=1e-4,
                patience=2,
                random_state=int(seed),
                n_jobs=-1,
            )
            seed_phys = list(screen_res["selected_features"])

        print(f"  [MultiSeed seed={seed}] screened v3phys={seed_phys}", flush=True)
        templates = build_direction_a_v3_templates(
            best_cfg=best_cfg,
            selected_phys=seed_phys,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
        # Include R2 anchor for direct MultiSeed comparison
        templates_with_anchor: dict[str, Any] = {
            "A_combined_converged_r2": make_direction_a_v3_estimator(
                "A_combined_converged",
                cfg=best_cfg,
                selected_phys=R2_CURATED_MINPHYS_FEATURES,
                random_state=RANDOM_SEED,
                n_jobs=-1,
            )
        }
        templates_with_anchor.update(templates)

        for model_name, tmpl in templates_with_anchor.items():
            t0 = time.time()
            if (
                int(seed) == RANDOM_SEED
                and seed42_blind_cache is not None
                and model_name in seed42_blind_cache
            ):
                blind = seed42_blind_cache[model_name]
                m_te = blind["test_151"]
                m_gen = blind["gen_29"]
            else:
                est = clone(tmpl)
                est.fit(X_tr, Y_tr)
                te_prob = extract_positive_probs(est, X_te)
                te_pred = np.asarray(est.predict(X_te), dtype=int)
                ge_prob = extract_positive_probs(est, X_gen)
                ge_pred = np.asarray(est.predict(X_gen), dtype=int)
                m_te = evaluate_multilabel(Y_te, te_pred, Y_prob=te_prob)
                m_gen = evaluate_multilabel(Y_gen, ge_pred, Y_prob=ge_prob)

            print(
                f"    seed={seed} {model_name:<24s} | Test(acc={m_te['subset_accuracy']:.4f}, micro={m_te['micro_f1']:.4f}) "
                f"| Gen(acc={m_gen['subset_accuracy']:.4f}, micro={m_gen['micro_f1']:.4f}) [{time.time()-t0:.1f}s]",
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


def main() -> None:
    warnings.filterwarnings("ignore")
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    _, X_raw, Y = load_merged_dataset()
    _, X_gen, Y_gen = load_generalization_dataset()
    X_train, X_test, Y_train, Y_test = get_canonical_split(X_raw, Y)
    a_mask = get_multicomponent_mask(X_train)

    selection_log: dict[str, Any] = {
        "protocol": "Strict zero-leakage internal 3-way CV inside Train-600 (pure Random Forest family)",
        "v3_feature_screening": {},
        "a_v3_1_phys_check": [],
        "a_v3_2_ht_comp_blend_tuning": [],
        "a_v3_3_prox_lp_tuning": [],
        "a_v3_4_rare_expert_tuning": [],
        "a_v3_5_calibration_tuning": [],
        "stage_decisions": [],
    }

    ablation_models: list[tuple[str, str, str, Any, dict[str, Any], RegimeAwareCalibrator | None]] = []

    # ------------------------------------------------------------------
    # Anchor: Round 2 A_combined_converged
    # ------------------------------------------------------------------
    t0 = time.time()
    r2_anchor_est = RegimeRoutedForest(
        estimator_a=RFProximityRefiner(
            base_estimator=RandomForestClassifier(
                n_estimators=200, max_features="sqrt", random_state=RANDOM_SEED, n_jobs=-1
            ),
            beta=0.25,
            top_k=15,
            power=2.0,
            random_state=RANDOM_SEED,
        ),
        estimator_b=RandomForestClassifier(
            n_estimators=200, max_features="sqrt", random_state=RANDOM_SEED, n_jobs=-1
        ),
        feature_engineer_a=GlassCeramicFeatureEngineerV2(
            feature_set="wt_norm_31_minphys",
            selected_phys_features=R2_CURATED_MINPHYS_FEATURES,
        ),
        feature_engineer_b=GlassCeramicFeatureEngineerV2(
            feature_set="wt_norm_31_minphys",
            selected_phys_features=R2_CURATED_MINPHYS_FEATURES,
        ),
        p_drop=0.25,
        copy_weight=0.50,
        comp_weight_alpha=0.50,
        random_state=RANDOM_SEED,
    )
    r2_anchor_res = evaluate_raw_estimator_3way(r2_anchor_est, X_train, Y_train)
    print(_format_log_line("A_combined_converged_r2", r2_anchor_res, time.time() - t0), flush=True)
    ablation_models.append(
        (
            "A_combined_converged_r2",
            "R2-Anchor",
            "Round 2 A_combined_converged (wt_norm_31_minphys, p_drop=0.25, beta=0.25)",
            r2_anchor_est,
            r2_anchor_res,
            None,
        )
    )

    # ------------------------------------------------------------------
    # Step 1: Joint CV Feature Screening (v3phys) & A_v3_1_phys
    # ------------------------------------------------------------------
    t0 = time.time()
    screen_res = screen_v3_features_joint_cv(
        X_train,
        Y_train,
        max_features=MAX_V3_PHYS_FEATURES,
        n_estimators=100,
        min_gain=1e-4,
        patience=2,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    v3_selected_phys = list(screen_res["selected_features"])
    selection_log["v3_feature_screening"] = {
        "selected_features": v3_selected_phys,
        "base_score": float(screen_res["base_score"]),
        "best_score": float(screen_res["best_score"]),
        "history": screen_res["history"],
    }
    print(
        f"[V3Screen] Selected {len(v3_selected_phys)} v3phys features ({time.time()-t0:.1f}s): {v3_selected_phys}",
        flush=True,
    )

    t0 = time.time()
    a_v3_1_est = make_direction_a_v3_estimator(
        "A_v3_1_phys",
        cfg={"state": {"r2_p_drop": 0.25, "r2_copy_weight": 0.50, "r2_comp_weight_alpha": 0.50}},
        selected_phys=v3_selected_phys,
        random_state=RANDOM_SEED,
    )
    a_v3_1_res = evaluate_raw_estimator_3way(a_v3_1_est, X_train, Y_train)
    print(_format_log_line("A_v3_1_phys", a_v3_1_res, time.time() - t0), flush=True)
    selection_log["a_v3_1_phys_check"].append(
        {
            "fe_mode": "wt_norm_31_v3phys",
            "selected_phys": v3_selected_phys,
            "internal_score": a_v3_1_res["internal_score"],
            "score_breakdown": a_v3_1_res["score_breakdown"],
        }
    )
    ablation_models.append(
        (
            "A_v3_1_phys",
            "V3-1-Phys",
            f"R2 A_combined arch with Train-600 screened wt_norm_31_v3phys ({len(v3_selected_phys)} feats)",
            a_v3_1_est,
            a_v3_1_res,
            None,
        )
    )

    # Choose feature mode for V3 base dialectically (use v3phys if it >= R2 anchor - 0.002 or better)
    use_v3_phys_for_base = bool(
        a_v3_1_res["internal_score"] >= r2_anchor_res["internal_score"] - 0.002
    )
    active_fe_mode = "wt_norm_31_v3phys" if use_v3_phys_for_base else "wt_norm_31_minphys_r2"
    active_phys = v3_selected_phys if use_v3_phys_for_base else list(R2_CURATED_MINPHYS_FEATURES)
    selection_log["stage_decisions"].append(
        {
            "stage": "A_v3_1_phys",
            "chosen_fe_mode": active_fe_mode,
            "chosen_phys": active_phys,
            "v3phys_score": float(a_v3_1_res["internal_score"]),
            "r2_anchor_score": float(r2_anchor_res["internal_score"]),
        }
    )

    # ------------------------------------------------------------------
    # Step 2: A_v3_2_ht_comp_blend (CompOnlyHTBlendForest)
    # Tune p_drop in {0.15, 0.20, 0.25}, copy_weight in {0.25, 0.50}, w_comp in {0.25, 0.40, 0.55, 0.70}
    # ------------------------------------------------------------------
    print("\n--- Step 2: Tuning CompOnlyHTBlendForest (p_drop x copy_weight x w_comp) ---", flush=True)
    cv5_splits = get_train_cv5_splits(X_train, Y_train, n_splits=N_CV_FOLDS, seed=RANDOM_SEED)
    gcv5_splits = get_train_groupcv5_splits(X_train, Y_train, n_splits=N_CV_FOLDS, decimals=2)

    best_blend_cfg: dict[str, Any] = {
        "p_drop": 0.20,
        "copy_weight": 0.50,
        "w_comp": 0.40,
        "internal_score": -1.0,
    }
    best_noblend_cfg: dict[str, Any] = {
        "p_drop": 0.20,
        "copy_weight": 0.50,
        "w_comp": 0.0,
        "internal_score": -1.0,
    }

    for p_drop in (0.15, 0.20, 0.25):
        for copy_weight in (0.25, 0.50):
            t0 = time.time()
            fe_a = GlassCeramicFeatureEngineerV3(
                feature_set=active_fe_mode,  # type: ignore[arg-type]
                selected_phys_features=active_phys,
                screen_with_joint_cv=False,
                random_state=RANDOM_SEED,
            )
            fe_b = clone(fe_a)
            base_blend_tmpl = CompOnlyHTBlendForest(
                feature_engineer_a=fe_a,
                feature_engineer_b=fe_b,
                selected_phys_features=active_phys,
                p_drop=p_drop,
                copy_weight=copy_weight,
                comp_weight_alpha=0.50,
                w_comp=0.0,
                random_state=RANDOM_SEED,
                n_jobs=-1,
            )
            # Fit CV5 and GroupCV5 once per (p_drop, copy_weight); only HT-Masked A0 varies with w_comp
            n_s, n_t = Y_train.shape
            oof_cv5_p = np.zeros((n_s, n_t), dtype=float)
            oof_gcv5_p = np.zeros((n_s, n_t), dtype=float)
            htm_primary = np.zeros((n_s, n_t), dtype=float)
            htm_componly = np.zeros((n_s, n_t), dtype=float)
            htm_a0_mask = np.zeros(n_s, dtype=bool)

            for tr_idx, va_idx in cv5_splits:
                est = clone(base_blend_tmpl)
                est.fit(X_train.iloc[tr_idx], Y_train.iloc[tr_idx])
                oof_cv5_p[va_idx] = est.predict_proba(X_train.iloc[va_idx])
                X_va_m = mask_multicomponent_ht(X_train.iloc[va_idx])
                _, p_prim, p_comp, m_a0 = est.predict_components(X_va_m)
                htm_primary[va_idx] = p_prim
                htm_componly[va_idx] = p_comp
                htm_a0_mask[va_idx] = m_a0

            for tr_idx, va_idx in gcv5_splits:
                est = clone(base_blend_tmpl)
                est.fit(X_train.iloc[tr_idx], Y_train.iloc[tr_idx])
                oof_gcv5_p[va_idx] = est.predict_proba(X_train.iloc[va_idx])

            pred_cv5 = (oof_cv5_p >= 0.5).astype(int)
            pred_gcv5 = (oof_gcv5_p >= 0.5).astype(int)

            for w_comp in (0.0, 0.25, 0.40, 0.55, 0.70):
                htm_p = htm_primary.copy()
                if w_comp > 0.0 and np.any(htm_a0_mask):
                    htm_p[htm_a0_mask] = (
                        (1.0 - w_comp) * htm_primary[htm_a0_mask]
                        + w_comp * htm_componly[htm_a0_mask]
                    )
                pred_htm = (htm_p >= 0.5).astype(int)
                sc = _score_prob_pred_3way(
                    Y_train, a_mask, oof_cv5_p, pred_cv5, oof_gcv5_p, pred_gcv5, htm_p, pred_htm
                )
                rec = {
                    "p_drop": p_drop,
                    "copy_weight": copy_weight,
                    "w_comp": w_comp,
                    "internal_score": sc["internal_score"],
                    "score_breakdown": sc["score_breakdown"],
                }
                selection_log["a_v3_2_ht_comp_blend_tuning"].append(rec)
                if w_comp == 0.0:
                    if sc["internal_score"] > best_noblend_cfg["internal_score"]:
                        best_noblend_cfg = dict(rec)
                else:
                    if sc["internal_score"] > best_blend_cfg["internal_score"]:
                        best_blend_cfg = dict(rec)

            print(
                f"  [BlendGrid p={p_drop}, cw={copy_weight}] best_blend_so_far={best_blend_cfg['internal_score']:.4f} "
                f"(w={best_blend_cfg['w_comp']}) vs no_blend={best_noblend_cfg['internal_score']:.4f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    best_p_drop = float(best_blend_cfg["p_drop"])
    best_copy_weight = float(best_blend_cfg["copy_weight"])
    best_w_comp = float(best_blend_cfg["w_comp"])
    use_comp_blend = bool(best_blend_cfg["internal_score"] >= best_noblend_cfg["internal_score"] - 1e-6)
    if not use_comp_blend:
        best_p_drop = float(best_noblend_cfg["p_drop"])
        best_copy_weight = float(best_noblend_cfg["copy_weight"])
        best_w_comp = 0.0

    t0 = time.time()
    a_v3_2_est = make_direction_a_v3_estimator(
        "A_v3_2_ht_comp_blend",
        cfg={
            "state": {
                "fe_mode": active_fe_mode,
                "p_drop": best_p_drop,
                "copy_weight": best_copy_weight,
                "comp_weight_alpha": 0.50,
                "w_comp": best_w_comp,
            }
        },
        selected_phys=active_phys,
        random_state=RANDOM_SEED,
    )
    a_v3_2_res = evaluate_raw_estimator_3way(a_v3_2_est, X_train, Y_train)
    print(_format_log_line("A_v3_2_ht_comp_blend", a_v3_2_res, time.time() - t0), flush=True)
    ablation_models.append(
        (
            "A_v3_2_ht_comp_blend",
            "V3-2-CompBlend",
            f"CompOnlyHTBlendForest(p_drop={best_p_drop}, cw={best_copy_weight}, w_comp={best_w_comp}, {active_fe_mode})",
            a_v3_2_est,
            a_v3_2_res,
            None,
        )
    )
    selection_log["stage_decisions"].append(
        {
            "stage": "A_v3_2_ht_comp_blend",
            "use_comp_blend": use_comp_blend,
            "best_p_drop": best_p_drop,
            "best_copy_weight": best_copy_weight,
            "best_w_comp": best_w_comp,
            "blend_score": float(a_v3_2_res["internal_score"]),
            "no_blend_score": float(best_noblend_cfg["internal_score"]),
        }
    )

    # ------------------------------------------------------------------
    # Step 3: A_v3_3_prox_lp_tuned (RFProximityRefinerV3 + LP23 tuning)
    # ------------------------------------------------------------------
    print("\n--- Step 3: Tuning RFProximityRefinerV3 & LabelPowersetHybridClassifier ---", flush=True)
    best_prox_cfg: dict[str, Any] = {
        "n_estimators": 200,
        "max_features": "sqrt",
        "use_proximity": True,
        "beta": 0.25,
        "top_k": 15,
        "internal_score": -1.0,
    }

    # Pre-fit the 4 RF backbone settings once per fold to evaluate all (beta, top_k) cleanly
    for n_est in (200, 300):
        for max_feat in ("sqrt", 0.20):
            t0 = time.time()
            # Build backbone with RFProximityRefinerV3(beta=0.25) so leaves & base RF are captured
            backbone_tmpl = make_direction_a_v3_estimator(
                "A_v3_3_prox_lp_tuned",
                cfg={
                    "state": {
                        "fe_mode": active_fe_mode,
                        "p_drop": best_p_drop,
                        "copy_weight": best_copy_weight,
                        "comp_weight_alpha": 0.50,
                        "w_comp": best_w_comp,
                        "use_comp_blend": use_comp_blend,
                        "n_estimators": n_est,
                        "max_features": max_feat,
                        "use_proximity": True,
                        "beta": 0.25,
                        "top_k": 15,
                        "use_lp_hybrid": False,
                    }
                },
                selected_phys=active_phys,
                random_state=RANDOM_SEED,
            )

            # Fit fold models once for this (n_est, max_feat)
            cv5_models: list[tuple[np.ndarray, Any]] = []
            for tr_idx, va_idx in cv5_splits:
                est = clone(backbone_tmpl)
                est.fit(X_train.iloc[tr_idx], Y_train.iloc[tr_idx])
                cv5_models.append((va_idx, est))

            gcv5_models: list[tuple[np.ndarray, Any]] = []
            for tr_idx, va_idx in gcv5_splits:
                est = clone(backbone_tmpl)
                est.fit(X_train.iloc[tr_idx], Y_train.iloc[tr_idx])
                gcv5_models.append((va_idx, est))

            # Evaluate beta=0.0 (no prox) and (beta, top_k) in {0.15,0.25,0.35} x {10,15}
            prox_grid: list[tuple[bool, float, int]] = [(False, 0.0, 15)]
            for beta_val in (0.15, 0.25, 0.35):
                for topk_val in (10, 15):
                    prox_grid.append((True, beta_val, topk_val))

            n_s, n_t = Y_train.shape
            for use_prox, beta_val, topk_val in prox_grid:
                oof_cv5_p = np.zeros((n_s, n_t), dtype=float)
                oof_htm_p = np.zeros((n_s, n_t), dtype=float)
                oof_gcv5_p = np.zeros((n_s, n_t), dtype=float)

                def _set_prox_params(m: Any) -> None:
                    rr = m.primary_ if isinstance(m, CompOnlyHTBlendForest) else m
                    if rr.branch_a_ is not None and rr.branch_a_.fitted_estimator_ is not None:
                        prox_est = rr.branch_a_.fitted_estimator_
                        if isinstance(prox_est, RFProximityRefinerV3):
                            prox_est.beta = float(beta_val) if use_prox else 0.0
                            prox_est.top_k = int(topk_val)

                for va_idx, est in cv5_models:
                    _set_prox_params(est)
                    oof_cv5_p[va_idx] = est.predict_proba(X_train.iloc[va_idx])
                    oof_htm_p[va_idx] = est.predict_proba(mask_multicomponent_ht(X_train.iloc[va_idx]))

                for va_idx, est in gcv5_models:
                    _set_prox_params(est)
                    oof_gcv5_p[va_idx] = est.predict_proba(X_train.iloc[va_idx])

                sc = _score_prob_pred_3way(
                    Y_train,
                    a_mask,
                    oof_cv5_p,
                    (oof_cv5_p >= 0.5).astype(int),
                    oof_gcv5_p,
                    (oof_gcv5_p >= 0.5).astype(int),
                    oof_htm_p,
                    (oof_htm_p >= 0.5).astype(int),
                )
                rec = {
                    "step": "prox_tuning",
                    "n_estimators": n_est,
                    "max_features": max_feat,
                    "use_proximity": use_prox,
                    "beta": beta_val,
                    "top_k": topk_val,
                    "internal_score": sc["internal_score"],
                    "score_breakdown": sc["score_breakdown"],
                }
                selection_log["a_v3_3_prox_lp_tuning"].append(rec)
                if sc["internal_score"] > best_prox_cfg["internal_score"]:
                    best_prox_cfg = dict(rec)

            print(
                f"  [ProxGrid n_est={n_est}, mf={max_feat}] best_so_far={best_prox_cfg['internal_score']:.4f} "
                f"(beta={best_prox_cfg['beta']}, k={best_prox_cfg['top_k']}) ({time.time()-t0:.1f}s)",
                flush=True,
            )

    # Check adding LabelPowersetHybridClassifier (lam in {0.60, 0.75, 0.85}) on top of best_prox_cfg
    best_lp_cfg: dict[str, Any] = {"use_lp_hybrid": False, "lam": 0.75, "internal_score": -1.0}
    best_lp_est: Any = None
    best_lp_res: dict[str, Any] | None = None

    for lam_val in (0.60, 0.75, 0.85):
        t0 = time.time()
        cand_est = make_direction_a_v3_estimator(
            "A_v3_3_prox_lp_tuned",
            cfg={
                "state": {
                    "fe_mode": active_fe_mode,
                    "p_drop": best_p_drop,
                    "copy_weight": best_copy_weight,
                    "comp_weight_alpha": 0.50,
                    "w_comp": best_w_comp,
                    "use_comp_blend": use_comp_blend,
                    "n_estimators": best_prox_cfg["n_estimators"],
                    "max_features": best_prox_cfg["max_features"],
                    "use_proximity": best_prox_cfg["use_proximity"],
                    "beta": best_prox_cfg["beta"],
                    "top_k": best_prox_cfg["top_k"],
                    "use_lp_hybrid": True,
                    "lam": lam_val,
                    "empty_conf_thresh": 0.40,
                }
            },
            selected_phys=active_phys,
            random_state=RANDOM_SEED,
        )
        res = evaluate_raw_estimator_3way(cand_est, X_train, Y_train)
        rec = {
            "step": "lp_tuning",
            "use_lp_hybrid": True,
            "lam": lam_val,
            "internal_score": res["internal_score"],
            "score_breakdown": res["score_breakdown"],
        }
        selection_log["a_v3_3_prox_lp_tuning"].append(rec)
        print(_format_log_line(f"A_v3_3_lp(lam={lam_val})", res, time.time() - t0), flush=True)
        if res["internal_score"] > best_lp_cfg["internal_score"]:
            best_lp_cfg = dict(rec)
            best_lp_est = cand_est
            best_lp_res = res

    # Verify best_prox_cfg via full evaluate_raw_estimator_3way
    t0 = time.time()
    prox_only_est = make_direction_a_v3_estimator(
        "A_v3_3_prox_lp_tuned",
        cfg={
            "state": {
                "fe_mode": active_fe_mode,
                "p_drop": best_p_drop,
                "copy_weight": best_copy_weight,
                "comp_weight_alpha": 0.50,
                "w_comp": best_w_comp,
                "use_comp_blend": use_comp_blend,
                "n_estimators": best_prox_cfg["n_estimators"],
                "max_features": best_prox_cfg["max_features"],
                "use_proximity": best_prox_cfg["use_proximity"],
                "beta": best_prox_cfg["beta"],
                "top_k": best_prox_cfg["top_k"],
                "use_lp_hybrid": False,
            }
        },
        selected_phys=active_phys,
        random_state=RANDOM_SEED,
    )
    prox_only_res = evaluate_raw_estimator_3way(prox_only_est, X_train, Y_train)

    assert best_lp_res is not None
    use_lp_hybrid = bool(
        best_lp_res["internal_score"] > prox_only_res["internal_score"] + 1e-5
        and best_lp_res["score_breakdown"]["gcv5_comp"] >= prox_only_res["score_breakdown"]["gcv5_comp"] - 0.005
        and best_lp_res["score_breakdown"]["htm_comp"] >= prox_only_res["score_breakdown"]["htm_comp"] - 0.005
    )

    if use_lp_hybrid:
        a_v3_3_est = best_lp_est
        a_v3_3_res = best_lp_res
        best_lam = float(best_lp_cfg["lam"])
    else:
        a_v3_3_est = prox_only_est
        a_v3_3_res = prox_only_res
        best_lam = float(best_lp_cfg["lam"])

    print(_format_log_line("A_v3_3_prox_lp_tuned", a_v3_3_res, time.time() - t0), flush=True)
    ablation_models.append(
        (
            "A_v3_3_prox_lp_tuned",
            "V3-3-ProxLP",
            (
                f"RFProximityRefinerV3(n={best_prox_cfg['n_estimators']}, mf={best_prox_cfg['max_features']}, "
                f"beta={best_prox_cfg['beta']}, k={best_prox_cfg['top_k']}) + "
                f"{'LP23(lam=' + str(best_lam) + ')' if use_lp_hybrid else 'no-LP'}"
            ),
            a_v3_3_est,
            a_v3_3_res,
            None,
        )
    )

    base_state: dict[str, Any] = {
        "fe_mode": active_fe_mode,
        "p_drop": best_p_drop,
        "copy_weight": best_copy_weight,
        "comp_weight_alpha": 0.50,
        "w_comp": best_w_comp,
        "use_comp_blend": use_comp_blend,
        "n_estimators": int(best_prox_cfg["n_estimators"]),
        "max_features": best_prox_cfg["max_features"],
        "use_proximity": bool(best_prox_cfg["use_proximity"]),
        "beta": float(best_prox_cfg["beta"]),
        "top_k": int(best_prox_cfg["top_k"]),
        "power": 2.0,
        "use_lp_hybrid": use_lp_hybrid,
        "lam": best_lam,
        "empty_conf_thresh": 0.40,
        "use_rare_expert": False,
        "rare_eta": 0.0,
        "rare_n_estimators": 300,
    }

    # Track winning uncalibrated model strictly by internal_score across V3 stages
    uncal_candidates = [
        ("A_v3_1_phys", a_v3_1_est, a_v3_1_res, False),
        ("A_v3_2_ht_comp_blend", a_v3_2_est, a_v3_2_res, False),
        ("A_v3_3_prox_lp_tuned", a_v3_3_est, a_v3_3_res, True),
    ]
    # Note: if A_v3_3 improved over A_v3_2, prefer A_v3_3; otherwise keep best uncalibrated
    best_uncal_name = "A_v3_3_prox_lp_tuned"
    best_uncal_est = a_v3_3_est
    best_uncal_res = a_v3_3_res
    if a_v3_2_res["internal_score"] > a_v3_3_res["internal_score"] + 1e-5:
        best_uncal_name = "A_v3_2_ht_comp_blend"
        best_uncal_est = a_v3_2_est
        best_uncal_res = a_v3_2_res
        base_state["use_proximity"] = False
        base_state["use_lp_hybrid"] = False
        base_state["n_estimators"] = 200
        base_state["max_features"] = "sqrt"

    selection_log["stage_decisions"].append(
        {
            "stage": "A_v3_3_prox_lp_tuned",
            "use_lp_hybrid": use_lp_hybrid,
            "best_uncal_so_far": best_uncal_name,
            "best_uncal_score": float(best_uncal_res["internal_score"]),
        }
    )

    # ------------------------------------------------------------------
    # Step 4: A_v3_4_rare_expert (Pure-RF Balanced Expert on 5 Rare/Hard Targets)
    # Tune eta strictly via full 3-way evaluate_raw_estimator_3way
    # ------------------------------------------------------------------
    print("\n--- Step 4: Tuning RareExpertBlendForest (eta on full 3-way CV) ---", flush=True)
    best_rare_eta = 0.10
    best_rare_res: dict[str, Any] | None = None
    best_rare_est: Any = None

    for eta in (0.10, 0.20, 0.30, 0.40):
        t0 = time.time()
        fe_exp = GlassCeramicFeatureEngineerV3(
            feature_set=active_fe_mode,  # type: ignore[arg-type]
            selected_phys_features=active_phys,
            screen_with_joint_cv=False,
            random_state=RANDOM_SEED,
        )
        rare_est = RareExpertBlendForest(
            base_estimator=clone(best_uncal_est),
            feature_engineer_expert=fe_exp,
            selected_phys_features=active_phys,
            rare_target_indices=RARE_EXPERT_TARGET_INDICES,
            eta=eta,
            p_drop=best_p_drop,
            copy_weight=best_copy_weight,
            comp_weight_alpha=0.50,
            n_estimators=300,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
        res = evaluate_raw_estimator_3way(rare_est, X_train, Y_train)
        selection_log["a_v3_4_rare_expert_tuning"].append(
            {
                "eta": eta,
                "internal_score": res["internal_score"],
                "score_breakdown": res["score_breakdown"],
            }
        )
        print(_format_log_line(f"A_v3_4_rare(eta={eta})", res, time.time() - t0), flush=True)
        if best_rare_res is None or res["internal_score"] > best_rare_res["internal_score"]:
            best_rare_res = res
            best_rare_eta = eta
            best_rare_est = rare_est

    assert best_rare_res is not None
    ablation_models.append(
        (
            "A_v3_4_rare_expert",
            "V3-4-RareExpert",
            f"RareExpertBlendForest(eta={best_rare_eta}, balanced_subsample RF on 5 rare targets)",
            best_rare_est,
            best_rare_res,
            None,
        )
    )

    accept_rare = bool(
        best_rare_res["internal_score"] > best_uncal_res["internal_score"] + 1e-5
        and best_rare_res["score_breakdown"]["gcv5_comp"] >= best_uncal_res["score_breakdown"]["gcv5_comp"] - 0.005
        and best_rare_res["score_breakdown"]["htm_comp"] >= best_uncal_res["score_breakdown"]["htm_comp"] - 0.005
    )
    if accept_rare:
        best_uncal_name = "A_v3_4_rare_expert"
        best_uncal_est = best_rare_est
        best_uncal_res = best_rare_res
        base_state["use_rare_expert"] = True
        base_state["rare_eta"] = float(best_rare_eta)
    else:
        base_state["use_rare_expert"] = False
        base_state["rare_eta"] = float(best_rare_eta)

    selection_log["stage_decisions"].append(
        {
            "stage": "A_v3_4_rare_expert",
            "accepted": accept_rare,
            "best_eta": float(best_rare_eta),
            "rare_score": float(best_rare_res["internal_score"]),
            "prev_uncal_score": float(best_uncal_res["internal_score"]),
            "best_uncal_model": best_uncal_name,
        }
    )

    # ------------------------------------------------------------------
    # Step 5: A_v3_5_calibrated (Nested Inner-CV RegimeAwareCalibrator)
    # ------------------------------------------------------------------
    print("\n--- Step 5: Nested Inner-CV RegimeAwareCalibrator Screening ---", flush=True)
    t0 = time.time()
    nested_cache = _collect_nested_raw_oofs(
        best_uncal_est,
        X_train,
        Y_train,
        n_outer_splits=N_CV_FOLDS,
        n_inner_splits=3,
        seed=RANDOM_SEED,
    )
    print(f"  Collected nested inner-CV raw OOFs in {time.time()-t0:.1f}s", flush=True)

    cal_candidates: list[dict[str, Any]] = [
        {"method": "regime_threshold", "reg_lambda": 0.05, "min_support": 8, "rescue_floor": None},
        {"method": "regime_threshold", "reg_lambda": 0.10, "min_support": 8, "rescue_floor": 0.35},
        {"method": "regime_threshold", "reg_lambda": 0.15, "min_support": 8, "rescue_floor": 0.40},
        {"method": "logit_bias_shrink", "reg_lambda": 0.05, "min_support": 8, "rescue_floor": None},
        {"method": "logit_bias_shrink", "reg_lambda": 0.10, "min_support": 8, "rescue_floor": 0.35},
        {"method": "logit_bias_shrink", "reg_lambda": 0.15, "min_support": 8, "rescue_floor": 0.40},
    ]

    best_cal_cfg: dict[str, Any] | None = None
    best_cal_cache_score = -1.0
    for c_cfg in cal_candidates:
        cal_tmpl = RegimeAwareCalibrator(
            method=c_cfg["method"],
            reg_lambda=float(c_cfg["reg_lambda"]),
            min_support=int(c_cfg["min_support"]),
            rescue_floor=c_cfg["rescue_floor"],
            enable_regime_mask=True,
        )
        c_res = _eval_calibrator_on_nested_cache(cal_tmpl, nested_cache, X_train, Y_train)
        selection_log["a_v3_5_calibration_tuning"].append(
            {
                **c_cfg,
                "internal_score": c_res["internal_score"],
                "score_breakdown": c_res["score_breakdown"],
            }
        )
        print(
            f"  [CalGrid {c_cfg['method']} lam={c_cfg['reg_lambda']} rf={c_cfg['rescue_floor']}] "
            f"score={c_res['internal_score']:.4f} (cv5={c_res['score_breakdown']['cv5_comp']:.4f}, "
            f"gcv5={c_res['score_breakdown']['gcv5_comp']:.4f}, htm={c_res['score_breakdown']['htm_comp']:.4f})",
            flush=True,
        )
        if c_res["internal_score"] > best_cal_cache_score:
            best_cal_cache_score = float(c_res["internal_score"])
            best_cal_cfg = dict(c_cfg)

    assert best_cal_cfg is not None
    t0 = time.time()
    best_cal_tmpl = RegimeAwareCalibrator(
        method=best_cal_cfg["method"],
        reg_lambda=float(best_cal_cfg["reg_lambda"]),
        min_support=int(best_cal_cfg["min_support"]),
        rescue_floor=best_cal_cfg["rescue_floor"],
        enable_regime_mask=True,
    )
    a_v3_5_res = evaluate_3way_internal_cv_calibrated(
        best_uncal_est,
        X_train,
        Y_train,
        calibrator_template=best_cal_tmpl,
        feature_engineer=None,
        n_outer_splits=N_CV_FOLDS,
        n_inner_splits=3,
        seed=RANDOM_SEED,
    )
    print(_format_log_line("A_v3_5_calibrated", a_v3_5_res, time.time() - t0), flush=True)
    ablation_models.append(
        (
            "A_v3_5_calibrated",
            "V3-5-Calibrated",
            f"Nested-CV RegimeAwareCalibrator({best_cal_cfg}) on {best_uncal_name}",
            best_uncal_est,
            a_v3_5_res,
            a_v3_5_res["full_calibrator"],
        )
    )

    uncal_bd = best_uncal_res["score_breakdown"]
    cal_bd = a_v3_5_res["score_breakdown"]
    cal_accepted = bool(
        cal_bd["internal_score"] > uncal_bd["internal_score"] + 1e-6
        and cal_bd["gcv5_comp"] >= uncal_bd["gcv5_comp"] - 1e-6
        and cal_bd["htm_comp"] >= uncal_bd["htm_comp"] - 1e-6
    )

    if cal_accepted:
        winning_model_name = "A_v3_5_calibrated"
        winning_est = best_uncal_est
        winning_res = a_v3_5_res
        winning_calibrator: RegimeAwareCalibrator | None = a_v3_5_res["full_calibrator"]
    else:
        winning_model_name = best_uncal_name
        winning_est = best_uncal_est
        winning_res = best_uncal_res
        winning_calibrator = None

    selection_log["stage_decisions"].append(
        {
            "stage": "A_v3_5_calibrated",
            "calibrator_accepted": cal_accepted,
            "calibrator_config": best_cal_cfg,
            "cal_internal_score": float(cal_bd["internal_score"]),
            "uncal_internal_score": float(uncal_bd["internal_score"]),
            "cal_gcv5_comp": float(cal_bd["gcv5_comp"]),
            "uncal_gcv5_comp": float(uncal_bd["gcv5_comp"]),
            "cal_htm_comp": float(cal_bd["htm_comp"]),
            "uncal_htm_comp": float(uncal_bd["htm_comp"]),
            "final_winning_model": winning_model_name,
        }
    )

    ablation_models.append(
        (
            "A_v3_best",
            "V3-Winner",
            f"Winning Direction A V3 model ({winning_model_name})",
            winning_est,
            winning_res,
            winning_calibrator,
        )
    )

    # ------------------------------------------------------------------
    # Save Selection Log & Best Config STRICTLY BEFORE Blind Evaluation
    # ------------------------------------------------------------------
    best_config: dict[str, Any] = {
        "winning_model": winning_model_name,
        "best_uncalibrated_model": best_uncal_name,
        "calibrator_accepted": cal_accepted,
        "r2_anchor_internal_score": float(r2_anchor_res["internal_score"]),
        "winning_internal_score": float(winning_res["internal_score"]),
        "internal_score_gain_vs_r2": float(
            winning_res["internal_score"] - r2_anchor_res["internal_score"]
        ),
        "selected_phys": active_phys,
        "screened_v3_phys": v3_selected_phys,
        "state": {
            **base_state,
            "selected_phys": active_phys,
            "calibrator_config": {**best_cal_cfg, "n_inner_splits": 3},
        },
        "calibrator_config": {**best_cal_cfg, "n_inner_splits": 3},
        "internal_metrics": {
            "train_cv5": winning_res["train_cv5"],
            "train_group_cv5": winning_res["train_group_cv5"],
            "ht_masked_a354": winning_res["ht_masked_a354"],
            "ht_masked_600": winning_res["ht_masked_600"],
        },
    }

    _assert_no_blind_keys(selection_log, "selection_log")
    _assert_no_blind_keys(best_config, "best_config")

    save_json(selection_log, OUTPUTS_DIR / "v3_direction_a_selection_log.json")
    save_json(best_config, OUTPUTS_DIR / "v3_direction_a_best_config.json")
    print(
        f"\nSaved selection log & best config BEFORE blind eval: winner={winning_model_name} "
        f"(internal_score={winning_res['internal_score']:.4f} vs R2={r2_anchor_res['internal_score']:.4f})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Blind Evaluation on Test-151 & Gen-29 + Save OOF .npz Artifacts
    # ------------------------------------------------------------------
    summary_rows: list[dict[str, Any]] = []
    json_records: list[dict[str, Any]] = []
    seed42_blind_cache: dict[str, dict[str, Any]] = {}

    print("\n--- Final Blind Evaluation (Test-151 & Gen-29) ---", flush=True)
    for name, axis, desc, est_tmpl, int_res, cal_obj in ablation_models:
        blind_res = evaluate_blind_splits(
            est_tmpl,
            X_train,
            Y_train,
            X_test,
            Y_test,
            X_gen,
            Y_gen,
            fitted_calibrator=cal_obj,
        )
        save_v3_oof_npz(name, int_res, blind_res)
        seed42_blind_cache[name] = blind_res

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
                        "axis": axis,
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
                "axis": axis,
                "description": desc,
                "internal_score": int_res["internal_score"],
                "score_breakdown": int_res["score_breakdown"],
                "splits": all_splits,
            }
        )
        te = blind_res["test_151"]
        ge = blind_res["gen_29"]
        print(
            f"[Blind] {name:<24s} | int={int_res['internal_score']:.4f} | "
            f"Test151(acc={te['subset_accuracy']:.4f}, micro={te['micro_f1']:.4f}, macro_p={te['macro_f1_present']:.4f}) | "
            f"Gen29(acc={ge['subset_accuracy']:.4f}, micro={ge['micro_f1']:.4f}, macro_p={ge['macro_f1_present']:.4f}, pr_p={ge['macro_pr_auc_present']:.4f})",
            flush=True,
        )

    ablation_df = pd.DataFrame(summary_rows)
    ablation_df.to_csv(OUTPUTS_DIR / "v3_direction_a_ablations.csv", index=False, encoding="utf-8")
    save_json(
        {"best_config": best_config, "ablations": json_records},
        OUTPUTS_DIR / "v3_direction_a_ablations.json",
    )

    # ------------------------------------------------------------------
    # MultiSeed-5 Evaluation (Per-Seed Re-Screening inside 80% X_tr)
    # ------------------------------------------------------------------
    print("\n--- Running Direction A V3 MultiSeed-5 Evaluation ---", flush=True)
    ms_df = run_multiseed_v3(
        best_cfg=best_config,
        X_raw=X_raw,
        Y=Y,
        X_gen=X_gen,
        Y_gen=Y_gen,
        seed42_phys=v3_selected_phys,
        seed42_blind_cache=seed42_blind_cache,
    )
    ms_df.to_csv(OUTPUTS_DIR / "v3_direction_a_multiseed.csv", index=False, encoding="utf-8")

    ms_summary = ms_df[ms_df["seed"].isin(["mean", "std"])]
    for model_name in ms_df["model"].unique():
        for split_tag in ("test_20pct", "gen_29"):
            sub = ms_summary[
                (ms_summary["model"] == model_name) & (ms_summary["split"] == split_tag)
            ]
            mean_r = sub[sub["seed"] == "mean"].iloc[0]
            std_r = sub[sub["seed"] == "std"].iloc[0]
            print(
                f"[MultiSeed-5] {model_name:<24s} | {split_tag:<10s} | "
                f"acc={mean_r['subset_accuracy']:.4f}+/-{std_r['subset_accuracy']:.4f}, "
                f"micro={mean_r['micro_f1']:.4f}+/-{std_r['micro_f1']:.4f}, "
                f"macro_p={mean_r['macro_f1_present']:.4f}+/-{std_r['macro_f1_present']:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()

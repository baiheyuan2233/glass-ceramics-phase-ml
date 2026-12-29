"""Direction B Experiment Runner: GPU SOTA Models, 3-Way Internal CV & MultiSeed-5."""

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
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.multioutput import MultiOutputClassifier

from src.config import MULTI_SEEDS, OUTPUTS_DIR, RANDOM_SEED, TARGET_COLS
from src.data_utils import (
    SafeBinaryEstimator,
    get_canonical_split,
    load_generalization_dataset,
    load_merged_dataset,
)
from src.direction_a_models import HTDropoutWrapper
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
    screen_minphys_features_groupcv,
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

DEFAULT_MINPHYS_COLS: list[str] = [
    "optical_basicity",
    "ratio_SiO2_Al2O3_mol",
    "non_las_oxides_mol",
    "nbo_t",
    "delta_T",
]


class _SampleWeightSafeBinaryEstimator(SafeBinaryEstimator):
    """SafeBinaryEstimator exposing explicit ``sample_weight=None`` for MultiOutputClassifier."""

    def fit(self, X: Any, y: Any, sample_weight: np.ndarray | None = None, **fit_params: Any) -> "_SampleWeightSafeBinaryEstimator":
        if sample_weight is not None:
            return super().fit(X, y, sample_weight=sample_weight, **fit_params)  # type: ignore[return-value]
        return super().fit(X, y, **fit_params)  # type: ignore[return-value]


def _load_a2_selected_phys() -> list[str]:
    cfg_path = OUTPUTS_DIR / "direction_a_best_config.json"
    if cfg_path.exists():
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            phys = data.get("a2_base", {}).get("selected_phys")
            if isinstance(phys, list) and len(phys) > 0:
                return [str(c) for c in phys]
        except Exception:
            pass
    return list(DEFAULT_MINPHYS_COLS)


def _make_fe_v2(
    feature_set: str,
    selected_phys: list[str] | None = None,
    screen_with_groupcv: bool = False,
) -> GlassCeramicFeatureEngineerV2:
    if feature_set == "wt_norm_31_minphys":
        return GlassCeramicFeatureEngineerV2(
            feature_set="wt_norm_31_minphys",
            screen_with_groupcv=screen_with_groupcv,
            selected_phys_features=None if screen_with_groupcv else selected_phys,
            screening_n_estimators=100,
        )
    return GlassCeramicFeatureEngineerV2(feature_set=feature_set)  # type: ignore[arg-type]


def evaluate_raw_estimator_3way(
    estimator_template: Any,
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Run leak-free 3-way internal CV (Train-CV-5, Train-GroupCV-5, HT-Masked-CV).

    Reuses Train-CV-5 fold-fitted models to evaluate HT-Masked-CV validation folds,
    avoiding duplicate GPU fits.
    """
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


def save_direction_b_oof_npz(
    name: str,
    internal_res: dict[str, Any],
    blind_res: dict[str, Any],
) -> Path:
    """Save OOF (CV5, GroupCV5, HT-Masked), Test-151, and Gen-29 probabilities."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUTS_DIR / f"direction_b_oof_{name}.npz"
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


def _build_gbdt_models(selected_phys: list[str], screen_with_groupcv: bool = False) -> dict[str, Any]:
    fe_mp = _make_fe_v2("wt_norm_31_minphys", selected_phys, screen_with_groupcv=screen_with_groupcv)

    et_core = ExtraTreesClassifier(
        n_estimators=300,
        max_features="sqrt",
        min_samples_leaf=1,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    cat_core = MultiOutputClassifier(
        _SampleWeightSafeBinaryEstimator(
            CatBoostClassifier(
                iterations=400,
                depth=6,
                learning_rate=0.05,
                l2_leaf_reg=5.0,
                random_seed=RANDOM_SEED,
                verbose=0,
                thread_count=4,
            )
        ),
        n_jobs=1,
    )
    lgb_core = MultiOutputClassifier(
        _SampleWeightSafeBinaryEstimator(
            LGBMClassifier(
                n_estimators=300,
                max_depth=6,
                num_leaves=31,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=2.0,
                min_child_samples=5,
                random_state=RANDOM_SEED,
                verbose=-1,
                n_jobs=1,
            )
        ),
        n_jobs=1,
    )

    return {
        "B5_ExtraTrees_v2": HTDropoutWrapper(
            base_estimator=et_core,
            feature_engineer=clone(fe_mp),
            p_drop=0.20,
            copy_weight=0.5,
            comp_weight_alpha=0.5,
            use_sample_weight=True,
            random_state=RANDOM_SEED,
        ),
        "B6_CatBoost_v2": HTDropoutWrapper(
            base_estimator=cat_core,
            feature_engineer=clone(fe_mp),
            p_drop=0.20,
            copy_weight=0.5,
            comp_weight_alpha=0.5,
            use_sample_weight=True,
            random_state=RANDOM_SEED,
        ),
        "B7_LightGBM_v2": HTDropoutWrapper(
            base_estimator=lgb_core,
            feature_engineer=clone(fe_mp),
            p_drop=0.20,
            copy_weight=0.5,
            comp_weight_alpha=0.5,
            use_sample_weight=True,
            random_state=RANDOM_SEED,
        ),
    }


def _build_multiseed_models_for_phys(
    selected_phys: list[str],
    best_tabpfn_cfg: dict[str, Any],
    best_tabicl_fe_mode: str,
    winner_name: str,
) -> dict[str, Any]:
    fe_tabpfn = _make_fe_v2(best_tabpfn_cfg["fe_mode"], selected_phys, screen_with_groupcv=False)
    fe_tabicl = _make_fe_v2(best_tabicl_fe_mode, selected_phys, screen_with_groupcv=False)
    fe_minphys = _make_fe_v2("wt_norm_31_minphys", selected_phys, screen_with_groupcv=False)
    gbdt_ms = _build_gbdt_models(selected_phys, screen_with_groupcv=False)

    models: dict[str, Any] = {
        "B1_TabPFN_v2": build_tabpfn_v2_multilabel(
            device="cuda",
            feature_engineer=fe_tabpfn,
            ht_dropout_p=float(best_tabpfn_cfg["ht_dropout_p"]),
            n_estimators="auto",
            random_state=RANDOM_SEED,
        ),
        "B2_TabICL_v2_MO": build_tabicl_v2_multilabel(
            device="cuda",
            feature_engineer=fe_tabicl,
            ht_dropout_p=0.20,
            kv_cache=True,
            n_estimators=8,
            random_state=RANDOM_SEED,
        ),
        "B3_RealMLP_TD": build_realmlp_td_multilabel(
            device="cuda",
            feature_engineer=clone(fe_minphys),
            ht_dropout_p=0.20,
            random_state=RANDOM_SEED,
        ),
        "B4_TabM_D": build_tabm_d_multilabel(
            device="cuda",
            feature_engineer=clone(fe_minphys),
            ht_dropout_p=0.20,
            val_metric_name="cross_entropy",
            random_state=RANDOM_SEED,
        ),
        "B5_ExtraTrees_v2": gbdt_ms["B5_ExtraTrees_v2"],
        "B6_CatBoost_v2": gbdt_ms["B6_CatBoost_v2"],
        "B7_LightGBM_v2": gbdt_ms["B7_LightGBM_v2"],
    }
    if winner_name == "B2_TabICL_v2_LP23" or winner_name not in models:
        tabicl_lp23_core = build_tabicl_v2_lp23(
            device="cuda",
            feature_engineer=None,
            lam=0.60,
            empty_conf_thresh=0.50,
            random_state=RANDOM_SEED,
            n_estimators=8,
        )
        models["B2_TabICL_v2_LP23"] = HTDropoutWrapper(
            base_estimator=tabicl_lp23_core,
            feature_engineer=clone(fe_tabicl),
            p_drop=0.20,
            use_sample_weight=False,
            random_state=RANDOM_SEED,
        )
    return models


def run_multiseed_direction_b(
    model_names: list[str],
    best_tabpfn_cfg: dict[str, Any],
    best_tabicl_fe_mode: str,
    winner_name: str,
    X_raw: pd.DataFrame,
    Y: pd.DataFrame,
    X_gen: pd.DataFrame,
    Y_gen: pd.DataFrame,
    seed42_blind_cache: dict[str, dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Run MultiSeed-5 ([42, 0, 1, 2024, 2025]) refitting inside each 80% split."""
    rows: list[dict[str, Any]] = []
    for seed in MULTI_SEEDS:
        X_tr, X_te, Y_tr, Y_te = get_canonical_split(X_raw, Y, random_state=int(seed))
        if int(seed) == RANDOM_SEED and seed42_blind_cache:
            seed_models = None
            seed_phys = []
        else:
            screen_res = screen_minphys_features_groupcv(
                X_tr, Y_tr, n_estimators=100, random_state=int(seed), n_jobs=1
            )
            seed_phys = list(screen_res["selected_features"])
            seed_models = _build_multiseed_models_for_phys(
                seed_phys, best_tabpfn_cfg, best_tabicl_fe_mode, winner_name
            )
        print(f"  [MultiSeed seed={seed}] phys={seed_phys or 'cached_seed42'}", flush=True)

        for model_name in model_names:
            t0 = time.time()
            if int(seed) == RANDOM_SEED and seed42_blind_cache and model_name in seed42_blind_cache:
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
                f"    seed={seed} {model_name:<18s} | Test(acc={m_te['subset_accuracy']:.4f}) "
                f"Gen(acc={m_gen['subset_accuracy']:.4f}) [{time.time()-t0:.1f}s]",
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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Direction B Experiment Runner")
    parser.add_argument(
        "--multiseed-only",
        action="store_true",
        help="Skip Steps 1-3 using saved direction_b_best_config.json and direction_b_results.json",
    )
    args = parser.parse_args(argv)

    warnings.filterwarnings("ignore", category=UserWarning)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    _, X_raw, Y = load_merged_dataset()
    _, X_gen, Y_gen = load_generalization_dataset()
    X_train, X_test, Y_train, Y_test = get_canonical_split(X_raw, Y)
    selected_phys = _load_a2_selected_phys()

    if args.multiseed_only:
        best_cfg = json.loads(
            (OUTPUTS_DIR / "direction_b_best_config.json").read_text(encoding="utf-8")
        )
        res_json = json.loads(
            (OUTPUTS_DIR / "direction_b_results.json").read_text(encoding="utf-8")
        )
        best_tabpfn_cfg = best_cfg["tabpfn_selected_config"]
        best_tabicl_fe_mode = best_cfg["tabicl_selected_fe_mode"]
        winner_name = best_cfg["winning_model"]
        blind_results_map = {
            rec["model"]: {
                "test_151": rec["splits"]["test_151"],
                "gen_29": rec["splits"]["gen_29"],
            }
            for rec in res_json["models"]
        }
        ms_names = [
            "B1_TabPFN_v2",
            "B2_TabICL_v2_MO",
            "B3_RealMLP_TD",
            "B4_TabM_D",
            "B5_ExtraTrees_v2",
            "B6_CatBoost_v2",
            "B7_LightGBM_v2",
        ]
        if winner_name not in ms_names:
            ms_names.append(winner_name)

        print("\n--- [4/4] Running Direction B MultiSeed-5 Evaluation (--multiseed-only) ---", flush=True)
        ms_df = run_multiseed_direction_b(
            ms_names,
            best_tabpfn_cfg,
            best_tabicl_fe_mode,
            winner_name,
            X_raw,
            Y,
            X_gen,
            Y_gen,
            seed42_blind_cache=blind_results_map,
        )
        ms_df.to_csv(OUTPUTS_DIR / "direction_b_multiseed.csv", index=False, encoding="utf-8")
        ms_summary = ms_df[ms_df["seed"].isin(["mean", "std"])]
        for model_name in ms_names:
            for split_tag in ("test_20pct", "gen_29"):
                sub = ms_summary[
                    (ms_summary["model"] == model_name) & (ms_summary["split"] == split_tag)
                ]
                mean_r = sub[sub["seed"] == "mean"].iloc[0]
                std_r = sub[sub["seed"] == "std"].iloc[0]
                print(
                    f"[MultiSeed-5] {model_name:<18s} | {split_tag:<10s} | "
                    f"acc={mean_r['subset_accuracy']:.4f}±{std_r['subset_accuracy']:.4f}, "
                    f"micro={mean_r['micro_f1']:.4f}±{std_r['micro_f1']:.4f}, "
                    f"macro_p={mean_r['macro_f1_present']:.4f}±{std_r['macro_f1_present']:.4f}",
                    flush=True,
                )
        return

    print(
        f"Direction B start: Train={len(X_train)}, Test={len(X_test)}, Gen={len(X_gen)}, "
        f"min_phys={selected_phys}",
        flush=True,
    )

    selection_log: dict[str, Any] = {
        "selected_phys_from_train600": selected_phys,
        "tabpfn_ablations": [],
        "tabicl_mo_ablations": [],
        "candidate_internal_ranking": [],
    }

    # ------------------------------------------------------------------
    # Step 1: B1_TabPFN_v2 internal 3-way CV ablation (fe_mode x ht_dropout_p)
    # ------------------------------------------------------------------
    print("\n--- [1/4] B1_TabPFN_v2 Internal 3-Way CV Ablation ---", flush=True)
    best_tabpfn_cfg: dict[str, Any] | None = None
    best_tabpfn_score = -1.0

    for fe_mode in ("wt_norm_31_regime", "wt_norm_31_minphys"):
        for p_drop in (0.0, 0.20):
            tag = f"{fe_mode}_drop{int(round(p_drop * 100))}"
            t0 = time.time()
            fe = _make_fe_v2(fe_mode, selected_phys, screen_with_groupcv=False)
            est = build_tabpfn_v2_multilabel(
                device="cuda",
                feature_engineer=fe,
                ht_dropout_p=p_drop,
                n_estimators=4,
                random_state=RANDOM_SEED,
            )
            res = evaluate_raw_estimator_3way(est, X_train, Y_train)
            elapsed = time.time() - t0
            rec = {
                "config": tag,
                "fe_mode": fe_mode,
                "ht_dropout_p": p_drop,
                "n_estimators": 4,
                "internal_score": res["internal_score"],
                "score_breakdown": res["score_breakdown"],
                "elapsed_sec": round(elapsed, 2),
            }
            selection_log["tabpfn_ablations"].append(rec)
            print(
                f"  TabPFN[{tag:<24s}] internal={res['internal_score']:.4f} "
                f"(cv5={res['score_breakdown']['cv5_comp']:.4f}, "
                f"gcv5={res['score_breakdown']['gcv5_comp']:.4f}, "
                f"htm={res['score_breakdown']['htm_comp']:.4f}) [{elapsed:.1f}s]",
                flush=True,
            )
            if res["internal_score"] > best_tabpfn_score:
                best_tabpfn_score = res["internal_score"]
                best_tabpfn_cfg = {"fe_mode": fe_mode, "ht_dropout_p": p_drop}

    assert best_tabpfn_cfg is not None
    print(f"Selected B1_TabPFN_v2 config (n_estimators=auto): {best_tabpfn_cfg}", flush=True)

    # ------------------------------------------------------------------
    # Step 2: B2_TabICL_v2_MO internal 3-way CV feature check (regime vs minphys)
    # ------------------------------------------------------------------
    print("\n--- [2/4] B2_TabICL_v2_MO Internal 3-Way CV Feature Check ---", flush=True)
    best_tabicl_fe_mode = "wt_norm_31_minphys"
    best_tabicl_score = -1.0
    tabicl_cached_res: dict[str, tuple[Any, dict[str, Any]]] = {}

    for fe_mode in ("wt_norm_31_regime", "wt_norm_31_minphys"):
        t0 = time.time()
        fe = _make_fe_v2(fe_mode, selected_phys, screen_with_groupcv=False)
        est = build_tabicl_v2_multilabel(
            device="cuda",
            feature_engineer=fe,
            ht_dropout_p=0.20,
            kv_cache=True,
            n_estimators=8,
            random_state=RANDOM_SEED,
        )
        res = evaluate_raw_estimator_3way(est, X_train, Y_train)
        elapsed = time.time() - t0
        tabicl_cached_res[fe_mode] = (est, res)
        selection_log["tabicl_mo_ablations"].append(
            {
                "fe_mode": fe_mode,
                "ht_dropout_p": 0.20,
                "internal_score": res["internal_score"],
                "score_breakdown": res["score_breakdown"],
                "elapsed_sec": round(elapsed, 2),
            }
        )
        print(
            f"  TabICL-MO[{fe_mode:<19s}] internal={res['internal_score']:.4f} "
            f"(cv5={res['score_breakdown']['cv5_comp']:.4f}, "
            f"gcv5={res['score_breakdown']['gcv5_comp']:.4f}, "
            f"htm={res['score_breakdown']['htm_comp']:.4f}) [{elapsed:.1f}s]",
            flush=True,
        )
        if res["internal_score"] > best_tabicl_score:
            best_tabicl_score = res["internal_score"]
            best_tabicl_fe_mode = fe_mode

    # ------------------------------------------------------------------
    # Step 3: Canonical Evaluation of All Direction B Models + Incremental OOF Saves
    # ------------------------------------------------------------------
    print("\n--- [3/4] Full Direction B Internal 3-Way CV & Blind Evaluation ---", flush=True)

    fe_tabpfn = _make_fe_v2(best_tabpfn_cfg["fe_mode"], selected_phys, screen_with_groupcv=False)
    fe_tabicl = _make_fe_v2(best_tabicl_fe_mode, selected_phys, screen_with_groupcv=False)
    fe_minphys = _make_fe_v2("wt_norm_31_minphys", selected_phys, screen_with_groupcv=False)

    gbdt_models = _build_gbdt_models(selected_phys, screen_with_groupcv=False)

    tabicl_lp23_core = build_tabicl_v2_lp23(
        device="cuda",
        feature_engineer=None,
        lam=0.60,
        empty_conf_thresh=0.50,
        random_state=RANDOM_SEED,
        n_estimators=8,
    )
    tabicl_lp23_wrapped = HTDropoutWrapper(
        base_estimator=tabicl_lp23_core,
        feature_engineer=clone(fe_tabicl),
        p_drop=0.20,
        use_sample_weight=False,
        random_state=RANDOM_SEED,
    )

    direction_b_specs: list[tuple[str, str, str, Any, dict[str, Any] | None]] = [
        (
            "B1_TabPFN_v2",
            "Foundation-ICL",
            f"TabPFN v2 ({best_tabpfn_cfg['fe_mode']}, ht_drop={best_tabpfn_cfg['ht_dropout_p']}, n_est=auto)",
            build_tabpfn_v2_multilabel(
                device="cuda",
                feature_engineer=fe_tabpfn,
                ht_dropout_p=float(best_tabpfn_cfg["ht_dropout_p"]),
                n_estimators="auto",
                random_state=RANDOM_SEED,
            ),
            None,
        ),
        (
            "B2_TabICL_v2_MO",
            "Foundation-ICL",
            f"TabICL v2 MultiOutput ({best_tabicl_fe_mode}, ht_drop=0.20, kv_cache=True)",
            tabicl_cached_res[best_tabicl_fe_mode][0],
            tabicl_cached_res[best_tabicl_fe_mode][1],
        ),
        (
            "B2_TabICL_v2_LP23",
            "Foundation-ICL-LP",
            f"TabICL v2 23-Class LP Hybrid ({best_tabicl_fe_mode}, ht_drop=0.20)",
            tabicl_lp23_wrapped,
            None,
        ),
        (
            "B3_RealMLP_TD",
            "DeepTabular",
            "pytabkit RealMLP-TD (wt_norm_31_minphys, ht_drop=0.20, RareClassGuarded)",
            build_realmlp_td_multilabel(
                device="cuda",
                feature_engineer=clone(fe_minphys),
                ht_dropout_p=0.20,
                random_state=RANDOM_SEED,
            ),
            None,
        ),
        (
            "B4_TabM_D",
            "DeepTabular",
            "pytabkit TabM-D (wt_norm_31_minphys, ht_drop=0.20, cross_entropy val, RareClassGuarded)",
            build_tabm_d_multilabel(
                device="cuda",
                feature_engineer=clone(fe_minphys),
                ht_dropout_p=0.20,
                val_metric_name="cross_entropy",
                random_state=RANDOM_SEED,
            ),
            None,
        ),
        (
            "B5_ExtraTrees_v2",
            "Regularized-Tree",
            "ExtraTrees-300 (wt_norm_31_minphys, ht_drop=0.20, comp_weight=0.5)",
            gbdt_models["B5_ExtraTrees_v2"],
            None,
        ),
        (
            "B6_CatBoost_v2",
            "GBDT",
            "CatBoost-400 (wt_norm_31_minphys, ht_drop=0.20, comp_weight=0.5)",
            gbdt_models["B6_CatBoost_v2"],
            None,
        ),
        (
            "B7_LightGBM_v2",
            "GBDT",
            "LightGBM-300 (wt_norm_31_minphys, ht_drop=0.20, comp_weight=0.5)",
            gbdt_models["B7_LightGBM_v2"],
            None,
        ),
    ]

    summary_rows: list[dict[str, Any]] = []
    json_records: list[dict[str, Any]] = []
    internal_results_map: dict[str, dict[str, Any]] = {}
    blind_results_map: dict[str, dict[str, Any]] = {}
    templates_map: dict[str, Any] = {}

    for name, family, desc, est_tmpl, precomputed_int in direction_b_specs:
        t0 = time.time()
        int_res = (
            precomputed_int
            if precomputed_int is not None
            else evaluate_raw_estimator_3way(est_tmpl, X_train, Y_train)
        )
        blind_res = evaluate_blind_splits(
            est_tmpl, X_train, Y_train, X_test, Y_test, X_gen, Y_gen
        )
        save_direction_b_oof_npz(name, int_res, blind_res)
        elapsed = time.time() - t0

        internal_results_map[name] = int_res
        blind_results_map[name] = blind_res
        templates_map[name] = est_tmpl

        selection_log["candidate_internal_ranking"].append(
            {
                "model": name,
                "family": family,
                "description": desc,
                "internal_score": int_res["internal_score"],
                "score_breakdown": int_res["score_breakdown"],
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
                    name,
                    split_name,
                    metrics,
                    extra={
                        "family": family,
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
                "family": family,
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
            f"[{name:<18s}] int={int_res['internal_score']:.4f} "
            f"(cv5={int_res['score_breakdown']['cv5_comp']:.4f}, "
            f"gcv5={int_res['score_breakdown']['gcv5_comp']:.4f}, "
            f"htm={int_res['score_breakdown']['htm_comp']:.4f}) | "
            f"Test151(acc={te['subset_accuracy']:.4f}, micro={te['micro_f1']:.4f}, macro_p={te['macro_f1_present']:.4f}) | "
            f"Gen29(acc={ge['subset_accuracy']:.4f}, micro={ge['micro_f1']:.4f}, macro_p={ge['macro_f1_present']:.4f}) [{elapsed:.1f}s]",
            flush=True,
        )

    # Select winning Direction B model strictly by internal_score (no Test-151 / Gen-29 peeking)
    ranking_sorted = sorted(
        selection_log["candidate_internal_ranking"],
        key=lambda r: r["internal_score"],
        reverse=True,
    )
    winner_name = ranking_sorted[0]["model"]
    winner_int = internal_results_map[winner_name]

    best_config = {
        "winning_model": winner_name,
        "winning_internal_score": float(winner_int["internal_score"]),
        "score_breakdown": winner_int["score_breakdown"],
        "tabpfn_selected_config": best_tabpfn_cfg,
        "tabicl_selected_fe_mode": best_tabicl_fe_mode,
        "selected_phys": selected_phys,
        "internal_ranking": ranking_sorted,
        "internal_metrics": {
            "train_cv5": winner_int["train_cv5"],
            "train_group_cv5": winner_int["train_group_cv5"],
            "ht_masked_a354": winner_int["ht_masked_a354"],
            "ht_masked_600": winner_int["ht_masked_600"],
        },
    }

    pd.DataFrame(summary_rows).to_csv(
        OUTPUTS_DIR / "direction_b_results.csv", index=False, encoding="utf-8"
    )
    save_json(selection_log, OUTPUTS_DIR / "direction_b_selection_log.json")
    save_json(best_config, OUTPUTS_DIR / "direction_b_best_config.json")
    save_json(
        {"best_config": best_config, "models": json_records},
        OUTPUTS_DIR / "direction_b_results.json",
    )

    # ------------------------------------------------------------------
    # Step 4: MultiSeed-5 Evaluation across Key Direction B Families
    # (Re-screening min_phys strictly inside each seed's 80% train split)
    # ------------------------------------------------------------------
    print("\n--- [4/4] Running Direction B MultiSeed-5 Evaluation ---", flush=True)
    ms_names = [
        "B1_TabPFN_v2",
        "B2_TabICL_v2_MO",
        "B3_RealMLP_TD",
        "B4_TabM_D",
        "B5_ExtraTrees_v2",
        "B6_CatBoost_v2",
        "B7_LightGBM_v2",
    ]
    if winner_name not in ms_names:
        ms_names.append(winner_name)

    ms_df = run_multiseed_direction_b(
        ms_names,
        best_tabpfn_cfg,
        best_tabicl_fe_mode,
        winner_name,
        X_raw,
        Y,
        X_gen,
        Y_gen,
        seed42_blind_cache=blind_results_map,
    )
    ms_df.to_csv(OUTPUTS_DIR / "direction_b_multiseed.csv", index=False, encoding="utf-8")

    ms_summary = ms_df[ms_df["seed"].isin(["mean", "std"])]
    for model_name in ms_names:
        for split_tag in ("test_20pct", "gen_29"):
            sub = ms_summary[
                (ms_summary["model"] == model_name) & (ms_summary["split"] == split_tag)
            ]
            mean_r = sub[sub["seed"] == "mean"].iloc[0]
            std_r = sub[sub["seed"] == "std"].iloc[0]
            print(
                f"[MultiSeed-5] {model_name:<18s} | {split_tag:<10s} | "
                f"acc={mean_r['subset_accuracy']:.4f}±{std_r['subset_accuracy']:.4f}, "
                f"micro={mean_r['micro_f1']:.4f}±{std_r['micro_f1']:.4f}, "
                f"macro_p={mean_r['macro_f1_present']:.4f}±{std_r['macro_f1_present']:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()

"""Milestone M4: Conflicting-Label Diagnostic Controls, Unified Benchmark & Critical Audit."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import time
import warnings
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")

import numpy as np
import pandas as pd
import torch
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

from src.config import (
    COMPOSITION_COLS,
    DATA_GEN_PATH,
    DATA_MERGED_PATH,
    OUTPUTS_DIR,
    RANDOM_SEED,
    TARGET_COLS,
)
from src.data_controls import CONTROL_MODES, build_all_control_datasets
from src.data_utils import (
    get_canonical_split,
    load_generalization_dataset,
    load_merged_dataset,
)
from src.direction_a_models import HTDropoutWrapper, LabelPowersetHybridClassifier
from src.direction_b_models import (
    build_tabicl_v2_multilabel,
    clear_cuda_cache,
    make_tabicl_v2_classifier,
)
from src.features import GlassCeramicFeatureEngineer
from src.features_v2 import NON_LAS_COLS, GlassCeramicFeatureEngineerV2, compute_regime_flags
from src.metrics import (
    evaluate_multilabel,
    extract_positive_probs,
    metrics_to_summary_row,
    save_json,
)
from src.run_direction_a import _FeatureWrappedEstimator
from src.run_direction_b import _build_gbdt_models, _load_a2_selected_phys, _make_fe_v2
from src.run_stacking import (
    PerLabelLogitStacker,
    _build_a_combined_template,
    evaluate_stacker_nested_3way,
    fit_full_stacker_and_predict_blind,
    load_all_level1_archives,
)
from src.validation import get_train_cv5_splits

RARE_TAIL_PHASES: set[str] = {"Keatite", "LiAlSi3O8", "LiAlSi2O6", "KMK"}
POLYMORPH_PHASES: set[str] = {"β-quartz s.s.", "β-spodumene"}
CROSS_SPLIT_CONFLICT_TEST_INDICES: tuple[int, ...] = (31, 33, 39)
CROSS_SPLIT_CONFLICT_TRAIN_INDICES: tuple[int, ...] = (32, 34, 40)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _phases_str(vec: np.ndarray) -> str:
    active = [TARGET_COLS[j] for j, v in enumerate(vec) if int(v) == 1]
    return "; ".join(active) if active else "None"


def _evaluate_control_model(
    est_template: Any,
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame,
    X_test: pd.DataFrame,
    Y_test: pd.DataFrame,
    X_gen: pd.DataFrame,
    Y_gen: pd.DataFrame,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Evaluate an estimator on Train-CV-5, Test split, and Gen-29 strictly inside control."""
    cv5_splits = get_train_cv5_splits(X_train, Y_train, n_splits=5, seed=seed)
    n_train, n_targets = Y_train.shape
    oof_prob = np.zeros((n_train, n_targets), dtype=float)
    oof_pred = np.zeros((n_train, n_targets), dtype=int)

    for tr_idx, va_idx in cv5_splits:
        est = clone(est_template)
        est.fit(X_train.iloc[tr_idx], Y_train.iloc[tr_idx])
        oof_prob[va_idx] = extract_positive_probs(est, X_train.iloc[va_idx])
        oof_pred[va_idx] = np.asarray(est.predict(X_train.iloc[va_idx]), dtype=int)
        del est
        gc.collect()
        clear_cuda_cache()

    full_est = clone(est_template)
    full_est.fit(X_train, Y_train)
    test_prob = extract_positive_probs(full_est, X_test)
    test_pred = np.asarray(full_est.predict(X_test), dtype=int)
    gen_prob = extract_positive_probs(full_est, X_gen)
    gen_pred = np.asarray(full_est.predict(X_gen), dtype=int)
    del full_est
    gc.collect()
    clear_cuda_cache()

    return {
        "train_cv5": evaluate_multilabel(Y_train, oof_pred, Y_prob=oof_prob),
        "test_split": evaluate_multilabel(Y_test, test_pred, Y_prob=test_prob),
        "gen_29": evaluate_multilabel(Y_gen, gen_pred, Y_prob=gen_prob),
        "oof_prob": oof_prob,
        "oof_pred": oof_pred,
        "test_prob": test_prob,
        "test_pred": test_pred,
        "gen_prob": gen_prob,
        "gen_pred": gen_pred,
    }


def run_part_a_diagnostic_controls(
    X_raw: pd.DataFrame,
    Y_raw: pd.DataFrame,
    X_gen: pd.DataFrame,
    Y_gen: pd.DataFrame,
    selected_phys: list[str],
    device: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Part A: Run in-memory conflicting-label diagnostic controls."""
    print("\n=== Part A: In-Memory Conflicting-Label Diagnostic Controls ===", flush=True)
    controls = build_all_control_datasets(X_raw, Y_raw)
    gbdt_models = _build_gbdt_models(selected_phys, screen_with_groupcv=False)

    # Use kv_cache=False on the 13 binary marginal heads to stay under 2.3 GB VRAM
    # (mathematically equivalent to kv_cache=True without 13-head VRAM paging on 8 GB RTX 5060).
    lp_head = make_tabicl_v2_classifier(
        device=device,
        random_state=RANDOM_SEED,
        kv_cache=False,
        support_many_classes=True,
        n_estimators=8,
    )
    marg_head = build_tabicl_v2_multilabel(
        device=device,
        feature_engineer=None,
        ht_dropout_p=0.0,
        random_state=RANDOM_SEED,
        kv_cache=False,
        n_estimators=8,
    )
    tabicl_lp23_core = LabelPowersetHybridClassifier(
        lp_estimator=lp_head,
        marg_estimator=marg_head,
        feature_engineer=None,
        lam=0.60,
        threshold=0.5,
        empty_conf_thresh=0.50,
        random_state=RANDOM_SEED,
    )
    tabicl_lp23_wrapped = HTDropoutWrapper(
        base_estimator=tabicl_lp23_core,
        feature_engineer=_make_fe_v2("wt_norm_31_minphys", selected_phys, screen_with_groupcv=False),
        p_drop=0.20,
        use_sample_weight=False,
        random_state=RANDOM_SEED,
    )

    model_specs: list[tuple[str, Any]] = [
        (
            "A0_converged_rf",
            _FeatureWrappedEstimator(
                estimator=RandomForestClassifier(
                    n_estimators=200, max_features="sqrt", random_state=RANDOM_SEED, n_jobs=-1
                ),
                feature_engineer=GlassCeramicFeatureEngineer("active31"),
            ),
        ),
        (
            "A_combined_converged",
            _build_a_combined_template(selected_phys=selected_phys, screen_with_groupcv=False),
        ),
        ("B5_ExtraTrees_v2", gbdt_models["B5_ExtraTrees_v2"]),
        ("B2_TabICL_v2_LP23", tabicl_lp23_wrapped),
    ]

    summary_rows: list[dict[str, Any]] = []
    conflict_pair_records: list[dict[str, Any]] = []
    control_meta: dict[str, Any] = {}

    for mode in CONTROL_MODES:
        ctrl = controls[mode]
        meta = ctrl["metadata"]
        X_tr, X_te = ctrl["X_train"], ctrl["X_test"]
        Y_tr, Y_te = ctrl["Y_train"], ctrl["Y_test"]
        control_meta[mode] = {
            k: meta[k]
            for k in (
                "n_full_before",
                "n_full_after",
                "n_train",
                "n_test",
                "n_pairs_total",
                "n_pairs_reconciled",
                "n_rows_dropped",
                "untouched_test_preserved",
            )
        }
        print(
            f"\n[Control: {mode}] n_full={meta['n_full_after']}, "
            f"n_train={meta['n_train']}, n_test={meta['n_test']}, "
            f"reconciled={meta['n_pairs_reconciled']}, dropped={meta['n_rows_dropped']}",
            flush=True,
        )

        tr_pos_map = {int(orig_i): pos for pos, orig_i in enumerate(X_tr.index)}
        te_pos_map = {int(orig_i): pos for pos, orig_i in enumerate(X_te.index)}
        untouched_archives = load_all_level1_archives() if mode == "untouched" else {}

        for model_name, tmpl in model_specs:
            t0 = time.time()
            if mode == "untouched" and model_name in untouched_archives:
                arch = untouched_archives[model_name]
                oof_prob = np.asarray(arch["oof_prob_cv5"], dtype=float)
                oof_pred = np.asarray(arch["oof_pred_cv5"], dtype=int)
                test_prob = np.asarray(arch["test_prob"], dtype=float)
                test_pred = np.asarray(arch["test_pred"], dtype=int)
                gen_prob = np.asarray(arch["gen_prob"], dtype=float)
                gen_pred = np.asarray(arch["gen_pred"], dtype=int)
                res = {
                    "train_cv5": evaluate_multilabel(Y_tr, oof_pred, Y_prob=oof_prob),
                    "test_split": evaluate_multilabel(Y_te, test_pred, Y_prob=test_prob),
                    "gen_29": evaluate_multilabel(Y_gen, gen_pred, Y_prob=gen_prob),
                    "oof_prob": oof_prob,
                    "oof_pred": oof_pred,
                    "test_prob": test_prob,
                    "test_pred": test_pred,
                    "gen_prob": gen_prob,
                    "gen_pred": gen_pred,
                }
            else:
                res = _evaluate_control_model(
                    tmpl, X_tr, Y_tr, X_te, Y_te, X_gen, Y_gen, seed=RANDOM_SEED
                )
            test_split_label = "test_151" if meta["n_test"] == 151 else f"test_{meta['n_test']}"
            for split_key, split_label in [
                ("train_cv5", "train_cv5"),
                ("test_split", test_split_label),
                ("gen_29", "gen_29"),
            ]:
                summary_rows.append(
                    metrics_to_summary_row(
                        model_name,
                        split_label,
                        res[split_key],
                        extra={
                            "control_mode": mode,
                            "n_full": meta["n_full_after"],
                            "n_train": meta["n_train"],
                            "n_test": meta["n_test"],
                            "n_pairs_reconciled": meta["n_pairs_reconciled"],
                            "n_rows_dropped": meta["n_rows_dropped"],
                        },
                    )
                )

            # Audit predictions on the 3 cross-split contradictory pairs [31,32], [33,34], [39,40]
            if mode in ("untouched", "train_only_reconcile", "full_reconcile_dedup"):
                for te_idx, tr_idx in zip(
                    CROSS_SPLIT_CONFLICT_TEST_INDICES, CROSS_SPLIT_CONFLICT_TRAIN_INDICES
                ):
                    if te_idx in te_pos_map:
                        pos = te_pos_map[te_idx]
                        role = "test"
                        true_vec = Y_te.iloc[pos].to_numpy(dtype=int)
                        pred_vec = res["test_pred"][pos]
                        prob_vec = res["test_prob"][pos]
                    elif te_idx in tr_pos_map:
                        pos = tr_pos_map[te_idx]
                        role = "train_oof_cv5"
                        true_vec = Y_tr.iloc[pos].to_numpy(dtype=int)
                        pred_vec = res["oof_pred"][pos]
                        prob_vec = res["oof_prob"][pos]
                    else:
                        role = "dropped"
                        true_vec = np.zeros(len(TARGET_COLS), dtype=int)
                        pred_vec = np.zeros(len(TARGET_COLS), dtype=int)
                        prob_vec = np.zeros(len(TARGET_COLS), dtype=float)

                    bq_i = TARGET_COLS.index("β-quartz s.s.")
                    bs_i = TARGET_COLS.index("β-spodumene")
                    conflict_pair_records.append(
                        {
                            "control_mode": mode,
                            "model": model_name,
                            "pair": f"[{te_idx},{tr_idx}]",
                            "eval_row_idx": int(te_idx),
                            "eval_split_role": role,
                            "true_phases": _phases_str(true_vec),
                            "pred_phases": _phases_str(pred_vec),
                            "exact_match": bool(np.array_equal(true_vec, pred_vec)),
                            "prob_beta_quartz_ss": float(prob_vec[bq_i]),
                            "prob_beta_spodumene": float(prob_vec[bs_i]),
                        }
                    )

            print(
                f"  {model_name:<22s} | CV5={res['train_cv5']['subset_accuracy']:.4f}/{res['train_cv5']['micro_f1']:.4f} "
                f"| Test={res['test_split']['subset_accuracy']:.4f}/{res['test_split']['micro_f1']:.4f} "
                f"| Gen29={res['gen_29']['subset_accuracy']:.4f}/{res['gen_29']['micro_f1']:.4f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    ctrl_df = pd.DataFrame(summary_rows)
    ctrl_df.to_csv(OUTPUTS_DIR / "diagnostic_control_comparison.csv", index=False, encoding="utf-8")
    payload = {
        "controls_metadata": control_meta,
        "comparison": summary_rows,
        "cross_split_conflict_predictions": conflict_pair_records,
    }
    save_json(payload, OUTPUTS_DIR / "diagnostic_control_comparison.json")
    return ctrl_df, payload


def run_part_b_final_v2_comparison() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Part B: Unify Direction A, Direction B, and Cross-Family Stackers into final_v2_comparison."""
    print("\n=== Part B: Unified Final V2 Benchmark ===", flush=True)
    da_df = pd.read_csv(OUTPUTS_DIR / "direction_a_ablations.csv")
    db_df = pd.read_csv(OUTPUTS_DIR / "direction_b_results.csv")
    st_df = pd.read_csv(OUTPUTS_DIR / "stacking_results.csv")
    st_best_cfg = json.loads((OUTPUTS_DIR / "stacking_best_config.json").read_text(encoding="utf-8"))

    da_ms = pd.read_csv(OUTPUTS_DIR / "direction_a_multiseed.csv")
    db_ms = pd.read_csv(OUTPUTS_DIR / "direction_b_multiseed.csv")
    st_ms = pd.read_csv(OUTPUTS_DIR / "stacking_multiseed.csv")

    unified_rows: list[dict[str, Any]] = []
    metric_cols = [
        "n_samples",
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

    def _append_from_df(
        df: pd.DataFrame,
        track: str,
        family_col: str,
        model_filter: list[str] | None = None,
        rename_map: dict[str, str] | None = None,
    ) -> None:
        sub = df if model_filter is None else df[df["model"].isin(model_filter)].copy()
        for _, r in sub.iterrows():
            m_name = str(r["model"])
            if rename_map and m_name in rename_map:
                m_name = rename_map[m_name]
            row: dict[str, Any] = {
                "track": track,
                "model": m_name,
                "family": str(r[family_col]),
                "split": str(r["split"]),
            }
            for col in metric_cols:
                row[col] = int(r[col]) if col == "n_samples" else float(r[col])
            for extra_col in ("internal_score", "cv5_comp", "gcv5_comp", "htm_comp"):
                row[extra_col] = float(r[extra_col])
            unified_rows.append(row)

    _append_from_df(da_df, track="Direction_A", family_col="axis")
    _append_from_df(db_df, track="Direction_B", family_col="family")

    win_stacker = str(st_best_cfg["winning_stacker"])
    key_stackers = [
        win_stacker,
        "Meta2_LogitStack_ConcatHTM__core_paradigm",
        "Meta2_LogitStack_ConcatHTM__elite_fast",
        "Meta3_CrossLabel_Logit_ConcatHTM__elite_fast",
    ]
    _append_from_df(
        st_df,
        track="Cross_Family_Stacking",
        family_col="family",
        model_filter=key_stackers,
        rename_map={win_stacker: "Stacker_Best"},
    )

    # Append MultiSeed-5 summary rows (mean & std)
    ms_meta_lookup = {
        r["model"]: (r["track"], r["family"], r["internal_score"], r["cv5_comp"], r["gcv5_comp"], r["htm_comp"])
        for r in unified_rows
    }

    for ms_df in (da_ms, db_ms, st_ms):
        sub_ms = ms_df[ms_df["seed"].isin(["mean", "std"])].copy()
        for _, r in sub_ms.iterrows():
            m_name = str(r["model"])
            if m_name not in ms_meta_lookup:
                continue
            track, fam, isc, cv5c, gcv5c, htmc = ms_meta_lookup[m_name]
            split_tag = f"multiseed5_{r['split']}_{r['seed']}"
            row = {
                "track": track,
                "model": m_name,
                "family": fam,
                "split": split_tag,
            }
            for col in metric_cols:
                row[col] = int(r[col]) if col == "n_samples" else float(r[col])
            row["internal_score"] = isc
            row["cv5_comp"] = cv5c
            row["gcv5_comp"] = gcv5c
            row["htm_comp"] = htmc
            unified_rows.append(row)

    final_df = pd.DataFrame(unified_rows)
    final_df.to_csv(OUTPUTS_DIR / "final_v2_comparison.csv", index=False, encoding="utf-8")

    # Structured JSON summary
    ranking_df = (
        final_df[final_df["split"] == "train_cv5"][
            ["track", "model", "family", "internal_score", "cv5_comp", "gcv5_comp", "htm_comp"]
        ]
        .drop_duplicates(subset=["model"])
        .sort_values("internal_score", ascending=False)
        .reset_index(drop=True)
    )

    models_json: dict[str, Any] = {}
    for _, r in ranking_df.iterrows():
        m_name = str(r["model"])
        sub = final_df[final_df["model"] == m_name]
        splits_dict: dict[str, Any] = {}
        for _, sr in sub.iterrows():
            splits_dict[str(sr["split"])] = {c: sr[c] for c in metric_cols}
        models_json[m_name] = {
            "track": str(r["track"]),
            "family": str(r["family"]),
            "internal_score": float(r["internal_score"]),
            "cv5_comp": float(r["cv5_comp"]),
            "gcv5_comp": float(r["gcv5_comp"]),
            "htm_comp": float(r["htm_comp"]),
            "splits": splits_dict,
        }

    json_payload = {
        "winning_stacker_name": win_stacker,
        "internal_ranking": ranking_df.to_dict(orient="records"),
        "models": models_json,
    }
    save_json(json_payload, OUTPUTS_DIR / "final_v2_comparison.json")
    print(f"Saved final_v2_comparison.csv ({len(final_df)} rows, {len(models_json)} models)", flush=True)
    return final_df, json_payload


def run_part_c_critical_audit(
    X_raw: pd.DataFrame,
    Y_raw: pd.DataFrame,
    X_gen: pd.DataFrame,
    Y_gen: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Part C: Generate per-sample & per-class critical error audits from saved .npz predictions."""
    print("\n=== Part C: Critical Per-Sample & Per-Class Error Audit ===", flush=True)
    X_train, X_test, Y_train, Y_test = get_canonical_split(X_raw, Y_raw)
    archives = load_all_level1_archives()

    # Load Stacker_Best archive & reconstruct Meta2_LogitStack_ConcatHTM__core_paradigm
    with np.load(OUTPUTS_DIR / "stacking_oof_Stacker_Best.npz", allow_pickle=False) as z:
        stacker_best_arch = {k: z[k] for k in z.files}

    core_pool = [
        "A_combined_converged",
        "B1_TabPFN_v2",
        "B2_TabICL_v2_LP23",
        "B6_CatBoost_v2",
        "B5_ExtraTrees_v2",
    ]
    meta2 = PerLabelLogitStacker(C=0.2, context_mode="concat_htm_both", random_state=RANDOM_SEED)
    meta2_int = evaluate_stacker_nested_3way(meta2, archives, core_pool, X_train, Y_train)
    meta2_blind = fit_full_stacker_and_predict_blind(
        meta2, archives, core_pool, X_train, Y_train, X_test, Y_test, X_gen, Y_gen
    )
    meta2_arch = {**meta2_int["oof"], **meta2_blind["preds"]}

    audited_models: dict[str, dict[str, np.ndarray]] = {
        "A0_converged_rf": archives["A0_converged_rf"],
        "A_combined_converged": archives["A_combined_converged"],
        "B1_TabPFN_v2": archives["B1_TabPFN_v2"],
        "B2_TabICL_v2_LP23": archives["B2_TabICL_v2_LP23"],
        "B5_ExtraTrees_v2": archives["B5_ExtraTrees_v2"],
        "Stacker_Best": stacker_best_arch,
        "Meta2_LogitStack_ConcatHTM__core_paradigm": meta2_arch,
    }

    # --- 1. Per-Sample Audit (Test-151 errors + Gen-29 key/error rows) ---
    bq_idx = TARGET_COLS.index("β-quartz s.s.")
    bs_idx = TARGET_COLS.index("β-spodumene")
    ld_idx = TARGET_COLS.index("Li2Si2O5(LD)")
    lm_idx = TARGET_COLS.index("Li2SiO3(LM)")

    def _collect_sample_rows(
        split_name: str,
        X_split: pd.DataFrame,
        Y_split: pd.DataFrame,
        prob_key: str,
        pred_key: str,
        force_positions: set[int],
    ) -> list[dict[str, Any]]:
        flags = compute_regime_flags(X_split)
        comp_sums = X_split[COMPOSITION_COLS].sum(axis=1).to_numpy(dtype=float)
        non_las_sums = X_split[NON_LAS_COLS].sum(axis=1).to_numpy(dtype=float)
        y_true_arr = Y_split.to_numpy(dtype=int)

        # Determine which positions have at least one error across the 7 audited models
        include_positions = set(force_positions)
        for pos in range(len(X_split)):
            yt = y_true_arr[pos]
            for arch in audited_models.values():
                yp = np.asarray(arch[pred_key][pos], dtype=int)
                if not np.array_equal(yt, yp):
                    include_positions.add(pos)
                    break

        rows_out: list[dict[str, Any]] = []
        for pos in sorted(include_positions):
            orig_idx = int(X_split.index[pos])
            yt = y_true_arr[pos]
            is_htm = float(flags.iloc[pos]["is_ht_missing"])
            is_tern = float(flags.iloc[pos]["is_ternary_phase_diagram"])
            c_sum = float(comp_sums[pos])
            nl_sum = float(non_las_sums[pos])

            if is_tern > 0.5:
                regime = "Regime_B_Ternary"
            elif is_htm > 0.5:
                regime = "Regime_A0_MultiComp_HT0"
            else:
                regime = "Regime_A1_MultiComp_HTPresent"

            tags: list[str] = []
            if split_name == "gen_29":
                if pos in (14, 15, 16, 27, 28):
                    tags.append("ht0_multicomp")
                if pos == 17:
                    tags.append("wt110_anomaly")
                if pos == 4:
                    tags.append("wt100_11_anomaly")
                if pos == 23:
                    tags.append("unseen_lp_combo")
                if not tags:
                    tags.append("gen29_error")
            else:
                if orig_idx in CROSS_SPLIT_CONFLICT_TEST_INDICES:
                    tags.append("cross_split_conflict")
                else:
                    tags.append("test151_error")
            sample_tag = ";".join(tags)

            for m_name, arch in audited_models.items():
                yp = np.asarray(arch[pred_key][pos], dtype=int)
                pr = np.asarray(arch[prob_key][pos], dtype=float)
                exact = bool(np.array_equal(yt, yp))
                fp = [TARGET_COLS[j] for j in range(len(TARGET_COLS)) if yp[j] == 1 and yt[j] == 0]
                fn = [TARGET_COLS[j] for j in range(len(TARGET_COLS)) if yp[j] == 0 and yt[j] == 1]
                poly_err = bool((yp[bq_idx] != yt[bq_idx]) or (yp[bs_idx] != yt[bs_idx]))
                true_probs = pr[yt == 1]
                fp_probs = pr[(yp == 1) & (yt == 0)]

                rows_out.append(
                    {
                        "split": split_name,
                        "sample_pos": int(pos),
                        "orig_idx": orig_idx,
                        "regime": regime,
                        "sample_tag": sample_tag,
                        "is_ht_missing": int(is_htm),
                        "is_ternary_phase_diagram": int(is_tern),
                        "comp_sum_wt": round(c_sum, 4),
                        "non_las_wt": round(nl_sum, 4),
                        "is_cross_split_conflict": bool(
                            split_name == "test_151" and orig_idx in CROSS_SPLIT_CONFLICT_TEST_INDICES
                        ),
                        "true_phases": _phases_str(yt),
                        "model": m_name,
                        "pred_phases": _phases_str(yp),
                        "exact_match": exact,
                        "false_positives": "; ".join(fp) if fp else "",
                        "false_negatives": "; ".join(fn) if fn else "",
                        "is_polymorph_bq_bs_error": poly_err,
                        "prob_beta_quartz_ss": round(float(pr[bq_idx]), 4),
                        "prob_beta_spodumene": round(float(pr[bs_idx]), 4),
                        "prob_li2si2o5": round(float(pr[ld_idx]), 4),
                        "prob_li2sio3": round(float(pr[lm_idx]), 4),
                        "min_true_prob": round(float(np.min(true_probs)), 4) if len(true_probs) > 0 else np.nan,
                        "max_fp_prob": round(float(np.max(fp_probs)), 4) if len(fp_probs) > 0 else np.nan,
                    }
                )
        return rows_out

    sample_rows = _collect_sample_rows(
        "gen_29", X_gen, Y_gen, "gen_prob", "gen_pred", force_positions={4, 14, 15, 16, 17, 23, 27, 28}
    )
    sample_rows.extend(
        _collect_sample_rows("test_151", X_test, Y_test, "test_prob", "test_pred", force_positions=set())
    )
    sample_audit_df = pd.DataFrame(sample_rows)
    sample_audit_df.to_csv(OUTPUTS_DIR / "critical_error_audit.csv", index=False, encoding="utf-8")

    # --- 2. Per-Class Audit across Train-CV-5, Train-GroupCV-5, HT-Masked-A354, Test-151, Gen-29 ---
    a_mask = (
        X_train[NON_LAS_COLS].sum(axis=1).to_numpy(dtype=float) > 1e-6
    )
    # Use exact normalized non_las_wt mask from validation helper
    from src.validation import get_multicomponent_mask

    a_mask = get_multicomponent_mask(X_train)

    split_specs = [
        ("train_cv5", Y_train.to_numpy(dtype=int), "oof_prob_cv5", "oof_pred_cv5", None),
        ("train_group_cv5", Y_train.to_numpy(dtype=int), "oof_prob_group_cv5", "oof_pred_group_cv5", None),
        ("ht_masked_a354", Y_train.iloc[a_mask].to_numpy(dtype=int), "oof_prob_ht_masked", "oof_pred_ht_masked", a_mask),
        ("test_151", Y_test.to_numpy(dtype=int), "test_prob", "test_pred", None),
        ("gen_29", Y_gen.to_numpy(dtype=int), "gen_prob", "gen_pred", None),
    ]

    per_class_rows: list[dict[str, Any]] = []
    for m_name, arch in audited_models.items():
        for split_name, y_true_arr, prob_key, pred_key, row_mask in split_specs:
            y_prob_arr = np.asarray(arch[prob_key], dtype=float)
            y_pred_arr = np.asarray(arch[pred_key], dtype=int)
            if row_mask is not None:
                y_prob_arr = y_prob_arr[row_mask]
                y_pred_arr = y_pred_arr[row_mask]

            n_samp = len(y_true_arr)
            for j, target_name in enumerate(TARGET_COLS):
                yt_j = y_true_arr[:, j]
                yp_j = y_pred_arr[:, j]
                pr_j = y_prob_arr[:, j]
                support = int(yt_j.sum())
                pred_pos = int(yp_j.sum())
                tp = int(np.sum((yt_j == 1) & (yp_j == 1)))
                fp = int(np.sum((yt_j == 0) & (yp_j == 1)))
                fn = int(np.sum((yt_j == 1) & (yp_j == 0)))
                prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
                rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
                f1 = float(2.0 * tp / (2.0 * tp + fp + fn)) if (2.0 * tp + fp + fn) > 0 else 0.0
                if support == 0:
                    pr_auc = np.nan
                elif support == n_samp:
                    pr_auc = 1.0
                else:
                    pr_auc = float(average_precision_score(yt_j, pr_j))

                per_class_rows.append(
                    {
                        "model": m_name,
                        "split": split_name,
                        "target": target_name,
                        "is_polymorph_target": target_name in POLYMORPH_PHASES,
                        "is_rare_tail": target_name in RARE_TAIL_PHASES,
                        "support": support,
                        "pred_positives": pred_pos,
                        "tp": tp,
                        "fp": fp,
                        "fn": fn,
                        "precision": prec,
                        "recall": rec,
                        "f1": f1,
                        "pr_auc": pr_auc,
                    }
                )

    per_class_df = pd.DataFrame(per_class_rows)
    per_class_df.to_csv(OUTPUTS_DIR / "critical_per_class_audit.csv", index=False, encoding="utf-8")
    print(
        f"Saved critical_error_audit.csv ({len(sample_audit_df)} rows) & "
        f"critical_per_class_audit.csv ({len(per_class_df)} rows)",
        flush=True,
    )
    return sample_audit_df, per_class_df


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    sha_merged_before = _sha256(DATA_MERGED_PATH)
    sha_gen_before = _sha256(DATA_GEN_PATH)
    print(f"Raw SHA256 (merged): {sha_merged_before}", flush=True)
    print(f"Raw SHA256 (gen29):  {sha_gen_before}", flush=True)

    _, X_raw, Y_raw = load_merged_dataset()
    _, X_gen, Y_gen = load_generalization_dataset()
    selected_phys = _load_a2_selected_phys()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running M4 Diagnostic Controls & Critical Audit on device={device}", flush=True)

    run_part_a_diagnostic_controls(X_raw, Y_raw, X_gen, Y_gen, selected_phys, device)
    run_part_b_final_v2_comparison()
    run_part_c_critical_audit(X_raw, Y_raw, X_gen, Y_gen)

    sha_merged_after = _sha256(DATA_MERGED_PATH)
    sha_gen_after = _sha256(DATA_GEN_PATH)
    assert sha_merged_before == sha_merged_after, "Raw data_merged.csv SHA256 changed!"
    assert sha_gen_before == sha_gen_after, "Raw data_generalization_test.csv SHA256 changed!"
    print("\nM4 complete. Raw CSV SHA256 hashes verified unchanged.", flush=True)


if __name__ == "__main__":
    main()

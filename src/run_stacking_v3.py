"""Cross-Family Stacking Fusion V3 Runner: Strict V3 Pools, Nested OOF, Calibration & MultiSeed-5."""

from __future__ import annotations

import argparse
import os
import time
import warnings
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")

import numpy as np
import pandas as pd

from src.calibration_v3 import RegimeAwareCalibrator
from src.config import OUTPUTS_DIR, RANDOM_SEED, TARGET_COLS
from src.data_utils import (
    get_canonical_split,
    load_generalization_dataset,
    load_merged_dataset,
)
from src.metrics import metrics_to_summary_row, save_json
from src.run_stacking import PerLabelLogitStacker, SimplexBlendStacker
from src.stacking_v3 import (
    RegimeSimplexBlendStacker,
    evaluate_stacker_v3_nested_3way,
    fit_full_stacker_v3_and_predict_blind,
    load_v3_level1_archives,
    run_multiseed_stacking_v3,
    save_stacking_v3_oof_npz,
    score_v3_level1_archives_internal,
    select_v3_level1_pools,
)


def _assert_no_blind_keys(obj: Any, path: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            k_low = str(k).lower()
            if "test_151" in k_low or "gen_29" in k_low:
                raise AssertionError(f"Zero-leakage violation: blind key '{k}' at {path}")
            _assert_no_blind_keys(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_no_blind_keys(item, f"{path}[{idx}]")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Cross-Family Stacking Fusion V3 Runner")
    parser.add_argument(
        "--skip-multiseed",
        action="store_true",
        help="Run Level-2 nested CV + blind eval + save artifacts, skipping MultiSeed-5",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Torch device ('cuda', 'cpu', or 'auto') for MultiSeed-5",
    )
    args = parser.parse_args(argv)

    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    _, X_raw, Y = load_merged_dataset()
    _, X_gen, Y_gen = load_generalization_dataset()
    X_train, X_test, Y_train, Y_test = get_canonical_split(X_raw, Y)

    # ------------------------------------------------------------------
    # Step 1: Load V3 Level-1 Archives & Construct Strict Internal Pools
    # ------------------------------------------------------------------
    archives_all = load_v3_level1_archives(
        OUTPUTS_DIR, include_retired=True, include_r2_anchors=False, deduplicate_a_best=True
    )
    l1_ranking_all = score_v3_level1_archives_internal(archives_all, X_train, Y_train)
    archives = load_v3_level1_archives(
        OUTPUTS_DIR, include_retired=False, include_r2_anchors=False, deduplicate_a_best=True
    )
    pools = select_v3_level1_pools(l1_ranking_all)

    print("=== [1/5] V3 Level-1 Internal 3-Way CV Ranking (Zero Blind Leakage) ===", flush=True)
    for r in l1_ranking_all:
        print(
            f"  {r['model']:<24s} ({r['route']:<11s} | {r['status']:<7s} | elig={str(r['eligible']):<5s}) "
            f"| int={r['internal_score']:.4f} "
            f"(cv5={r['cv5_comp']:.4f}, gcv5={r['gcv5_comp']:.4f}, htm={r['htm_comp']:.4f})",
            flush=True,
        )
    print(f"Selected V3 pools: {pools}", flush=True)

    best_v3_l1_rec = max(
        (r for r in l1_ranking_all if r["status"] == "active"),
        key=lambda r: r["internal_score"],
    )
    best_v3_l1_name = str(best_v3_l1_rec["model"])
    best_v3_l1_score = float(best_v3_l1_rec["internal_score"])

    # ------------------------------------------------------------------
    # Step 2: Evaluate Uncalibrated Level-2 Meta-Learners (Strictly Nested OOF)
    # ------------------------------------------------------------------
    candidates: list[dict[str, Any]] = []
    for pool_name, pool_list in pools.items():
        if len(pool_list) < 2:
            continue

        # 2a. MetaV3_SimplexTuned: l2_reg in {0.001, 0.01, 0.05, 0.15}
        for l2_reg in (0.001, 0.01, 0.05, 0.15):
            reg_tag = f"{l2_reg:.3f}".replace("0.", "")
            candidates.append(
                {
                    "name": f"MetaV3_SimplexTuned_Reg{reg_tag}__{pool_name}",
                    "family": "MetaV3_SimplexTuned",
                    "pool_name": pool_name,
                    "pool": pool_list,
                    "meta": SimplexBlendStacker(l2_reg=l2_reg),
                    "meta_params": {"l2_reg": l2_reg},
                    "calibrator_template": None,
                    "calibrator_params": None,
                }
            )

        # 2b. MetaV3_RegimeSimplex: separate Regime_A1 / Regime_A0 (from P_htm) / Regime_B
        for l2_reg, l2_reg_a0 in ((0.005, 0.02), (0.01, 0.05), (0.05, 0.15)):
            r_tag = f"{l2_reg:.3f}".replace("0.", "")
            a0_tag = f"{l2_reg_a0:.2f}".replace("0.", "")
            candidates.append(
                {
                    "name": f"MetaV3_RegimeSimplex_R{r_tag}_A{a0_tag}__{pool_name}",
                    "family": "MetaV3_RegimeSimplex",
                    "pool_name": pool_name,
                    "pool": pool_list,
                    "meta": RegimeSimplexBlendStacker(
                        l2_reg=l2_reg,
                        l2_reg_a0=l2_reg_a0,
                        min_a0_support=15,
                        small_a0_scale=50.0,
                    ),
                    "meta_params": {
                        "l2_reg": l2_reg,
                        "l2_reg_a0": l2_reg_a0,
                        "min_a0_support": 15,
                        "small_a0_scale": 50.0,
                    },
                    "calibrator_template": None,
                    "calibrator_params": None,
                }
            )

        # 2c. MetaV3_LogitStack: C in {0.05, 0.1, 0.2, 0.5} x context_mode in {ternary_only, concat_htm_both}
        for c_val in (0.05, 0.1, 0.2, 0.5):
            c_tag = str(c_val).replace(".", "p")
            for ctx_mode in ("ternary_only", "concat_htm_both"):
                ctx_tag = "Ternary" if ctx_mode == "ternary_only" else "ConcatHTM"
                candidates.append(
                    {
                        "name": f"MetaV3_LogitStack_C{c_tag}_{ctx_tag}__{pool_name}",
                        "family": "MetaV3_LogitStack",
                        "pool_name": pool_name,
                        "pool": pool_list,
                        "meta": PerLabelLogitStacker(
                            C=c_val, context_mode=ctx_mode, random_state=RANDOM_SEED
                        ),
                        "meta_params": {"C": c_val, "context_mode": ctx_mode},
                        "calibrator_template": None,
                        "calibrator_params": None,
                    }
                )

    print("\n=== [2/5] Nested 3-Way Internal CV of Level-2 V3 Meta-Learners ===", flush=True)
    evaluated_candidates: list[dict[str, Any]] = []
    for cand in candidates:
        t0 = time.time()
        int_res = evaluate_stacker_v3_nested_3way(
            cand["meta"],
            archives,
            cand["pool"],
            X_train,
            Y_train,
            calibrator_template=None,
            seed=RANDOM_SEED,
        )
        rec = dict(cand)
        rec["internal_res"] = int_res
        rec["elapsed_sec"] = round(time.time() - t0, 2)
        evaluated_candidates.append(rec)
        bd = int_res["score_breakdown"]
        print(
            f"  {cand['name']:<56s} | int={bd['internal_score']:.4f} "
            f"(cv5={bd['cv5_comp']:.4f}, gcv5={bd['gcv5_comp']:.4f}, htm={bd['htm_comp']:.4f}) [{rec['elapsed_sec']:.1f}s]",
            flush=True,
        )

    evaluated_candidates.sort(key=lambda c: c["internal_res"]["internal_score"], reverse=True)
    best_uncal = evaluated_candidates[0]
    best_uncal_score = float(best_uncal["internal_res"]["internal_score"])
    print(
        f"\n  => Best Uncalibrated Level-2: {best_uncal['name']} (int={best_uncal_score:.4f})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Step 3: MetaV3_Calibrated (Nested Inner-CV RegimeAwareCalibrator on top of best uncalibrated)
    # ------------------------------------------------------------------
    print("\n=== [3/5] Nested Inner-CV MetaV3_Calibrated Evaluation ===", flush=True)
    cal_grid: list[dict[str, Any]] = [
        {"method": "regime_threshold", "reg_lambda": 0.05, "min_support": 8, "rescue_floor": None},
        {"method": "regime_threshold", "reg_lambda": 0.10, "min_support": 8, "rescue_floor": 0.35},
        {"method": "regime_threshold", "reg_lambda": 0.15, "min_support": 8, "rescue_floor": 0.40},
        {"method": "logit_bias_shrink", "reg_lambda": 0.05, "min_support": 8, "rescue_floor": None},
        {"method": "logit_bias_shrink", "reg_lambda": 0.10, "min_support": 8, "rescue_floor": 0.35},
        {"method": "logit_bias_shrink", "reg_lambda": 0.15, "min_support": 8, "rescue_floor": 0.40},
    ]

    cal_candidates: list[dict[str, Any]] = []
    for c_cfg in cal_grid:
        t0 = time.time()
        cal_tmpl = RegimeAwareCalibrator(
            method=c_cfg["method"],
            reg_lambda=float(c_cfg["reg_lambda"]),
            min_support=int(c_cfg["min_support"]),
            rescue_floor=c_cfg["rescue_floor"],
            enable_regime_mask=True,
        )
        c_res = evaluate_stacker_v3_nested_3way(
            best_uncal["meta"],
            archives,
            best_uncal["pool"],
            X_train,
            Y_train,
            calibrator_template=cal_tmpl,
            n_inner_splits=3,
            seed=RANDOM_SEED,
        )
        rf_tag = "NoRescue" if c_cfg["rescue_floor"] is None else f"RF{int(round(c_cfg['rescue_floor']*100))}"
        m_tag = "RegThresh" if c_cfg["method"] == "regime_threshold" else "LogitBias"
        lam_tag = str(c_cfg["reg_lambda"]).replace("0.", "")
        c_name = f"MetaV3_Calibrated_{m_tag}_L{lam_tag}_{rf_tag}__{best_uncal['pool_name']}"
        rec = {
            "name": c_name,
            "family": "MetaV3_Calibrated",
            "pool_name": best_uncal["pool_name"],
            "pool": best_uncal["pool"],
            "meta": best_uncal["meta"],
            "meta_params": best_uncal["meta_params"],
            "calibrator_template": cal_tmpl,
            "calibrator_params": dict(c_cfg),
            "internal_res": c_res,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        cal_candidates.append(rec)
        bd = c_res["score_breakdown"]
        print(
            f"  {c_name:<56s} | int={bd['internal_score']:.4f} "
            f"(cv5={bd['cv5_comp']:.4f}, gcv5={bd['gcv5_comp']:.4f}, htm={bd['htm_comp']:.4f}) [{rec['elapsed_sec']:.1f}s]",
            flush=True,
        )

    cal_candidates.sort(key=lambda c: c["internal_res"]["internal_score"], reverse=True)
    best_cal = cal_candidates[0]
    best_cal_score = float(best_cal["internal_res"]["internal_score"])
    cal_accepted = bool(best_cal_score > best_uncal_score + 1e-6)

    evaluated_candidates.extend(cal_candidates)
    evaluated_candidates.sort(key=lambda c: c["internal_res"]["internal_score"], reverse=True)

    winner = best_cal if cal_accepted else best_uncal
    winning_score = float(winner["internal_res"]["internal_score"])
    stacking_gain = float(winning_score - best_v3_l1_score)

    # ------------------------------------------------------------------
    # Step 4: Finalize Selection Log & Best Config STRICTLY BEFORE Blind Eval
    # ------------------------------------------------------------------
    selection_log: dict[str, Any] = {
        "protocol": "Strict nested 3-way internal CV inside Train-600 (zero Test-151 / Gen-29 leakage)",
        "eligibility_filter": {
            "htm_comp_min": 0.75,
            "internal_score_min": 0.85,
            "retired_excluded": sorted(
                r["model"] for r in l1_ranking_all if r["status"] == "retired"
            ),
        },
        "level1_internal_ranking": l1_ranking_all,
        "best_v3_level1_model": best_v3_l1_name,
        "best_v3_level1_internal_score": best_v3_l1_score,
        "pools": pools,
        "candidate_internal_ranking": [
            {
                "model": c["name"],
                "family": c["family"],
                "pool_name": c["pool_name"],
                "pool": c["pool"],
                "meta_params": c["meta_params"],
                "calibrator_params": c["calibrator_params"],
                "internal_score": float(c["internal_res"]["internal_score"]),
                "score_breakdown": c["internal_res"]["score_breakdown"],
            }
            for c in evaluated_candidates
        ],
        "calibration_decision": {
            "base_uncalibrated_stacker": best_uncal["name"],
            "base_uncalibrated_score": best_uncal_score,
            "best_calibrated_stacker": best_cal["name"],
            "best_calibrated_score": best_cal_score,
            "calibrator_accepted": cal_accepted,
            "delta_vs_uncalibrated": float(best_cal_score - best_uncal_score),
        },
        "winning_stacker": winner["name"],
        "winning_internal_score": winning_score,
        "stacking_gain_over_best_single": stacking_gain,
    }

    best_config: dict[str, Any] = {
        "winning_stacker": winner["name"],
        "family": winner["family"],
        "pool_name": winner["pool_name"],
        "pool": winner["pool"],
        "meta_params": winner["meta_params"],
        "calibrator_accepted": cal_accepted,
        "calibrator_params": winner["calibrator_params"],
        "base_uncalibrated_stacker": best_uncal["name"],
        "base_uncalibrated_family": best_uncal["family"],
        "base_uncalibrated_meta_params": best_uncal["meta_params"],
        "winning_internal_score": winning_score,
        "score_breakdown": winner["internal_res"]["score_breakdown"],
        "level1_internal_ranking": l1_ranking_all,
        "best_v3_level1_model": best_v3_l1_name,
        "best_level1_internal_score": best_v3_l1_score,
        "stacking_gain_over_best_single": stacking_gain,
        "internal_metrics": {
            "train_cv5": winner["internal_res"]["train_cv5"],
            "train_group_cv5": winner["internal_res"]["train_group_cv5"],
            "ht_masked_a354": winner["internal_res"]["ht_masked_a354"],
            "ht_masked_600": winner["internal_res"]["ht_masked_600"],
        },
    }

    _assert_no_blind_keys(selection_log, "selection_log")
    _assert_no_blind_keys(best_config, "best_config")

    save_json(selection_log, OUTPUTS_DIR / "v3_stacking_selection_log.json")
    save_json(best_config, OUTPUTS_DIR / "v3_stacking_best_config.json")

    print(
        f"\n=== [4/5] Selected Stacker_Best_v3 (Internal CV Only): {winner['name']} ===\n"
        f"  internal_score = {winning_score:.4f} | best_v3_L1 ({best_v3_l1_name}) = {best_v3_l1_score:.4f} | "
        f"stacking_gain = {stacking_gain:+.4f} | cal_accepted = {cal_accepted}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Step 5: Post-Selection Blind Evaluation (Test-151 & Gen-29) & Artifacts
    # ------------------------------------------------------------------
    summary_rows: list[dict[str, Any]] = []
    json_records: list[dict[str, Any]] = []
    weights_rows: list[dict[str, Any]] = []

    # Representative models to export .npz archives
    rep_names: set[str] = {winner["name"], best_uncal["name"], best_cal["name"]}
    for fam in ("MetaV3_SimplexTuned", "MetaV3_RegimeSimplex", "MetaV3_LogitStack", "MetaV3_Calibrated"):
        for c in evaluated_candidates:
            if c["family"] == fam:
                rep_names.add(c["name"])
                break

    print("\n=== [5/5] Blind Evaluation of V3 Stackers (Test-151 & Gen-29) ===", flush=True)
    for cand in evaluated_candidates:
        int_res = cand["internal_res"]
        blind_res = fit_full_stacker_v3_and_predict_blind(
            cand["meta"],
            archives,
            cand["pool"],
            X_train,
            Y_train,
            X_test,
            Y_test,
            X_gen,
            Y_gen,
            fitted_calibrator=int_res["full_calibrator"],
        )

        if cand["name"] == winner["name"]:
            save_stacking_v3_oof_npz("Stacker_Best_v3", int_res, blind_res)
        if cand["name"] in rep_names:
            safe_slug = cand["name"].replace("__", "_")
            save_stacking_v3_oof_npz(safe_slug, int_res, blind_res)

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
        elif isinstance(fitted_m, RegimeSimplexBlendStacker):
            for w_type, w_mat in (
                ("regime_simplex_a1", fitted_m.weights_a1_),
                ("regime_simplex_a0", fitted_m.weights_a0_),
                ("regime_simplex_b", fitted_m.weights_b_),
            ):
                for j, t_col in enumerate(TARGET_COLS):
                    for m_idx, m_name in enumerate(cand["pool"]):
                        weights_rows.append(
                            {
                                "stacker": cand["name"],
                                "weight_type": w_type,
                                "target": t_col,
                                "level1_model": m_name,
                                "value": float(w_mat[m_idx, j]),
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
                "pool_name": cand["pool_name"],
                "pool": cand["pool"],
                "meta_params": cand["meta_params"],
                "calibrator_params": cand["calibrator_params"],
                "internal_score": int_res["internal_score"],
                "score_breakdown": int_res["score_breakdown"],
                "splits": all_splits,
            }
        )
        te = blind_res["test_151"]
        ge = blind_res["gen_29"]
        print(
            f"  {cand['name']:<56s} | Test151(acc={te['subset_accuracy']:.4f}, micro={te['micro_f1']:.4f}, macro_p={te['macro_f1_present']:.4f}) "
            f"| Gen29(acc={ge['subset_accuracy']:.4f}, micro={ge['micro_f1']:.4f}, macro_p={ge['macro_f1_present']:.4f})",
            flush=True,
        )

    pd.DataFrame(summary_rows).to_csv(
        OUTPUTS_DIR / "v3_stacking_results.csv", index=False, encoding="utf-8"
    )
    pd.DataFrame(weights_rows).to_csv(
        OUTPUTS_DIR / "v3_stacking_weights.csv", index=False, encoding="utf-8"
    )
    save_json(
        {"best_config": best_config, "stackers": json_records},
        OUTPUTS_DIR / "v3_stacking_results.json",
    )

    # ------------------------------------------------------------------
    # MultiSeed-5 Stability (Using M2 & M3 Config-Driven Factories)
    # ------------------------------------------------------------------
    if args.skip_multiseed:
        print("\nSkipping MultiSeed-5 (--skip-multiseed).", flush=True)
        return

    print("\n=== Running V3 Stacking MultiSeed-5 Stability ===", flush=True)
    ms_specs: list[dict[str, Any]] = [
        {
            "name": "Stacker_Best_v3",
            "pool": winner["pool"],
            "meta": winner["meta"],
            "calibrator_template": winner["calibrator_template"],
        }
    ]
    if best_uncal["name"] != winner["name"]:
        ms_specs.append(
            {
                "name": best_uncal["name"],
                "pool": best_uncal["pool"],
                "meta": best_uncal["meta"],
                "calibrator_template": None,
            }
        )
    # Include top representative of each family on winner's pool (zero extra Level-1 fits!)
    for fam in ("MetaV3_SimplexTuned", "MetaV3_RegimeSimplex", "MetaV3_LogitStack"):
        fam_cands = [
            c
            for c in evaluated_candidates
            if c["family"] == fam and c["pool_name"] == winner["pool_name"]
        ]
        if fam_cands:
            top_f = fam_cands[0]
            if top_f["name"] not in {sp["name"] for sp in ms_specs} and top_f["name"] != winner["name"]:
                ms_specs.append(
                    {
                        "name": top_f["name"],
                        "pool": top_f["pool"],
                        "meta": top_f["meta"],
                        "calibrator_template": None,
                    }
                )

    ms_df = run_multiseed_stacking_v3(
        ms_specs,
        X_raw,
        Y,
        X_gen,
        Y_gen,
        archives_seed42=archives,
        device=args.device,
    )
    ms_df.to_csv(OUTPUTS_DIR / "v3_stacking_multiseed.csv", index=False, encoding="utf-8")

    ms_summary = ms_df[ms_df["seed"].isin(["mean", "std"])]
    for sp in ms_specs:
        m_name = sp["name"]
        for split_tag in ("test_20pct", "gen_29"):
            sub = ms_summary[(ms_summary["model"] == m_name) & (ms_summary["split"] == split_tag)]
            mean_r = sub[sub["seed"] == "mean"].iloc[0]
            std_r = sub[sub["seed"] == "std"].iloc[0]
            print(
                f"  [MultiSeed-5] {m_name:<44s} | {split_tag:<10s} | "
                f"acc={mean_r['subset_accuracy']:.4f}+/-{std_r['subset_accuracy']:.4f}, "
                f"micro={mean_r['micro_f1']:.4f}+/-{std_r['micro_f1']:.4f}, "
                f"macro_p={mean_r['macro_f1_present']:.4f}+/-{std_r['macro_f1_present']:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()

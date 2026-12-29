"""M5: Unified Round 3 Benchmark, Dialectical Ablation Audit, Critical Error Audit & Verification."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_fscore_support

from src.config import COMPOSITION_COLS, DATA_GEN_PATH, DATA_MERGED_PATH, OUTPUTS_DIR, TARGET_COLS
from src.data_utils import get_canonical_split, load_generalization_dataset, load_merged_dataset
from src.features_v2 import NON_LAS_COLS, compute_regime_flags
from src.metrics import evaluate_multilabel, save_json
from src.validation import get_multicomponent_mask

RARE_TAIL_PHASES = {"Keatite", "LiAlSi3O8", "LiAlSi2O6", "KMK"}
POLYMORPH_PHASES = {"β-quartz s.s.", "β-spodumene"}
CROSS_SPLIT_CONFLICT_TEST_ORIG_INDICES = (31, 33, 39)

EXPECTED_RAW_SHA256 = {
    "data/raw/data_merged.csv": "367330E8C866C6D55A1C83EEE8D594BE0E2B4290C517EA76B502334B72EA98ED",
    "data/raw/data_generalization_test.csv": "7193CC5EFB2BB5EC6518E39D73C7FA86DFD3B1B9BF4B042CA09CA362FCCC7013",
}

R2_ANCHOR_MODELS = [
    "A0_converged_rf",
    "A_combined_converged",
    "B2_TabICL_v2_LP23",
    "Stacker_Best",
    "Meta2_LogitStack_ConcatHTM__core_paradigm",
]

WIN_STACKER_V3_RAW = "MetaV3_RegimeSimplex_R005_A02__v3_elite_4"

AUDIT_MODELS = [
    ("R2", "A0_converged_rf", OUTPUTS_DIR / "direction_a_oof_A0_converged_rf.npz"),
    ("R2", "A_combined_converged", OUTPUTS_DIR / "direction_a_oof_A_combined_converged.npz"),
    ("R2", "B2_TabICL_v2_LP23", OUTPUTS_DIR / "direction_b_oof_B2_TabICL_v2_LP23.npz"),
    ("R2", "Stacker_Best", OUTPUTS_DIR / "stacking_oof_Stacker_Best.npz"),
    ("R3", "A_v3_2_ht_comp_blend", OUTPUTS_DIR / "v3_direction_a_oof_A_v3_2_ht_comp_blend.npz"),
    ("R3", "A_v3_best", OUTPUTS_DIR / "v3_direction_a_oof_A_v3_best.npz"),
    ("R3", "B5_ExtraTrees_v3", OUTPUTS_DIR / "v3_direction_b_oof_B5_ExtraTrees_v3.npz"),
    ("R3", "B2_TabICL_v3_LP23", OUTPUTS_DIR / "v3_direction_b_oof_B2_TabICL_v3_LP23.npz"),
    ("R3", "Stacker_Best_v3", OUTPUTS_DIR / "v3_stacking_oof_Stacker_Best_v3.npz"),
    (
        "R3",
        "MetaV3_LogitStack_C0p5_ConcatHTM__v3_elite_4",
        OUTPUTS_DIR / "v3_stacking_oof_MetaV3_LogitStack_C0p5_ConcatHTM_v3_elite_4.npz",
    ),
]

FINAL_COLS = [
    "round",
    "track",
    "model",
    "family",
    "status",
    "split",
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
    "internal_score",
    "cv5_comp",
    "gcv5_comp",
    "htm_comp",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def verify_raw_hashes() -> dict[str, dict[str, Any]]:
    report: dict[str, dict[str, Any]] = {}
    for rel, expected in EXPECTED_RAW_SHA256.items():
        p = Path(rel) if Path(rel).is_absolute() else DATA_MERGED_PATH.parent.parent.parent / rel
        actual = _sha256(p)
        if actual != expected:
            raise RuntimeError(f"SHA256 mismatch on {rel}: expected {expected}, got {actual}")
        report[rel] = {"expected": expected, "actual": actual, "match": True}
    return report


def _load_multiseed_agg(df_ms: pd.DataFrame, round_label: str, track: str, family_map: dict[str, str], status_map: dict[str, str], internal_map: dict[str, dict[str, float]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if df_ms.empty:
        return rows
    # Handle both pre-named multiseed5_* rows and (split in {test_20pct, gen_29}, seed in {mean, std}) rows
    if "seed" in df_ms.columns:
        sub = df_ms[
            df_ms["split"].isin(["test_20pct", "gen_29"])
            & df_ms["seed"].astype(str).isin(["mean", "std"])
        ].copy()
        sub["agg_split"] = sub.apply(lambda r: f"multiseed5_{r['split']}_{r['seed']}", axis=1)
    else:
        sub = df_ms[
            df_ms["split"].isin(
                [
                    "multiseed5_test_20pct_mean",
                    "multiseed5_test_20pct_std",
                    "multiseed5_gen_29_mean",
                    "multiseed5_gen_29_std",
                ]
            )
        ].copy()
        sub["agg_split"] = sub["split"]
    for _, r in sub.iterrows():
        m = str(r["model"])
        imap = internal_map.get(m, {})
        rows.append(
            {
                "round": round_label,
                "track": track,
                "model": m,
                "family": family_map.get(m, track),
                "status": status_map.get(m, "KEPT"),
                "split": str(r["agg_split"]),
                "n_samples": int(r["n_samples"]),
                "subset_accuracy": float(r["subset_accuracy"]),
                "hamming_loss": float(r["hamming_loss"]),
                "micro_f1": float(r["micro_f1"]),
                "macro_f1": float(r["macro_f1"]),
                "macro_f1_present": float(r["macro_f1_present"]),
                "samples_f1": float(r["samples_f1"]),
                "weighted_f1": float(r["weighted_f1"]),
                "micro_pr_auc": float(r["micro_pr_auc"]),
                "macro_pr_auc": float(r["macro_pr_auc"]),
                "macro_pr_auc_present": float(r["macro_pr_auc_present"]),
                "internal_score": float(imap.get("internal_score", np.nan)),
                "cv5_comp": float(imap.get("cv5_comp", np.nan)),
                "gcv5_comp": float(imap.get("gcv5_comp", np.nan)),
                "htm_comp": float(imap.get("htm_comp", np.nan)),
            }
        )
    return rows


def build_unified_benchmark() -> tuple[pd.DataFrame, dict[str, Any]]:
    df_r2 = pd.read_csv(OUTPUTS_DIR / "final_v2_comparison.csv")
    df_da = pd.read_csv(OUTPUTS_DIR / "v3_direction_a_ablations.csv")
    df_da_ms = pd.read_csv(OUTPUTS_DIR / "v3_direction_a_multiseed.csv")
    df_db = pd.read_csv(OUTPUTS_DIR / "v3_direction_b_results.csv")
    df_db_ms = pd.read_csv(OUTPUTS_DIR / "v3_direction_b_multiseed.csv")
    df_st = pd.read_csv(OUTPUTS_DIR / "v3_stacking_results.csv")
    df_st_ms = pd.read_csv(OUTPUTS_DIR / "v3_stacking_multiseed.csv")

    with open(OUTPUTS_DIR / "v3_direction_b_selection_log.json", "r", encoding="utf-8") as f:
        db_log = json.load(f)
    with open(OUTPUTS_DIR / "v3_stacking_best_config.json", "r", encoding="utf-8") as f:
        st_best_cfg = json.load(f)

    retired_db = set(db_log.get("retired_models", ["B3_RealMLP_TD_v3", "B4_TabM_D_v3"]))

    rows: list[dict[str, Any]] = []

    # 1. Round 2 anchors
    df_r2_anchors = df_r2[df_r2["model"].isin(R2_ANCHOR_MODELS)].copy()
    for _, r in df_r2_anchors.iterrows():
        rows.append(
            {
                "round": "R2",
                "track": str(r["track"]),
                "model": str(r["model"]),
                "family": str(r["family"]),
                "status": "R2_ANCHOR",
                "split": str(r["split"]),
                "n_samples": int(r["n_samples"]),
                "subset_accuracy": float(r["subset_accuracy"]),
                "hamming_loss": float(r["hamming_loss"]),
                "micro_f1": float(r["micro_f1"]),
                "macro_f1": float(r["macro_f1"]),
                "macro_f1_present": float(r["macro_f1_present"]),
                "samples_f1": float(r["samples_f1"]),
                "weighted_f1": float(r["weighted_f1"]),
                "micro_pr_auc": float(r["micro_pr_auc"]),
                "macro_pr_auc": float(r["macro_pr_auc"]),
                "macro_pr_auc_present": float(r["macro_pr_auc_present"]),
                "internal_score": float(r["internal_score"]),
                "cv5_comp": float(r["cv5_comp"]),
                "gcv5_comp": float(r["gcv5_comp"]),
                "htm_comp": float(r["htm_comp"]),
            }
        )

    # 2. Direction A V3
    da_family_map = {
        "A_combined_converged_r2": "R2-Anchor-Recheck",
        "A_v3_1_phys": "V3-Phys",
        "A_v3_2_ht_comp_blend": "V3-CompOnlyHTBlend",
        "A_v3_3_prox_lp_tuned": "V3-ProximityTuned",
        "A_v3_4_rare_expert": "V3-RareExpert",
        "A_v3_5_calibrated": "V3-Calibrated",
        "A_v3_best": "V3-DirA-Best",
    }
    da_status_map = {
        "A_combined_converged_r2": "R3_RECHECK_ANCHOR",
        "A_v3_1_phys": "KEPT",
        "A_v3_2_ht_comp_blend": "KEPT",
        "A_v3_3_prox_lp_tuned": "KEPT_WINNER",
        "A_v3_4_rare_expert": "REJECTED_NO_GAIN",
        "A_v3_5_calibrated": "REJECTED_NO_GAIN",
        "A_v3_best": "WINNER_ALIAS",
    }
    da_internal: dict[str, dict[str, float]] = {}
    for _, r in df_da.iterrows():
        m = str(r["model"])
        imap = {
            "internal_score": float(r["internal_score"]),
            "cv5_comp": float(r["cv5_comp"]),
            "gcv5_comp": float(r["gcv5_comp"]),
            "htm_comp": float(r["htm_comp"]),
        }
        da_internal[m] = imap
        rows.append(
            {
                "round": "R3",
                "track": "Direction_A_v3",
                "model": m,
                "family": da_family_map.get(m, str(r.get("stage", "Direction_A_v3"))),
                "status": da_status_map.get(m, "KEPT"),
                "split": str(r["split"]),
                "n_samples": int(r["n_samples"]),
                "subset_accuracy": float(r["subset_accuracy"]),
                "hamming_loss": float(r["hamming_loss"]),
                "micro_f1": float(r["micro_f1"]),
                "macro_f1": float(r["macro_f1"]),
                "macro_f1_present": float(r["macro_f1_present"]),
                "samples_f1": float(r["samples_f1"]),
                "weighted_f1": float(r["weighted_f1"]),
                "micro_pr_auc": float(r["micro_pr_auc"]),
                "macro_pr_auc": float(r["macro_pr_auc"]),
                "macro_pr_auc_present": float(r["macro_pr_auc_present"]),
                **imap,
            }
        )
    rows.extend(_load_multiseed_agg(df_da_ms, "R3", "Direction_A_v3", da_family_map, da_status_map, da_internal))

    # 3. Direction B V3
    db_family_map: dict[str, str] = {}
    db_status_map: dict[str, str] = {}
    db_internal: dict[str, dict[str, float]] = {}
    for _, r in df_db.iterrows():
        m = str(r["model"])
        fam = str(r["family"])
        db_family_map[m] = fam
        if m == "B2_TabICL_v3_LP23":
            st = "KEPT_WINNER"
        elif m in retired_db:
            st = "RETIRED"
        elif m == "B8_XGBoost_v3":
            st = "KEPT_NEW"
        else:
            st = "KEPT"
        db_status_map[m] = st
        imap = {
            "internal_score": float(r["internal_score"]),
            "cv5_comp": float(r["cv5_comp"]),
            "gcv5_comp": float(r["gcv5_comp"]),
            "htm_comp": float(r["htm_comp"]),
        }
        db_internal[m] = imap
        rows.append(
            {
                "round": "R3",
                "track": "Direction_B_v3",
                "model": m,
                "family": fam,
                "status": st,
                "split": str(r["split"]),
                "n_samples": int(r["n_samples"]),
                "subset_accuracy": float(r["subset_accuracy"]),
                "hamming_loss": float(r["hamming_loss"]),
                "micro_f1": float(r["micro_f1"]),
                "macro_f1": float(r["macro_f1"]),
                "macro_f1_present": float(r["macro_f1_present"]),
                "samples_f1": float(r["samples_f1"]),
                "weighted_f1": float(r["weighted_f1"]),
                "micro_pr_auc": float(r["micro_pr_auc"]),
                "macro_pr_auc": float(r["macro_pr_auc"]),
                "macro_pr_auc_present": float(r["macro_pr_auc_present"]),
                **imap,
            }
        )
    rows.extend(_load_multiseed_agg(df_db_ms, "R3", "Direction_B_v3", db_family_map, db_status_map, db_internal))

    # 4. Stacking V3 (rename winning stacker raw name to Stacker_Best_v3 for alignment with multiseed5 & npz)
    win_stacker_raw = str(st_best_cfg.get("winning_stacker") or st_best_cfg.get("best_model") or WIN_STACKER_V3_RAW)
    st_family_map: dict[str, str] = {}
    st_status_map: dict[str, str] = {}
    st_internal: dict[str, dict[str, float]] = {}
    for _, r in df_st.iterrows():
        raw_m = str(r["model"])
        m = "Stacker_Best_v3" if raw_m == win_stacker_raw else raw_m
        fam = str(r["family"])
        st_family_map[m] = fam
        if m == "Stacker_Best_v3":
            st = "KEPT_WINNER"
        elif "Calibrated" in m:
            st = "REJECTED_NO_GAIN"
        else:
            st = "CANDIDATE"
        st_status_map[m] = st
        imap = {
            "internal_score": float(r["internal_score"]),
            "cv5_comp": float(r["cv5_comp"]),
            "gcv5_comp": float(r["gcv5_comp"]),
            "htm_comp": float(r["htm_comp"]),
        }
        st_internal[m] = imap
        rows.append(
            {
                "round": "R3",
                "track": "Cross_Family_Stacking_v3",
                "model": m,
                "family": fam,
                "status": st,
                "split": str(r["split"]),
                "n_samples": int(r["n_samples"]),
                "subset_accuracy": float(r["subset_accuracy"]),
                "hamming_loss": float(r["hamming_loss"]),
                "micro_f1": float(r["micro_f1"]),
                "macro_f1": float(r["macro_f1"]),
                "macro_f1_present": float(r["macro_f1_present"]),
                "samples_f1": float(r["samples_f1"]),
                "weighted_f1": float(r["weighted_f1"]),
                "micro_pr_auc": float(r["micro_pr_auc"]),
                "macro_pr_auc": float(r["macro_pr_auc"]),
                "macro_pr_auc_present": float(r["macro_pr_auc_present"]),
                **imap,
            }
        )
    rows.extend(_load_multiseed_agg(df_st_ms, "R3", "Cross_Family_Stacking_v3", st_family_map, st_status_map, st_internal))

    df_final = pd.DataFrame(rows, columns=FINAL_COLS)

    # JSON summary payload
    json_payload: dict[str, Any] = {
        "schema_columns": FINAL_COLS,
        "r2_anchors": R2_ANCHOR_MODELS,
        "stacker_best_v3_raw_name": win_stacker_raw,
        "retired_direction_b_models": sorted(retired_db),
        "n_rows": int(len(df_final)),
        "n_unique_models": int(df_final["model"].nunique()),
        "models": {},
    }
    for (rnd, mdl), g in df_final.groupby(["round", "model"], sort=False):
        r0 = g.iloc[0]
        splits_dict: dict[str, Any] = {}
        for _, row in g.iterrows():
            splits_dict[str(row["split"])] = {
                "n_samples": int(row["n_samples"]),
                "subset_accuracy": float(row["subset_accuracy"]),
                "hamming_loss": float(row["hamming_loss"]),
                "micro_f1": float(row["micro_f1"]),
                "macro_f1": float(row["macro_f1"]),
                "macro_f1_present": float(row["macro_f1_present"]),
                "samples_f1": float(row["samples_f1"]),
                "weighted_f1": float(row["weighted_f1"]),
                "micro_pr_auc": float(row["micro_pr_auc"]),
                "macro_pr_auc": float(row["macro_pr_auc"]),
                "macro_pr_auc_present": float(row["macro_pr_auc_present"]),
            }
        key = f"{rnd}::{mdl}" if mdl in json_payload["models"] else str(mdl)
        json_payload["models"][key] = {
            "round": str(rnd),
            "track": str(r0["track"]),
            "family": str(r0["family"]),
            "status": str(r0["status"]),
            "internal_score": float(r0["internal_score"]),
            "cv5_comp": float(r0["cv5_comp"]),
            "gcv5_comp": float(r0["gcv5_comp"]),
            "htm_comp": float(r0["htm_comp"]),
            "splits": splits_dict,
        }
    return df_final, json_payload


def _ablation_row(
    track: str,
    component: str,
    variant: str,
    baseline_name: str,
    baseline_internal: float,
    candidate_internal: float,
    cv5_comp: float,
    gcv5_comp: float,
    htm_comp: float,
    dialectical_status: str,
    evidence: str,
) -> dict[str, Any]:
    return {
        "track": track,
        "component": component,
        "variant": variant,
        "baseline_name": baseline_name,
        "baseline_internal_score": float(baseline_internal),
        "candidate_internal_score": float(candidate_internal),
        "delta_internal_score": float(candidate_internal - baseline_internal),
        "cv5_comp": float(cv5_comp),
        "gcv5_comp": float(gcv5_comp),
        "htm_comp": float(htm_comp),
        "dialectical_status": dialectical_status,
        "evidence": evidence,
    }


def build_ablation_audit_summary(df_final: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    with open(OUTPUTS_DIR / "v3_direction_a_selection_log.json", "r", encoding="utf-8") as f:
        da_log = json.load(f)
    with open(OUTPUTS_DIR / "v3_direction_b_selection_log.json", "r", encoding="utf-8") as f:
        db_log = json.load(f)
    with open(OUTPUTS_DIR / "v3_direction_b_best_config.json", "r", encoding="utf-8") as f:
        db_best_cfg = json.load(f)
    with open(OUTPUTS_DIR / "v3_stacking_selection_log.json", "r", encoding="utf-8") as f:
        st_log = json.load(f)
    with open(OUTPUTS_DIR / "v3_stacking_best_config.json", "r", encoding="utf-8") as f:
        st_best_cfg = json.load(f)
    df_r2_full = pd.read_csv(OUTPUTS_DIR / "final_v2_comparison.csv")
    df_st_ms = pd.read_csv(OUTPUTS_DIR / "v3_stacking_multiseed.csv")

    # Helper to look up internal breakdown from df_final
    def _final_lookup(mdl: str, rnd: str | None = None) -> dict[str, float]:
        sub = df_final[df_final["model"] == mdl]
        if rnd is not None:
            sub = sub[sub["round"] == rnd]
        if sub.empty:
            return {"internal_score": np.nan, "cv5_comp": np.nan, "gcv5_comp": np.nan, "htm_comp": np.nan}
        r = sub.iloc[0]
        return {
            "internal_score": float(r["internal_score"]),
            "cv5_comp": float(r["cv5_comp"]),
            "gcv5_comp": float(r["gcv5_comp"]),
            "htm_comp": float(r["htm_comp"]),
        }

    def _split_metric(mdl: str, sp: str, col: str, rnd: str = "R3") -> float:
        sub = df_final[(df_final["round"] == rnd) & (df_final["model"] == mdl) & (df_final["split"] == sp)]
        return float(sub.iloc[0][col]) if not sub.empty else float("nan")

    def _r2_lookup(mdl: str) -> dict[str, float]:
        r = df_r2_full[df_r2_full["model"] == mdl].iloc[0]
        return {
            "internal_score": float(r["internal_score"]),
            "cv5_comp": float(r["cv5_comp"]),
            "gcv5_comp": float(r["gcv5_comp"]),
            "htm_comp": float(r["htm_comp"]),
        }

    rows: list[dict[str, Any]] = []

    # 1. V3 Feature Screening (v3phys vs minphys_r2, joint GroupCV+CV objective)
    fs = da_log["v3_feature_screening"]
    fs_hist = fs["history"]
    h_base = fs_hist[0]
    h_best = max([h for h in fs_hist if h.get("improved") or h["step"] == 0], key=lambda x: x["joint_score"])
    rows.append(
        _ablation_row(
            track="Features_v3",
            component="v3phys_vs_minphys",
            variant=f"selected:{'+'.join(fs['selected_features'])}",
            baseline_name="wt_norm_29_minphys_r2 (RF joint GroupCV+CV screen)",
            baseline_internal=float(fs["base_score"]),
            candidate_internal=float(fs["best_score"]),
            cv5_comp=float(h_best["cv_comp_score"]),
            gcv5_comp=float(h_best["gcv_comp_score"]),
            htm_comp=float("nan"),
            dialectical_status="KEPT",
            evidence=(
                f"Forward Train-600 joint CV (0.7*GroupCV5 + 0.3*CV5) screening selected "
                f"{', '.join(fs['selected_features'])} (+{float(fs['best_score']) - float(fs['base_score']):.4f}); "
                "zro2_nucleator_share and zro2_tio2_log_ratio rejected."
            ),
        )
    )
    for h in fs_hist:
        if h.get("added_feature") in {"zro2_nucleator_share", "zro2_tio2_log_ratio"}:
            rows.append(
                _ablation_row(
                    track="Features_v3",
                    component="v3phys_candidate_pruned",
                    variant=str(h["added_feature"]),
                    baseline_name="v3phys step-2 frontier (joint GroupCV+CV screen)",
                    baseline_internal=float(fs["best_score"]),
                    candidate_internal=float(h["joint_score"]),
                    cv5_comp=float(h["cv_comp_score"]),
                    gcv5_comp=float(h["gcv_comp_score"]),
                    htm_comp=float("nan"),
                    dialectical_status="REJECTED_NO_GAIN",
                    evidence="Negative Train-600 internal joint CV delta vs selected 2-feature frontier.",
                )
            )

    # 2. Direction A V3 ablations
    decisions = {d["stage"]: d for d in da_log["stage_decisions"]}
    r2_a_comb = _final_lookup("A_combined_converged_r2")
    da_v3_1 = _final_lookup("A_v3_1_phys")
    rows.append(
        _ablation_row(
            track="Direction_A_v3",
            component="v3phys_in_DirA",
            variant="A_v3_1_phys (wt_norm + v3phys)",
            baseline_name="A_combined_converged_r2 (minphys_r2)",
            baseline_internal=r2_a_comb["internal_score"],
            candidate_internal=da_v3_1["internal_score"],
            cv5_comp=da_v3_1["cv5_comp"],
            gcv5_comp=da_v3_1["gcv5_comp"],
            htm_comp=da_v3_1["htm_comp"],
            dialectical_status="KEPT",
            evidence=(
                f"Adding v3phys to R2 Dir-A recipe lifted htm_comp ({r2_a_comb['htm_comp']:.4f} -> "
                f"{da_v3_1['htm_comp']:.4f}) and internal_score ({da_v3_1['internal_score'] - r2_a_comb['internal_score']:+.4f})."
            ),
        )
    )

    ht_trials = da_log["a_v3_2_ht_comp_blend_tuning"]
    ht_dec = decisions["A_v3_2_ht_comp_blend"]
    ht_w0 = [
        t
        for t in ht_trials
        if float(t["w_comp"]) == 0.0
        and float(t["p_drop"]) == float(ht_dec["best_p_drop"])
        and float(t["copy_weight"]) == float(ht_dec["best_copy_weight"])
    ][0]
    da_v3_2 = _final_lookup("A_v3_2_ht_comp_blend")
    rows.append(
        _ablation_row(
            track="Direction_A_v3",
            component="CompOnlyHTBlendForest",
            variant=f"A_v3_2_ht_comp_blend (p_drop={ht_dec['best_p_drop']}, copy_w={ht_dec['best_copy_weight']}, w_comp={ht_dec['best_w_comp']})",
            baseline_name="A_v3_2 (w_comp=0.0, no comp-only branch)",
            baseline_internal=float(ht_w0["internal_score"]),
            candidate_internal=da_v3_2["internal_score"],
            cv5_comp=da_v3_2["cv5_comp"],
            gcv5_comp=da_v3_2["gcv5_comp"],
            htm_comp=da_v3_2["htm_comp"],
            dialectical_status="OPTIMIZED",
            evidence=(
                f"Dedicated composition-only branch (w_comp={ht_dec['best_w_comp']}) boosted htm_comp from "
                f"{ht_w0['score_breakdown']['htm_comp']:.4f} to {da_v3_2['htm_comp']:.4f} "
                f"(+{da_v3_2['htm_comp'] - ht_w0['score_breakdown']['htm_comp']:.4f})."
            ),
        )
    )

    prox_trials = da_log["a_v3_3_prox_lp_tuning"]
    best_prox = max([t for t in prox_trials if t.get("step") == "prox_tuning"], key=lambda x: x["internal_score"])
    da_v3_3 = _final_lookup("A_v3_3_prox_lp_tuned")
    rows.append(
        _ablation_row(
            track="Direction_A_v3",
            component="RFProximityRefinerV3",
            variant=f"A_v3_3_prox_lp_tuned (n_est={best_prox['n_estimators']}, mf={best_prox['max_features']}, beta={best_prox['beta']}, top_k={best_prox['top_k']})",
            baseline_name="A_v3_2_ht_comp_blend",
            baseline_internal=da_v3_2["internal_score"],
            candidate_internal=da_v3_3["internal_score"],
            cv5_comp=da_v3_3["cv5_comp"],
            gcv5_comp=da_v3_3["gcv5_comp"],
            htm_comp=da_v3_3["htm_comp"],
            dialectical_status="OPTIMIZED",
            evidence=(
                f"Tree count ({best_prox['n_estimators']}), max_features={best_prox['max_features']}, and leaf proximity "
                f"beta={best_prox['beta']} (top_k={best_prox['top_k']}) achieved best Dir-A V3 internal_score "
                f"{da_v3_3['internal_score']:.4f} ({da_v3_3['internal_score'] - da_v3_2['internal_score']:+.4f})."
            ),
        )
    )

    best_lp_trial = max(
        [t for t in prox_trials if t.get("step") == "lp_tuning"],
        key=lambda x: x["internal_score"],
    )
    rows.append(
        _ablation_row(
            track="Direction_A_v3",
            component="LabelPowersetHybridClassifier_DirA",
            variant=f"LP23 hybrid (lam={best_lp_trial['lam']})",
            baseline_name="A_v3_3_prox_lp_tuned (proximity-only, no LP23)",
            baseline_internal=da_v3_3["internal_score"],
            candidate_internal=float(best_lp_trial["internal_score"]),
            cv5_comp=float(best_lp_trial["score_breakdown"]["cv5_comp"]),
            gcv5_comp=float(best_lp_trial["score_breakdown"]["gcv5_comp"]),
            htm_comp=float(best_lp_trial["score_breakdown"]["htm_comp"]),
            dialectical_status="REJECTED_NO_GAIN",
            evidence=(
                f"LP23 blend inside Dir-A RF degraded internal CV vs proximity-only "
                f"({float(best_lp_trial['internal_score']):.4f} vs {da_v3_3['internal_score']:.4f}); "
                "kept only in TabICL_LP23."
            ),
        )
    )

    re_dec = decisions["A_v3_4_rare_expert"]
    da_v3_4 = _final_lookup("A_v3_4_rare_expert")
    rows.append(
        _ablation_row(
            track="Direction_A_v3",
            component="RareExpertBlendForest",
            variant=f"A_v3_4_rare_expert (best eta={re_dec['best_eta']})",
            baseline_name="A_v3_3_prox_lp_tuned",
            baseline_internal=da_v3_3["internal_score"],
            candidate_internal=da_v3_4["internal_score"],
            cv5_comp=da_v3_4["cv5_comp"],
            gcv5_comp=da_v3_4["gcv5_comp"],
            htm_comp=da_v3_4["htm_comp"],
            dialectical_status="REJECTED_NO_GAIN",
            evidence=(
                f"Balanced rare-phase expert blend lowered gcv5_comp ({da_v3_3['gcv5_comp']:.4f} -> "
                f"{da_v3_4['gcv5_comp']:.4f}) and overall internal_score "
                f"({da_v3_4['internal_score'] - da_v3_3['internal_score']:+.4f})."
            ),
        )
    )

    cal_dec = decisions["A_v3_5_calibrated"]
    cal_cfg = cal_dec["calibrator_config"]
    da_v3_5 = _final_lookup("A_v3_5_calibrated")
    rows.append(
        _ablation_row(
            track="Direction_A_v3",
            component="RegimeAwareCalibrator_DirA",
            variant=f"A_v3_5_calibrated ({cal_cfg['method']}, reg_lambda={cal_cfg['reg_lambda']}, rescue_floor={cal_cfg['rescue_floor']})",
            baseline_name="A_v3_best (uncalibrated)",
            baseline_internal=da_v3_3["internal_score"],
            candidate_internal=da_v3_5["internal_score"],
            cv5_comp=da_v3_5["cv5_comp"],
            gcv5_comp=da_v3_5["gcv5_comp"],
            htm_comp=da_v3_5["htm_comp"],
            dialectical_status="REJECTED_NO_GAIN",
            evidence=(
                f"Nested inner-CV RegimeAwareCalibrator dropped gcv5_comp ({da_v3_3['gcv5_comp']:.4f} -> "
                f"{da_v3_5['gcv5_comp']:.4f}) and htm_comp ({da_v3_3['htm_comp']:.4f} -> {da_v3_5['htm_comp']:.4f})."
            ),
        )
    )

    # 3. Direction B V3 ablations (Deep tabular retirement, RegimeRouted estimators, FE choice, XGB Hessian, Calibrator)
    for r2_name, v3_name, comp_name in [
        ("B3_RealMLP_TD", "B3_RealMLP_TD_v3", "B3_RealMLP_TD_v3 (stabilized)"),
        ("B4_TabM_D", "B4_TabM_D_v3", "B4_TabM_D_v3 (stabilized)"),
    ]:
        r2_m = _r2_lookup(r2_name)
        v3_m = _final_lookup(v3_name, rnd="R3")
        rows.append(
            _ablation_row(
                track="Direction_B_v3",
                component=comp_name,
                variant=f"{v3_name} (threshold<0.8850)",
                baseline_name=f"{r2_name} (R2)",
                baseline_internal=r2_m["internal_score"],
                candidate_internal=v3_m["internal_score"],
                cv5_comp=v3_m["cv5_comp"],
                gcv5_comp=v3_m["gcv5_comp"],
                htm_comp=v3_m["htm_comp"],
                dialectical_status="REPLACED/PRUNED",
                evidence=(
                    f"Even after stabilized GroupCV early stopping + v3phys + HT dropout + comp-only blend, "
                    f"scored {v3_m['internal_score']:.4f} (< 0.8850); retired from active stacking pool."
                ),
            )
        )

    db_cfgs = db_best_cfg.get("model_configs", {})
    for r2_name, v3_name, comp_label, status_val in [
        ("B5_ExtraTrees_v2", "B5_ExtraTrees_v3", "RegimeRoutedDirectionBEstimator_ExtraTrees", "OPTIMIZED"),
        ("B6_CatBoost_v2", "B6_CatBoost_v3", "RegimeRoutedDirectionBEstimator_CatBoost", "OPTIMIZED"),
        ("B7_LightGBM_v2", "B7_LightGBM_v3", "RegimeRoutedDirectionBEstimator_LightGBM", "KEPT"),
        ("B1_TabPFN_v2", "B1_TabPFN_v3", "RegimeRoutedDirectionBEstimator_TabPFN", "OPTIMIZED"),
        ("B2_TabICL_v2_MO", "B2_TabICL_v3_MO", "RegimeRoutedDirectionBEstimator_TabICL_MO", "OPTIMIZED"),
        ("B2_TabICL_v2_LP23", "B2_TabICL_v3_LP23", "RegimeRoutedDirectionBEstimator_TabICL_LP23", "OPTIMIZED"),
    ]:
        r2_m = _r2_lookup(r2_name)
        v3_m = _final_lookup(v3_name, rnd="R3")
        delta_int = v3_m["internal_score"] - r2_m["internal_score"]
        delta_htm = v3_m["htm_comp"] - r2_m["htm_comp"]
        cfg = db_cfgs.get(v3_name, {})
        if v3_name in ("B5_ExtraTrees_v3", "B6_CatBoost_v3", "B7_LightGBM_v3"):
            ev = (
                f"{cfg.get('fe_mode', 'wt_norm_31_v3phys')} + p_drop={cfg.get('p_drop')} + "
                f"alpha={cfg.get('comp_weight_alpha')} + w_comp={cfg.get('w_comp')} moved htm_comp "
                f"({r2_m['htm_comp']:.4f} -> {v3_m['htm_comp']:.4f}, {delta_htm:+.4f}) and "
                f"internal_score ({delta_int:+.4f} vs R2)."
            )
        elif v3_name == "B2_TabICL_v3_LP23":
            ev = (
                f"{cfg.get('fe_mode')} + ht_dropout_p={cfg.get('ht_dropout_p')} + LP23 lam={cfg.get('lam')} + "
                f"w_comp={cfg.get('w_comp')} achieved best single-model internal_score {v3_m['internal_score']:.4f} "
                f"({delta_int:+.4f} vs R2; gcv5_comp {r2_m['gcv5_comp']:.4f} -> {v3_m['gcv5_comp']:.4f})."
            )
        else:
            ev = (
                f"{cfg.get('fe_mode')} + ht_dropout_p={cfg.get('ht_dropout_p')} + w_comp={cfg.get('w_comp')} "
                f"yielded internal_score {v3_m['internal_score']:.4f} ({delta_int:+.4f} vs R2) and "
                f"htm_comp {v3_m['htm_comp']:.4f} ({delta_htm:+.4f})."
            )
        rows.append(
            _ablation_row(
                track="Direction_B_v3",
                component=comp_label,
                variant=v3_name,
                baseline_name=f"{r2_name} (R2)",
                baseline_internal=r2_m["internal_score"],
                candidate_internal=v3_m["internal_score"],
                cv5_comp=v3_m["cv5_comp"],
                gcv5_comp=v3_m["gcv5_comp"],
                htm_comp=v3_m["htm_comp"],
                dialectical_status=status_val,
                evidence=ev,
            )
        )

    # XGBoost v3 (vs R2 best LightGBM/GBDT or vs w_comp=0.0 ablation)
    xgb_trials = [t for t in db_log["tree_gbdt_ablations"] if t["model"] == "B8_XGBoost_v3"]
    xgb_w0 = min([t for t in xgb_trials if float(t["w_comp"]) == 0.0], key=lambda x: x["internal_score"])
    xgb_m = _final_lookup("B8_XGBoost_v3")
    rows.append(
        _ablation_row(
            track="Direction_B_v3",
            component="RegimeRoutedDirectionBEstimator_XGBoost",
            variant="B8_XGBoost_v3 (min_child_weight=0.01, p_drop=0.15, alpha=0.25, w_comp=0.70)",
            baseline_name="B8_XGBoost_v3 (w_comp=0.0 baseline)",
            baseline_internal=float(xgb_w0["internal_score"]),
            candidate_internal=xgb_m["internal_score"],
            cv5_comp=xgb_m["cv5_comp"],
            gcv5_comp=xgb_m["gcv5_comp"],
            htm_comp=xgb_m["htm_comp"],
            dialectical_status="KEPT",
            evidence=(
                "New V3 GBDT family using min_child_weight=0.01 rare-class Hessian fix + "
                f"comp-only blend w_comp=0.70 (htm_comp +{xgb_m['htm_comp'] - xgb_w0['score_breakdown']['htm_comp']:.4f} over w_comp=0)."
            ),
        )
    )

    # Feature-mode selection inside Foundation-ICL (v3phys vs minphys_r2)
    for model_key, trials in [
        ("TabPFN_v3", db_log["tabpfn_ablations"]),
        ("TabICL_v3_MO", db_log["tabicl_mo_ablations"]),
        ("TabICL_v3_LP23", db_log["tabicl_lp23_ablations"]),
    ]:
        min_best = max([t for t in trials if t.get("fe_mode") == "wt_norm_31_minphys_r2"], key=lambda x: x["internal_score"])
        v3p_best = max([t for t in trials if t.get("fe_mode") == "wt_norm_31_v3phys"], key=lambda x: x["internal_score"])
        bd = v3p_best["score_breakdown"]
        rows.append(
            _ablation_row(
                track="Direction_B_v3",
                component=f"v3phys_in_{model_key}",
                variant="wt_norm_31_v3phys (screening)",
                baseline_name="wt_norm_31_minphys_r2 (screening)",
                baseline_internal=float(min_best["internal_score"]),
                candidate_internal=float(v3p_best["internal_score"]),
                cv5_comp=float(bd["cv5_comp"]),
                gcv5_comp=float(bd["gcv5_comp"]),
                htm_comp=float(bd["htm_comp"]),
                dialectical_status="REJECTED_NO_GAIN",
                evidence=f"In Train-600 internal CV screening for {model_key}, minphys_r2 outperformed v3phys; model selected minphys_r2.",
            )
        )

    # Dir-B Tree RegimeAwareCalibrator ablations
    for base_m in ["B5_ExtraTrees_v3", "B6_CatBoost_v3"]:
        cal_trials = [t for t in db_log["tree_calibration_ablations"] if t["base_model"] == base_m]
        best_cal = max(cal_trials, key=lambda x: x["calibrated_internal_score"])
        bd = best_cal["score_breakdown"]
        rows.append(
            _ablation_row(
                track="Direction_B_v3",
                component=f"RegimeAwareCalibrator_{base_m}",
                variant=f"{best_cal['method']} (rescue_floor={best_cal['rescue_floor']})",
                baseline_name=f"{base_m} (uncalibrated)",
                baseline_internal=float(best_cal["base_internal_score"]),
                candidate_internal=float(best_cal["calibrated_internal_score"]),
                cv5_comp=float(bd["cv5_comp"]),
                gcv5_comp=float(bd["gcv5_comp"]),
                htm_comp=float(bd["htm_comp"]),
                dialectical_status="REJECTED_NO_GAIN",
                evidence="Nested inner-CV RegimeAwareCalibrator degraded internal CV score; rejected.",
            )
        )

    # 4. Stacking V3 ablations
    r2_stacker_best_int = float(df_r2_full[df_r2_full["model"] == "Stacker_Best"].iloc[0]["internal_score"])
    r2_logit_int = float(df_r2_full[df_r2_full["model"] == "Meta2_LogitStack_ConcatHTM__core_paradigm"].iloc[0]["internal_score"])

    win_stacker_raw = str(st_best_cfg.get("winning_stacker") or WIN_STACKER_V3_RAW)
    st_best = _final_lookup("Stacker_Best_v3", rnd="R3")
    b2_lp23_g29 = _split_metric("B2_TabICL_v3_LP23", "gen_29", "subset_accuracy")
    st_g29 = _split_metric("Stacker_Best_v3", "gen_29", "subset_accuracy")
    b2_lp23_ms_g29 = _split_metric("B2_TabICL_v3_LP23", "multiseed5_gen_29_mean", "subset_accuracy")
    st_ms_g29 = _split_metric("Stacker_Best_v3", "multiseed5_gen_29_mean", "subset_accuracy")
    b2_lp23_int = _final_lookup("B2_TabICL_v3_LP23", rnd="R3")["internal_score"]
    rows.append(
        _ablation_row(
            track="Cross_Family_Stacking_v3",
            component="MetaV3_RegimeSimplex",
            variant=f"Stacker_Best_v3 ({win_stacker_raw})",
            baseline_name="Stacker_Best (R2)",
            baseline_internal=r2_stacker_best_int,
            candidate_internal=st_best["internal_score"],
            cv5_comp=st_best["cv5_comp"],
            gcv5_comp=st_best["gcv5_comp"],
            htm_comp=st_best["htm_comp"],
            dialectical_status="OPTIMIZED",
            evidence=(
                f"Outperformed R2 Stacker_Best ({st_best['internal_score'] - r2_stacker_best_int:+.4f}) and gained "
                f"{(st_g29 - b2_lp23_g29) * 100:+.2f} pp Gen-29 seed42 / {(st_ms_g29 - b2_lp23_ms_g29) * 100:+.2f} pp "
                f"MultiSeed-5 accuracy over B2_TabICL_v3_LP23 (internal_score "
                f"{st_best['internal_score'] - b2_lp23_int:+.4f} vs TabICL_v3_LP23 single)."
            ),
        )
    )

    simplex_best_name = str(
        df_final[(df_final["round"] == "R3") & (df_final["family"] == "MetaV3_SimplexTuned")]
        .sort_values("internal_score", ascending=False)
        .iloc[0]["model"]
    )
    st_simplex_tuned = _final_lookup(simplex_best_name, rnd="R3")
    rows.append(
        _ablation_row(
            track="Cross_Family_Stacking_v3",
            component="MetaV3_SimplexTuned",
            variant=simplex_best_name,
            baseline_name="Stacker_Best (R2)",
            baseline_internal=r2_stacker_best_int,
            candidate_internal=st_simplex_tuned["internal_score"],
            cv5_comp=st_simplex_tuned["cv5_comp"],
            gcv5_comp=st_simplex_tuned["gcv5_comp"],
            htm_comp=st_simplex_tuned["htm_comp"],
            dialectical_status="KEPT",
            evidence=(
                f"Per-target SLSQP simplex improved {st_simplex_tuned['internal_score'] - r2_stacker_best_int:+.4f} "
                f"over R2 Stacker_Best, runner-up to RegimeSimplex "
                f"({st_simplex_tuned['internal_score'] - st_best['internal_score']:+.4f})."
            ),
        )
    )

    logit_best_name = str(
        df_final[(df_final["round"] == "R3") & (df_final["family"] == "MetaV3_LogitStack")]
        .sort_values("internal_score", ascending=False)
        .iloc[0]["model"]
    )
    st_logit = _final_lookup(logit_best_name, rnd="R3")
    logit_ms_2025 = df_st_ms[
        (df_st_ms["model"] == logit_best_name) & (df_st_ms["split"] == "gen_29") & (df_st_ms["seed"].astype(str) == "2025")
    ]
    logit_collapse_note = (
        f"; Gen-29 seed=2025 collapsed to {float(logit_ms_2025.iloc[0]['subset_accuracy']):.4f}"
        if not logit_ms_2025.empty
        else ""
    )
    rows.append(
        _ablation_row(
            track="Cross_Family_Stacking_v3",
            component="MetaV3_LogitStack",
            variant=logit_best_name,
            baseline_name="Meta2_LogitStack_ConcatHTM__core_paradigm (R2)",
            baseline_internal=r2_logit_int,
            candidate_internal=st_logit["internal_score"],
            cv5_comp=st_logit["cv5_comp"],
            gcv5_comp=st_logit["gcv5_comp"],
            htm_comp=st_logit["htm_comp"],
            dialectical_status="REPLACED/PRUNED",
            evidence=(
                f"Degraded vs R2 LogitStack ({st_logit['internal_score'] - r2_logit_int:+.4f}) and RegimeSimplex "
                f"({st_logit['internal_score'] - st_best['internal_score']:+.4f}){logit_collapse_note}."
            ),
        )
    )

    cal_dec_st = st_log.get("calibration_decision", {})
    cal_best_name = str(
        cal_dec_st.get("best_calibrated_stacker", "MetaV3_Calibrated_RegThresh_L1_RF35__v3_elite_4")
    )
    st_cal = _final_lookup(cal_best_name, rnd="R3")
    rows.append(
        _ablation_row(
            track="Cross_Family_Stacking_v3",
            component="RegimeAwareCalibrator_Stacking",
            variant=cal_best_name,
            baseline_name="Stacker_Best_v3 (uncalibrated)",
            baseline_internal=st_best["internal_score"],
            candidate_internal=st_cal["internal_score"],
            cv5_comp=st_cal["cv5_comp"],
            gcv5_comp=st_cal["gcv5_comp"],
            htm_comp=st_cal["htm_comp"],
            dialectical_status="REJECTED_NO_GAIN",
            evidence=(
                f"Nested RegimeAwareCalibrator dropped internal_score by "
                f"{st_cal['internal_score'] - st_best['internal_score']:+.4f} "
                f"(gcv5_comp {st_best['gcv5_comp']:.4f} -> {st_cal['gcv5_comp']:.4f}); rejected."
            ),
        )
    )

    df_ab = pd.DataFrame(rows)
    ab_json = {
        "n_ablation_entries": int(len(df_ab)),
        "status_counts": {str(k): int(v) for k, v in df_ab["dialectical_status"].value_counts().items()},
        "entries": df_ab.to_dict(orient="records"),
    }
    return df_ab, ab_json


def _phases_to_str(vec: np.ndarray) -> str:
    return "|".join([TARGET_COLS[j] for j in range(len(TARGET_COLS)) if int(vec[j]) == 1]) or "NONE"


def _compute_per_class_rows(
    round_label: str,
    model_name: str,
    split_name: str,
    Y_true: np.ndarray,
    Y_pred: np.ndarray,
    Y_prob: np.ndarray,
) -> list[dict[str, Any]]:
    prec, rec, f1, sup = precision_recall_fscore_support(
        Y_true, Y_pred, average=None, zero_division=0
    )
    rows: list[dict[str, Any]] = []
    for j, col in enumerate(TARGET_COLS):
        yt = Y_true[:, j].astype(int)
        yp = Y_pred[:, j].astype(int)
        tp = int(np.sum((yt == 1) & (yp == 1)))
        fp = int(np.sum((yt == 0) & (yp == 1)))
        fn = int(np.sum((yt == 1) & (yp == 0)))
        if yt.sum() > 0:
            try:
                pr_auc = float(average_precision_score(yt, Y_prob[:, j]))
            except Exception:
                pr_auc = 0.0
        else:
            pr_auc = float("nan")
        rows.append(
            {
                "round": round_label,
                "model": model_name,
                "split": split_name,
                "target": col,
                "is_polymorph_target": int(col in POLYMORPH_PHASES),
                "is_rare_tail": int(col in RARE_TAIL_PHASES),
                "support": int(sup[j]),
                "pred_positives": int(yp.sum()),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": float(prec[j]),
                "recall": float(rec[j]),
                "f1": float(f1[j]),
                "pr_auc": pr_auc,
            }
        )
    return rows


def build_critical_audits() -> tuple[pd.DataFrame, pd.DataFrame]:
    df_merged, X_raw, Y_all_df = load_merged_dataset()
    df_gen, X_gen, Y_gen_df = load_generalization_dataset()
    X_train, X_test, Y_train_df, Y_test_df = get_canonical_split(X_raw, Y_all_df, test_size=0.2, random_state=42)
    test_idx = X_test.index.to_numpy(dtype=int)
    Y_train = Y_train_df.to_numpy(dtype=int)
    Y_test = Y_test_df.to_numpy(dtype=int)
    Y_gen = Y_gen_df.to_numpy(dtype=int)

    a354_mask = np.asarray(get_multicomponent_mask(X_train), dtype=bool)
    flags_test = compute_regime_flags(X_test)[["is_ht_missing", "is_ternary_phase_diagram"]].to_numpy(dtype=int)
    flags_gen = compute_regime_flags(X_gen)[["is_ht_missing", "is_ternary_phase_diagram"]].to_numpy(dtype=int)

    comp_sum_test = df_merged.iloc[test_idx][COMPOSITION_COLS].sum(axis=1).to_numpy(dtype=float)
    non_las_test = df_merged.iloc[test_idx][NON_LAS_COLS].sum(axis=1).to_numpy(dtype=float)
    comp_sum_gen = df_gen[COMPOSITION_COLS].sum(axis=1).to_numpy(dtype=float)
    non_las_gen = df_gen[NON_LAS_COLS].sum(axis=1).to_numpy(dtype=float)

    loaded_archives: dict[str, dict[str, Any]] = {}
    per_class_rows: list[dict[str, Any]] = []

    for rnd, mname, npz_path in AUDIT_MODELS:
        if not npz_path.exists():
            raise FileNotFoundError(f"Missing expected OOF archive: {npz_path}")
        d = np.load(npz_path, allow_pickle=True)
        loaded_archives[mname] = {
            "round": rnd,
            "oof_pred_cv5": d["oof_pred_cv5"],
            "oof_prob_cv5": d["oof_prob_cv5"],
            "oof_pred_group_cv5": d["oof_pred_group_cv5"],
            "oof_prob_group_cv5": d["oof_prob_group_cv5"],
            "oof_pred_ht_masked": d["oof_pred_ht_masked"],
            "oof_prob_ht_masked": d["oof_prob_ht_masked"],
            "test_pred": d["test_pred"],
            "test_prob": d["test_prob"],
            "gen_pred": d["gen_pred"],
            "gen_prob": d["gen_prob"],
        }
        per_class_rows.extend(_compute_per_class_rows(rnd, mname, "train_cv5", Y_train, d["oof_pred_cv5"], d["oof_prob_cv5"]))
        per_class_rows.extend(_compute_per_class_rows(rnd, mname, "train_group_cv5", Y_train, d["oof_pred_group_cv5"], d["oof_prob_group_cv5"]))
        per_class_rows.extend(
            _compute_per_class_rows(
                rnd,
                mname,
                "ht_masked_a354",
                Y_train[a354_mask],
                d["oof_pred_ht_masked"][a354_mask],
                d["oof_prob_ht_masked"][a354_mask],
            )
        )
        per_class_rows.extend(_compute_per_class_rows(rnd, mname, "test_151", Y_test, d["test_pred"], d["test_prob"]))
        per_class_rows.extend(_compute_per_class_rows(rnd, mname, "gen_29", Y_gen, d["gen_pred"], d["gen_prob"]))

    idx_bq = TARGET_COLS.index("β-quartz s.s.")
    idx_bs = TARGET_COLS.index("β-spodumene")
    idx_ld = TARGET_COLS.index("Li2Si2O5(LD)")
    idx_lm = TARGET_COLS.index("Li2SiO3(LM)")

    sample_rows: list[dict[str, Any]] = []

    def _collect_split_samples(
        split_name: str,
        Y_true_sp: np.ndarray,
        flags_sp: np.ndarray,
        comp_sum_sp: np.ndarray,
        non_las_sp: np.ndarray,
        orig_indices: np.ndarray,
        pred_key: str,
        prob_key: str,
    ) -> None:
        n_sp = len(Y_true_sp)
        for i in range(n_sp):
            yt = Y_true_sp[i]
            orig_idx = int(orig_indices[i])
            is_ht_missing = int(flags_sp[i, 0])
            is_ternary = int(flags_sp[i, 1])
            regime = "ternary_phase_diagram" if is_ternary == 1 else "multicomponent"
            cs = float(comp_sum_sp[i])
            nl = float(non_las_sp[i])
            is_conflict = int(split_name == "test_151" and orig_idx in CROSS_SPLIT_CONFLICT_TEST_ORIG_INDICES)

            tag = ""
            if split_name == "gen_29":
                if is_ht_missing == 1:
                    tag = "ht0_multicomp"
                elif i == 17:
                    tag = "wt110_anomaly"
                elif i == 4:
                    tag = "wt100_11_anomaly"
                elif i == 23:
                    tag = "unseen_lp_combo"
                elif i in (0, 3, 7):
                    tag = "gen29_key_polymorph_or_comp"
            elif is_conflict == 1:
                tag = "cross_split_conflict"

            any_err = any(
                not np.array_equal(yt, loaded_archives[m][pred_key][i])
                for _, m, _ in AUDIT_MODELS
            )
            if not tag and not any_err:
                continue
            if not tag:
                tag = f"{split_name}_error"

            for rnd, mname, _ in AUDIT_MODELS:
                yp = loaded_archives[mname][pred_key][i]
                ypr = loaded_archives[mname][prob_key][i]
                exact = int(np.array_equal(yt, yp))
                fp_cols = [TARGET_COLS[j] for j in range(len(TARGET_COLS)) if yt[j] == 0 and yp[j] == 1]
                fn_cols = [TARGET_COLS[j] for j in range(len(TARGET_COLS)) if yt[j] == 1 and yp[j] == 0]
                is_poly_err = int(
                    ("β-quartz s.s." in fp_cols and "β-spodumene" in fn_cols)
                    or ("β-spodumene" in fp_cols and "β-quartz s.s." in fn_cols)
                )
                true_probs = ypr[yt == 1]
                fp_probs = ypr[(yt == 0) & (yp == 1)]
                sample_rows.append(
                    {
                        "round": rnd,
                        "split": split_name,
                        "sample_pos": int(i),
                        "orig_idx": orig_idx,
                        "regime": regime,
                        "sample_tag": tag,
                        "is_ht_missing": is_ht_missing,
                        "is_ternary_phase_diagram": is_ternary,
                        "comp_sum_wt": cs,
                        "non_las_wt": nl,
                        "is_cross_split_conflict": is_conflict,
                        "true_phases": _phases_to_str(yt),
                        "model": mname,
                        "pred_phases": _phases_to_str(yp),
                        "exact_match": exact,
                        "false_positives": "|".join(fp_cols) if fp_cols else "",
                        "false_negatives": "|".join(fn_cols) if fn_cols else "",
                        "is_polymorph_bq_bs_error": is_poly_err,
                        "prob_beta_quartz_ss": float(ypr[idx_bq]),
                        "prob_beta_spodumene": float(ypr[idx_bs]),
                        "prob_li2si2o5": float(ypr[idx_ld]),
                        "prob_li2sio3": float(ypr[idx_lm]),
                        "min_true_prob": float(true_probs.min()) if len(true_probs) > 0 else float("nan"),
                        "max_fp_prob": float(fp_probs.max()) if len(fp_probs) > 0 else float("nan"),
                    }
                )

    _collect_split_samples("gen_29", Y_gen, flags_gen, comp_sum_gen, non_las_gen, np.arange(len(Y_gen)), "gen_pred", "gen_prob")
    _collect_split_samples("test_151", Y_test, flags_test, comp_sum_test, non_las_test, test_idx, "test_pred", "test_prob")

    return pd.DataFrame(sample_rows), pd.DataFrame(per_class_rows)


def main() -> None:
    print("=== M5: Unified Round 3 Benchmark, Dialectical Ablation & Critical Error Audit ===")
    hash_before = verify_raw_hashes()
    print(f"Verified raw CSV SHA256 (before): {list(hash_before.keys())}")

    df_final, json_final = build_unified_benchmark()
    df_final.to_csv(OUTPUTS_DIR / "v3_final_comparison.csv", index=False)
    save_json(json_final, OUTPUTS_DIR / "v3_final_comparison.json")
    print(f"Wrote outputs/v3_final_comparison.csv & .json ({len(df_final)} rows, {df_final['model'].nunique()} unique models)")

    df_ab, json_ab = build_ablation_audit_summary(df_final)
    df_ab.to_csv(OUTPUTS_DIR / "v3_ablation_audit_summary.csv", index=False)
    save_json(json_ab, OUTPUTS_DIR / "v3_ablation_audit_summary.json")
    print(f"Wrote outputs/v3_ablation_audit_summary.csv & .json ({len(df_ab)} entries, statuses={json_ab['status_counts']})")

    df_sample_err, df_per_class = build_critical_audits()
    df_sample_err.to_csv(OUTPUTS_DIR / "v3_critical_error_audit.csv", index=False)
    df_per_class.to_csv(OUTPUTS_DIR / "v3_critical_per_class_audit.csv", index=False)
    print(f"Wrote outputs/v3_critical_error_audit.csv ({len(df_sample_err)} rows)")
    print(f"Wrote outputs/v3_critical_per_class_audit.csv ({len(df_per_class)} rows)")

    # Print concise audit summary to log
    key_models = [
        ("R2", "A0_converged_rf"),
        ("R2", "A_combined_converged"),
        ("R2", "B2_TabICL_v2_LP23"),
        ("R2", "Stacker_Best"),
        ("R3", "A_v3_2_ht_comp_blend"),
        ("R3", "A_v3_best"),
        ("R3", "B5_ExtraTrees_v3"),
        ("R3", "B6_CatBoost_v3"),
        ("R3", "B8_XGBoost_v3"),
        ("R3", "B1_TabPFN_v3"),
        ("R3", "B2_TabICL_v3_MO"),
        ("R3", "B2_TabICL_v3_LP23"),
        ("R3", "Stacker_Best_v3"),
        ("R3", "MetaV3_LogitStack_C0p5_ConcatHTM__v3_elite_4"),
    ]
    print("\n--- Key Model Summary (Internal / HTM_A354 / Test-151 / Gen-29) ---")
    for rnd, m in key_models:
        g = df_final[(df_final["round"] == rnd) & (df_final["model"] == m)]
        if g.empty:
            continue
        r0 = g.iloc[0]
        htm = g[g["split"] == "ht_masked_a354"].iloc[0]
        t151 = g[g["split"] == "test_151"].iloc[0]
        g29 = g[g["split"] == "gen_29"].iloc[0]
        print(
            f"[{rnd}] {m:45s} | int={r0['internal_score']:.4f} (cv5={r0['cv5_comp']:.4f}, gcv5={r0['gcv5_comp']:.4f}, htm={r0['htm_comp']:.4f}) "
            f"| t151 acc={t151['subset_accuracy']:.4f} mf1={t151['macro_f1']:.4f} "
            f"| g29 acc={g29['subset_accuracy']:.4f} uF1={g29['micro_f1']:.4f} pra={g29['macro_pr_auc_present']:.4f}"
        )

    print("\n--- Gen-29 Key Sample Exact Matches (R2 vs R3) ---")
    g29_sub = df_sample_err[(df_sample_err["split"] == "gen_29") & (df_sample_err["sample_pos"].isin([0, 3, 4, 7, 14, 15, 16, 17, 23, 27, 28]))]
    piv = g29_sub.pivot(index="sample_pos", columns="model", values="exact_match")
    cols_ord = [m for _, m, _ in AUDIT_MODELS if m in piv.columns]
    print(piv[cols_ord].to_string())

    hash_after = verify_raw_hashes()
    print(f"\nVerified raw CSV SHA256 (after): {all(v['match'] for v in hash_after.values())}")


if __name__ == "__main__":
    main()

"""Tests for M5 Round 3 audit deliverables, docs numerical consistency, and immutability."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_GEN_PATH, DATA_MERGED_PATH, OUTPUTS_DIR, TARGET_COLS

DOCS_V3_PATH = OUTPUTS_DIR.parent / "docs" / "04_round3_optimization_and_audit.md"

EXPECTED_RAW_SHA256 = {
    DATA_MERGED_PATH: "367330E8C866C6D55A1C83EEE8D594BE0E2B4290C517EA76B502334B72EA98ED",
    DATA_GEN_PATH: "7193CC5EFB2BB5EC6518E39D73C7FA86DFD3B1B9BF4B042CA09CA362FCCC7013",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _parse_markdown_section_table(md_text: str, section_prefix: str) -> list[list[str]]:
    lines = md_text.splitlines()
    in_sec = False
    table_lines: list[str] = []
    for line in lines:
        if line.strip().startswith(section_prefix):
            in_sec = True
            continue
        if in_sec:
            if line.strip().startswith("|"):
                table_lines.append(line.strip())
            elif table_lines:
                break
    assert len(table_lines) >= 3, f"Could not find markdown table under {section_prefix}"
    rows: list[list[str]] = []
    for idx, tl in enumerate(table_lines):
        if idx == 1:  # separator row
            continue
        cells = [c.strip().strip("`") for c in tl.strip("|").split("|")]
        rows.append(cells)
    return rows


def test_raw_csv_sha256_immutable() -> None:
    for p, expected in EXPECTED_RAW_SHA256.items():
        assert p.exists(), f"Missing raw CSV: {p}"
        assert _sha256(p) == expected, f"SHA256 modified on {p}"


def test_round2_outputs_untouched_and_consistent() -> None:
    r2_csv = OUTPUTS_DIR / "final_v2_comparison.csv"
    assert r2_csv.exists()
    df_r2 = pd.read_csv(r2_csv)
    df_v3 = pd.read_csv(OUTPUTS_DIR / "v3_final_comparison.csv")

    r2_anchors = [
        "A0_converged_rf",
        "A_combined_converged",
        "B2_TabICL_v2_LP23",
        "Stacker_Best",
        "Meta2_LogitStack_ConcatHTM__core_paradigm",
    ]
    for m in r2_anchors:
        g2 = df_r2[(df_r2["model"] == m) & (df_r2["split"] == "test_151")].iloc[0]
        g3 = df_v3[(df_v3["round"] == "R2") & (df_v3["model"] == m) & (df_v3["split"] == "test_151")].iloc[0]
        assert np.isclose(g2["subset_accuracy"], g3["subset_accuracy"], atol=1e-12)
        assert np.isclose(g2["internal_score"], g3["internal_score"], atol=1e-12)


def test_v3_audit_files_exist_and_schemas() -> None:
    required = [
        OUTPUTS_DIR / "v3_final_comparison.csv",
        OUTPUTS_DIR / "v3_final_comparison.json",
        OUTPUTS_DIR / "v3_ablation_audit_summary.csv",
        OUTPUTS_DIR / "v3_ablation_audit_summary.json",
        OUTPUTS_DIR / "v3_critical_error_audit.csv",
        OUTPUTS_DIR / "v3_critical_per_class_audit.csv",
        OUTPUTS_DIR / "v3_run_audit.log",
        DOCS_V3_PATH,
    ]
    for p in required:
        assert p.exists(), f"Missing M5 deliverable: {p}"
        assert p.stat().st_size > 0, f"Empty M5 deliverable: {p}"

    df_final = pd.read_csv(OUTPUTS_DIR / "v3_final_comparison.csv")
    expected_final_cols = {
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
    }
    assert expected_final_cols.issubset(df_final.columns)

    for retired_m in ("B3_RealMLP_TD_v3", "B4_TabM_D_v3"):
        sub = df_final[df_final["model"] == retired_m]
        assert not sub.empty
        assert set(sub["status"]) == {"RETIRED"}

    for sp in (
        "train_cv5",
        "train_group_cv5",
        "ht_masked_a354",
        "test_151",
        "gen_29",
        "multiseed5_test_20pct_mean",
        "multiseed5_test_20pct_std",
        "multiseed5_gen_29_mean",
        "multiseed5_gen_29_std",
    ):
        assert sp in set(df_final["split"]), f"Missing split {sp} in v3_final_comparison.csv"

    with open(OUTPUTS_DIR / "v3_final_comparison.json", "r", encoding="utf-8") as f:
        final_json = json.load(f)
    assert final_json["n_rows"] == len(df_final)
    assert final_json["n_unique_models"] == df_final["model"].nunique()

    df_ab = pd.read_csv(OUTPUTS_DIR / "v3_ablation_audit_summary.csv")
    assert set(df_ab["dialectical_status"]).issubset({"KEPT", "OPTIMIZED", "REPLACED/PRUNED", "REJECTED_NO_GAIN"})
    for required_comp in (
        "v3phys_vs_minphys",
        "CompOnlyHTBlendForest",
        "RFProximityRefinerV3",
        "LabelPowersetHybridClassifier_DirA",
        "RareExpertBlendForest",
        "RegimeAwareCalibrator_DirA",
        "B3_RealMLP_TD_v3 (stabilized)",
        "B4_TabM_D_v3 (stabilized)",
        "RegimeRoutedDirectionBEstimator_ExtraTrees",
        "RegimeRoutedDirectionBEstimator_CatBoost",
        "RegimeRoutedDirectionBEstimator_LightGBM",
        "RegimeRoutedDirectionBEstimator_XGBoost",
        "RegimeRoutedDirectionBEstimator_TabPFN",
        "RegimeRoutedDirectionBEstimator_TabICL_MO",
        "RegimeRoutedDirectionBEstimator_TabICL_LP23",
        "RegimeAwareCalibrator_B5_ExtraTrees_v3",
        "RegimeAwareCalibrator_Stacking",
        "MetaV3_RegimeSimplex",
        "MetaV3_SimplexTuned",
        "MetaV3_LogitStack",
    ):
        assert required_comp in set(df_ab["component"]), f"Missing ablation component: {required_comp}"

    with open(OUTPUTS_DIR / "v3_ablation_audit_summary.json", "r", encoding="utf-8") as f:
        ab_json = json.load(f)
    assert ab_json["n_ablation_entries"] == len(df_ab)


def test_critical_error_and_per_class_audits() -> None:
    df_err = pd.read_csv(OUTPUTS_DIR / "v3_critical_error_audit.csv")
    df_pc = pd.read_csv(OUTPUTS_DIR / "v3_critical_per_class_audit.csv")

    expected_models = {
        "A0_converged_rf",
        "A_combined_converged",
        "B2_TabICL_v2_LP23",
        "Stacker_Best",
        "A_v3_2_ht_comp_blend",
        "A_v3_best",
        "B5_ExtraTrees_v3",
        "B2_TabICL_v3_LP23",
        "Stacker_Best_v3",
        "MetaV3_LogitStack_C0p5_ConcatHTM__v3_elite_4",
    }
    assert set(df_err["model"]) == expected_models
    assert set(df_pc["model"]) == expected_models
    assert set(df_pc["target"]) == set(TARGET_COLS)
    assert set(df_pc["split"]) == {"train_cv5", "train_group_cv5", "ht_masked_a354", "test_151", "gen_29"}
    assert len(df_pc) == len(expected_models) * 5 * len(TARGET_COLS)

    g29_pos = set(df_err[df_err["split"] == "gen_29"]["sample_pos"])
    for p in (0, 3, 4, 7, 14, 15, 16, 17, 23, 27, 28):
        assert p in g29_pos, f"Missing Gen-29 sample_pos={p}"

    t151_orig = set(df_err[df_err["split"] == "test_151"]["orig_idx"])
    for oi in (31, 33, 39):
        assert oi in t151_orig, f"Missing Test-151 conflict orig_idx={oi}"


def test_docs_tables_match_outputs_atol() -> None:
    md_text = DOCS_V3_PATH.read_text(encoding="utf-8")
    df_final = pd.read_csv(OUTPUTS_DIR / "v3_final_comparison.csv")
    df_ab = pd.read_csv(OUTPUTS_DIR / "v3_ablation_audit_summary.csv")
    df_pc = pd.read_csv(OUTPUTS_DIR / "v3_critical_per_class_audit.csv")

    # Table 2.1: Core Benchmark
    t21 = _parse_markdown_section_table(md_text, "### 2.1 Core Internal")
    for row in t21[1:]:
        rnd = row[0]
        raw_model_cell = row[2]
        model = raw_model_cell.split(" (")[0].strip().strip("`")
        int_v, cv5_v, gcv5_v, htm_v = float(row[4]), float(row[5]), float(row[6]), float(row[7])
        t151_acc, t151_uf1, t151_mf1 = float(row[8]), float(row[9]), float(row[10])
        g29_acc, g29_uf1, g29_mf1p, g29_prp = float(row[11]), float(row[12]), float(row[13]), float(row[14])

        sub = df_final[(df_final["round"] == rnd) & (df_final["model"] == model)]
        assert not sub.empty, f"Model {rnd}::{model} missing from v3_final_comparison.csv"
        r_t151 = sub[sub["split"] == "test_151"].iloc[0]
        r_g29 = sub[sub["split"] == "gen_29"].iloc[0]
        assert np.isclose(int_v, r_t151["internal_score"], atol=1.1e-4)
        assert np.isclose(cv5_v, r_t151["cv5_comp"], atol=1.1e-4)
        assert np.isclose(gcv5_v, r_t151["gcv5_comp"], atol=1.1e-4)
        assert np.isclose(htm_v, r_t151["htm_comp"], atol=1.1e-4)
        assert np.isclose(t151_acc, r_t151["subset_accuracy"], atol=1.1e-4)
        assert np.isclose(t151_uf1, r_t151["micro_f1"], atol=1.1e-4)
        assert np.isclose(t151_mf1, r_t151["macro_f1"], atol=1.1e-4)
        assert np.isclose(g29_acc, r_g29["subset_accuracy"], atol=1.1e-4)
        assert np.isclose(g29_uf1, r_g29["micro_f1"], atol=1.1e-4)
        assert np.isclose(g29_mf1p, r_g29["macro_f1_present"], atol=1.1e-4)
        assert np.isclose(g29_prp, r_g29["macro_pr_auc_present"], atol=1.1e-4)

    # Table 2.2: MultiSeed-5 Stability
    t22 = _parse_markdown_section_table(md_text, "### 2.2 Post-Hoc MultiSeed-5")
    for row in t22[1:]:
        rnd, model = row[0], row[1]
        sub = df_final[(df_final["round"] == rnd) & (df_final["model"] == model)]
        t_mean = sub[sub["split"] == "multiseed5_test_20pct_mean"].iloc[0]
        t_std = sub[sub["split"] == "multiseed5_test_20pct_std"].iloc[0]
        g_mean = sub[sub["split"] == "multiseed5_gen_29_mean"].iloc[0]
        g_std = sub[sub["split"] == "multiseed5_gen_29_std"].iloc[0]
        assert np.isclose(float(row[2]), t_mean["subset_accuracy"], atol=1.1e-4)
        assert np.isclose(float(row[3]), t_std["subset_accuracy"], atol=1.1e-4)
        assert np.isclose(float(row[4]), t_mean["micro_f1"], atol=1.1e-4)
        assert np.isclose(float(row[5]), t_mean["macro_pr_auc_present"], atol=1.1e-4)
        assert np.isclose(float(row[6]), g_mean["subset_accuracy"], atol=1.1e-4)
        assert np.isclose(float(row[7]), g_std["subset_accuracy"], atol=1.1e-4)
        assert np.isclose(float(row[8]), g_mean["micro_f1"], atol=1.1e-4)
        assert np.isclose(float(row[9]), g_mean["macro_f1_present"], atol=1.1e-4)
        assert np.isclose(float(row[10]), g_mean["macro_pr_auc_present"], atol=1.1e-4)
        assert np.isclose(float(row[11]), g_std["macro_pr_auc_present"], atol=1.1e-4)

    # Table 3: Dialectical Component Audit (strict 1-to-1 coverage of all 27 rows)
    t3 = _parse_markdown_section_table(md_text, "## 3. Dialectical Component Audit")
    assert len(t3[1:]) == len(df_ab), f"Table 3 row count {len(t3[1:])} != ablation CSV {len(df_ab)}"
    for row in t3[1:]:
        comp_cell = row[1]
        if comp_cell.startswith("v3phys_candidate_pruned"):
            m_var = re.search(r"`([^`]+)`\s*\)$", comp_cell)
            assert m_var is not None
            var_name = m_var.group(1)
            sub = df_ab[(df_ab["component"] == "v3phys_candidate_pruned") & (df_ab["variant"] == var_name)]
            assert len(sub) == 1
            r = sub.iloc[0]
            assert np.isclose(float(row[2]), r["baseline_internal_score"], atol=1.1e-4)
            assert np.isclose(float(row[3]), r["candidate_internal_score"], atol=1.1e-4)
            assert np.isclose(float(row[4]), r["delta_internal_score"], atol=1.1e-4)
            assert row[5] == r["dialectical_status"]
            continue
        elif comp_cell in ("B3_RealMLP_TD_v3 (stabilized)", "B4_TabM_D_v3 (stabilized)"):
            comp_key = comp_cell
        else:
            comp_key = comp_cell.split(" (")[0].strip("`")
        sub = df_ab[df_ab["component"] == comp_key]
        assert len(sub) == 1, f"Expected 1 row for component={comp_key}, got {len(sub)}"
        r = sub.iloc[0]
        assert np.isclose(float(row[2]), r["baseline_internal_score"], atol=1.1e-4)
        assert np.isclose(float(row[3]), r["candidate_internal_score"], atol=1.1e-4)
        assert np.isclose(float(row[4]), r["delta_internal_score"], atol=1.1e-4)
        assert row[5] == r["dialectical_status"]

    # Table 4.2: Per-Class Audit
    t42 = _parse_markdown_section_table(md_text, "### 4.2 Per-Class Audit")
    header_models = [h.split(" (")[0].strip("`") for h in t42[0][3:]]
    for row in t42[1:]:
        target = row[0]
        splits_raw = [s.strip("` ") for s in row[2].replace(" F1", "").split("/")]
        split_map = {"GroupCV-5": "train_group_cv5", "HTM_A354": "ht_masked_a354", "Test-151": "test_151", "Gen-29": "gen_29"}
        splits = [split_map[s] for s in splits_raw]
        for col_idx, mdl in enumerate(header_models):
            vals = [float(x.strip()) for x in row[3 + col_idx].split("/")]
            assert len(vals) == len(splits)
            for sp, v in zip(splits, vals):
                pc_row = df_pc[(df_pc["model"] == mdl) & (df_pc["split"] == sp) & (df_pc["target"] == target)].iloc[0]
                assert np.isclose(v, pc_row["f1"], atol=1.1e-4), f"Mismatch {mdl} {sp} {target}: {v} vs {pc_row['f1']}"


def test_docs_formula_attribution_weights_and_ablation_evidence_consistency() -> None:
    md_text = DOCS_V3_PATH.read_text(encoding="utf-8")

    # 1. Exact internal score weights & calibration module attribution
    assert "0.50 * CV5 + 0.30 * GroupCV5 + 0.20 * HTM_A354" not in md_text
    assert "0.40 * CV5 + 0.40 * GroupCV5 + 0.20 * HTM_A354" in md_text
    assert "`RegimeAwareCalibrator` (`src/features_v3.py`)" not in md_text
    assert "`RegimeAwareCalibrator` (`src/calibration_v3.py`)" in md_text

    # 2. Winning stacker Regime_A1 / Regime_A0 / Regime_B weights match live v3_stacking_weights.csv
    st_best = json.loads((OUTPUTS_DIR / "v3_stacking_best_config.json").read_text(encoding="utf-8"))
    win_stacker = st_best["winning_stacker"]
    df_w = pd.read_csv(OUTPUTS_DIR / "v3_stacking_weights.csv")
    w_sub = df_w[df_w["stacker"] == win_stacker]
    assert not w_sub.empty
    mean_w = w_sub.groupby(["weight_type", "level1_model"])["value"].mean()
    a1_icl = float(mean_w.loc[("regime_simplex_a1", "B2_TabICL_v3_LP23")])
    a1_et = float(mean_w.loc[("regime_simplex_a1", "B5_ExtraTrees_v3")])
    a1_rf = float(mean_w.loc[("regime_simplex_a1", "A_v3_best")])
    a0_icl = float(mean_w.loc[("regime_simplex_a0", "B2_TabICL_v3_LP23")])
    a0_et = float(mean_w.loc[("regime_simplex_a0", "B5_ExtraTrees_v3")])
    a0_rf = float(mean_w.loc[("regime_simplex_a0", "A_v3_best")])
    b_icl = float(mean_w.loc[("regime_simplex_b", "B2_TabICL_v3_LP23")])
    b_pfn = float(mean_w.loc[("regime_simplex_b", "B1_TabPFN_v3")])

    assert f"`HT-present multicomponent`: `TabICL_v3_LP23 = {a1_icl:.4f}`" in md_text
    assert f"`HT=0 multicomponent`: `TabICL_v3_LP23 = {a0_icl:.4f}`" in md_text
    assert f"`Ternary phase diagram`: `TabICL_v3_LP23 = {b_icl:.4f}`, `TabPFN_v3 = {b_pfn:.4f}`" in md_text
    assert f"{(a1_et + a1_rf) * 100:.1f}% combined tree weight" in md_text
    assert f"{(a0_et + a0_rf) * 100:.1f}% combined tree weight" in md_text

    # 3. Ablation CSV evidence strings must reflect exact numeric metrics (no stale hardcoded numbers)
    df_ab = pd.read_csv(OUTPUTS_DIR / "v3_ablation_audit_summary.csv")
    by_comp = {str(r["component"]): r for _, r in df_ab.iterrows() if r["component"] != "v3phys_candidate_pruned"}

    cal_st = by_comp["RegimeAwareCalibrator_Stacking"]
    assert f"{float(cal_st['gcv5_comp']):.4f}" in str(cal_st["evidence"])

    lgb = by_comp["RegimeRoutedDirectionBEstimator_LightGBM"]
    assert f"{float(lgb['htm_comp']):.4f}" in str(lgb["evidence"])

    cat = by_comp["RegimeRoutedDirectionBEstimator_CatBoost"]
    assert f"{float(cat['delta_internal_score']):+.4f}" in str(cat["evidence"])

    lp23 = by_comp["RegimeRoutedDirectionBEstimator_TabICL_LP23"]
    assert f"{float(lp23['candidate_internal_score']):.4f}" in str(lp23["evidence"])
    assert f"{float(lp23['gcv5_comp']):.4f}" in str(lp23["evidence"])

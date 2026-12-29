"""Milestone M4 end-to-end consistency, diagnostic control, and audit tests."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    DATA_GEN_PATH,
    DATA_MERGED_PATH,
    DOCS_DIR,
    OUTPUTS_DIR,
    TARGET_COLS,
)

EXPECTED_SHA256_MERGED = "367330E8C866C6D55A1C83EEE8D594BE0E2B4290C517EA76B502334B72EA98ED"
EXPECTED_SHA256_GEN = "7193CC5EFB2BB5EC6518E39D73C7FA86DFD3B1B9BF4B042CA09CA362FCCC7013"

REQUIRED_METRICS = [
    "subset_accuracy",
    "hamming_loss",
    "micro_f1",
    "macro_f1_present",
    "samples_f1",
    "macro_pr_auc_present",
]

EXPECTED_DIR_A_MODELS = [
    "A0_converged_rf",
    "A1_wt_norm_ht_dropout",
    "A1_two_regime_routed",
    "A2_minphys_groupcv",
    "A3_inv_comp_weight",
    "A4_rotation_rf",
    "A4_oblique_rf",
    "A5_cascade_forest",
    "A6_lp23_hybrid_decode",
    "A7_rf_leaf_proximity",
    "A8_polymorph_refiner",
    "A_combined_converged",
]

EXPECTED_DIR_B_MODELS = [
    "B1_TabPFN_v2",
    "B2_TabICL_v2_MO",
    "B2_TabICL_v2_LP23",
    "B3_RealMLP_TD",
    "B4_TabM_D",
    "B5_ExtraTrees_v2",
    "B6_CatBoost_v2",
    "B7_LightGBM_v2",
]

EXPECTED_STACKERS = [
    "Stacker_Best",
    "Meta2_LogitStack_ConcatHTM__core_paradigm",
    "Meta2_LogitStack_ConcatHTM__elite_fast",
    "Meta3_CrossLabel_Logit_ConcatHTM__elite_fast",
]

AUDITED_MODELS = [
    "A0_converged_rf",
    "A_combined_converged",
    "B1_TabPFN_v2",
    "B2_TabICL_v2_LP23",
    "B5_ExtraTrees_v2",
    "Stacker_Best",
    "Meta2_LogitStack_ConcatHTM__core_paradigm",
]


def _sha256_upper(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def _strip_md(cell: str) -> str:
    return cell.strip().strip("*").strip()


def _extract_backtick_name(cell: str) -> str:
    m = re.search(r"`([^`]+)`", cell)
    return m.group(1).strip() if m else _strip_md(cell)


def _parse_slash_nums(cell: str) -> list[float]:
    return [float(_strip_md(p)) for p in cell.split("/")]


def _parse_md_tables(md_text: str) -> list[list[list[str]]]:
    tables: list[list[list[str]]] = []
    current: list[list[str]] = []
    for line in md_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            cells = [_strip_md(c) for c in stripped.strip("|").split("|")]
            if all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                continue
            current.append(cells)
        else:
            if current:
                tables.append(current)
                current = []
    if current:
        tables.append(current)
    return tables


def test_raw_csv_sha256_unchanged() -> None:
    assert _sha256_upper(DATA_MERGED_PATH) == EXPECTED_SHA256_MERGED
    assert _sha256_upper(DATA_GEN_PATH) == EXPECTED_SHA256_GEN

    doc03 = (DOCS_DIR / "03_direction_a_b_benchmark_and_audit.md").read_text(
        encoding="utf-8"
    )
    assert EXPECTED_SHA256_MERGED in doc03
    assert EXPECTED_SHA256_GEN in doc03


def test_final_v2_comparison_csv_and_json_integrity() -> None:
    csv_path = OUTPUTS_DIR / "final_v2_comparison.csv"
    json_path = OUTPUTS_DIR / "final_v2_comparison.json"
    assert csv_path.is_file() and json_path.is_file()

    df = pd.read_csv(csv_path, encoding="utf-8")
    assert not df[REQUIRED_METRICS + ["internal_score"]].isna().any().any()

    models_present = set(df["model"].unique())
    for expected in EXPECTED_DIR_A_MODELS + EXPECTED_DIR_B_MODELS + EXPECTED_STACKERS:
        assert expected in models_present, f"Missing model in final_v2_comparison.csv: {expected}"

    core_splits = {"train_cv5", "train_group_cv5", "ht_masked_a354", "ht_masked_600", "test_151", "gen_29"}
    ms_splits = {
        "multiseed5_test_20pct_mean",
        "multiseed5_test_20pct_std",
        "multiseed5_gen_29_mean",
        "multiseed5_gen_29_std",
    }
    assert set(df["split"].unique()) == (core_splits | ms_splits)

    for model_name in EXPECTED_DIR_A_MODELS + EXPECTED_DIR_B_MODELS + EXPECTED_STACKERS:
        sub_splits = set(df.loc[df["model"] == model_name, "split"].unique())
        assert core_splits.issubset(sub_splits), f"{model_name} missing core splits"

    # MultiSeed-5 splits present for anchor, Dir-A winner, all Dir-B models, and top stackers
    for ms_model in (
        ["A0_converged_rf", "A_combined_converged"]
        + EXPECTED_DIR_B_MODELS
        + ["Stacker_Best", "Meta2_LogitStack_ConcatHTM__core_paradigm"]
    ):
        sub_splits = set(df.loc[df["model"] == ms_model, "split"].unique())
        assert ms_splits.issubset(sub_splits), f"{ms_model} missing MultiSeed-5 splits"

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert "winning_stacker_name" in payload
    assert len(payload["internal_ranking"]) == len(models_present)
    scores = [float(r["internal_score"]) for r in payload["internal_ranking"]]
    assert scores == sorted(scores, reverse=True)
    assert len(payload["models"]) == len(models_present)

    # Cross-check JSON model split records against CSV
    assert set(payload["models"].keys()) == models_present
    csv_lookup = {(r["model"], r["split"]): r for _, r in df.iterrows()}
    for m_name, m_rec in payload["models"].items():
        for split_name, m_metrics in m_rec["splits"].items():
            row = csv_lookup[(m_name, split_name)]
            assert np.isclose(float(m_rec["internal_score"]), float(row["internal_score"]), atol=1e-12)
            for metric in REQUIRED_METRICS:
                assert np.isclose(float(m_metrics[metric]), float(row[metric]), atol=1e-12)


def test_diagnostic_control_comparison_csv_and_json() -> None:
    csv_path = OUTPUTS_DIR / "diagnostic_control_comparison.csv"
    json_path = OUTPUTS_DIR / "diagnostic_control_comparison.json"
    assert csv_path.is_file() and json_path.is_file()

    df = pd.read_csv(csv_path, encoding="utf-8")
    expected_modes = {
        "untouched",
        "train_only_reconcile",
        "full_reconcile_dedup",
        "full_drop_conflicts",
    }
    expected_models = {
        "A0_converged_rf",
        "A_combined_converged",
        "B5_ExtraTrees_v2",
        "B2_TabICL_v2_LP23",
    }
    assert len(df) == 4 * 4 * 3
    assert set(df["control_mode"].unique()) == expected_modes
    assert set(df["model"].unique()) == expected_models
    assert not df[REQUIRED_METRICS].isna().any().any()

    expected_counts = {
        "untouched": (751, 600, 151, "test_151", 0, 0),
        "train_only_reconcile": (746, 595, 151, "test_151", 5, 5),
        "full_reconcile_dedup": (743, 594, 149, "test_149", 8, 8),
        "full_drop_conflicts": (735, 588, 147, "test_147", 0, 16),
    }
    for mode, (n_full, n_tr, n_te, te_split, n_rec, n_drop) in expected_counts.items():
        sub = df[df["control_mode"] == mode]
        assert set(sub["n_full"]) == {n_full}
        assert set(sub["n_train"]) == {n_tr}
        assert set(sub["n_test"]) == {n_te}
        assert set(sub["n_pairs_reconciled"]) == {n_rec}
        assert set(sub["n_rows_dropped"]) == {n_drop}
        assert set(sub["split"].unique()) == {"train_cv5", te_split, "gen_29"}

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(payload["comparison"]) == 48
    meta = payload["controls_metadata"]
    assert meta["train_only_reconcile"]["n_train"] == 595
    assert meta["train_only_reconcile"]["n_test"] == 151
    assert meta["train_only_reconcile"]["untouched_test_preserved"] is True
    assert meta["full_reconcile_dedup"]["n_train"] == 594
    assert meta["full_reconcile_dedup"]["n_test"] == 149

    # Untouched mode must match final_v2_comparison.csv identically
    final_df = pd.read_csv(OUTPUTS_DIR / "final_v2_comparison.csv", encoding="utf-8")
    final_lookup = {(r["model"], r["split"]): r for _, r in final_df.iterrows()}
    for _, row in df[df["control_mode"] == "untouched"].iterrows():
        ref = final_lookup[(row["model"], row["split"])]
        for metric in REQUIRED_METRICS:
            assert np.isclose(float(row[metric]), float(ref[metric]), atol=1e-12)


def test_critical_sample_and_per_class_audits() -> None:
    sample_path = OUTPUTS_DIR / "critical_error_audit.csv"
    pc_path = OUTPUTS_DIR / "critical_per_class_audit.csv"
    assert sample_path.is_file() and pc_path.is_file()

    ea = pd.read_csv(sample_path, encoding="utf-8")
    assert set(ea["model"].unique()) == set(AUDITED_MODELS)
    assert set(ea["split"].unique()) == {"gen_29", "test_151"}

    # Gen-29 HT=0 multi-component rows [14, 15, 16, 27, 28]
    gen_ea = ea[ea["split"] == "gen_29"]
    gen_ht0 = gen_ea[gen_ea["orig_idx"].isin([14, 15, 16, 27, 28])]
    assert len(gen_ht0) == 5 * len(AUDITED_MODELS)
    assert set(gen_ht0["regime"].unique()) == {"Regime_A0_MultiComp_HT0"}
    assert set(gen_ht0["is_ht_missing"].unique()) == {1}
    assert set(gen_ht0["is_ternary_phase_diagram"].unique()) == {0}

    # Gen-29 normalized 110 wt% row [17] and 100.11 wt% row [4]
    row17 = gen_ea[gen_ea["orig_idx"] == 17]
    assert len(row17) == len(AUDITED_MODELS)
    assert np.allclose(row17["comp_sum_wt"].to_numpy(), 110.0)
    assert set(row17["sample_tag"].unique()) == {"wt110_anomaly"}
    assert bool(row17["exact_match"].all())
    assert len(gen_ea[gen_ea["orig_idx"] == 4]) == len(AUDITED_MODELS)

    # Test-151 cross-split conflicting rows [31, 33, 39]
    test_ea = ea[ea["split"] == "test_151"]
    conflict_rows = test_ea[test_ea["orig_idx"].isin([31, 33, 39])]
    assert len(conflict_rows) == 3 * len(AUDITED_MODELS)
    assert bool(conflict_rows["is_cross_split_conflict"].all())

    # Per-class audit across all 7 models x 5 splits x 13 TARGET_COLS
    pc = pd.read_csv(pc_path, encoding="utf-8")
    assert len(pc) == len(AUDITED_MODELS) * 5 * len(TARGET_COLS)
    assert set(pc["model"].unique()) == set(AUDITED_MODELS)
    assert set(pc["split"].unique()) == {
        "train_cv5",
        "train_group_cv5",
        "ht_masked_a354",
        "test_151",
        "gen_29",
    }
    assert set(pc["target"].unique()) == set(TARGET_COLS)

    poly_targets = set(pc.loc[pc["is_polymorph_target"], "target"].unique())
    assert poly_targets == {"β-quartz s.s.", "β-spodumene"}

    rare_targets = set(pc.loc[pc["is_rare_tail"], "target"].unique())
    assert rare_targets == {"KMK", "LiAlSi3O8", "LiAlSi2O6", "Keatite"}

    assert bool((pc["tp"] + pc["fp"] == pc["pred_positives"]).all())
    assert bool((pc["tp"] + pc["fn"] == pc["support"]).all())
    assert np.isfinite(pc[["precision", "recall", "f1"]].to_numpy()).all()


def test_doc_03_matches_csv_and_json_outputs() -> None:
    doc_path = DOCS_DIR / "03_direction_a_b_benchmark_and_audit.md"
    assert doc_path.is_file()
    md_text = doc_path.read_text(encoding="utf-8")

    final_df = pd.read_csv(OUTPUTS_DIR / "final_v2_comparison.csv", encoding="utf-8")
    final_lookup = {(r["model"], r["split"]): r for _, r in final_df.iterrows()}

    ctrl_df = pd.read_csv(OUTPUTS_DIR / "diagnostic_control_comparison.csv", encoding="utf-8")
    ctrl_lookup = {
        (r["control_mode"], r["model"], r["split"]): r for _, r in ctrl_df.iterrows()
    }

    stack_best = json.loads((OUTPUTS_DIR / "stacking_best_config.json").read_text(encoding="utf-8"))
    dir_b_best = json.loads((OUTPUTS_DIR / "direction_b_best_config.json").read_text(encoding="utf-8"))
    dir_a_best = json.loads((OUTPUTS_DIR / "direction_a_best_config.json").read_text(encoding="utf-8"))

    assert stack_best["winning_stacker"] in md_text
    assert f"{stack_best['winning_internal_score']:.4f}" in md_text
    assert dir_b_best["winning_model"] in md_text
    assert f"{dir_b_best['winning_internal_score']:.4f}" in md_text
    assert dir_a_best["winning_model"] in md_text
    assert f"{dir_a_best['winning_internal_score']:.4f}" in md_text

    tables = _parse_md_tables(md_text)
    assert len(tables) == 4

    # Table 0: Direction A ablations (12 rows)
    t_dir_a = tables[0]
    assert len(t_dir_a[1:]) == 12
    for row in t_dir_a[1:]:
        m_name = _extract_backtick_name(row[0])
        assert abs(float(_strip_md(row[1])) - float(final_lookup[(m_name, "train_cv5")]["internal_score"])) < 1.1e-4
        for col_idx, split_name in (
            (2, "train_cv5"),
            (3, "train_group_cv5"),
            (4, "ht_masked_a354"),
            (5, "test_151"),
        ):
            vals = _parse_slash_nums(row[col_idx])
            rec = final_lookup[(m_name, split_name)]
            for v, col in zip(vals, ("subset_accuracy", "micro_f1", "macro_f1_present")):
                assert abs(v - float(rec[col])) < 1.1e-4, f"T0 {m_name} {split_name} {col}"
        vals_gen = _parse_slash_nums(row[6])
        rec_gen = final_lookup[(m_name, "gen_29")]
        for v, col in zip(
            vals_gen,
            ("subset_accuracy", "micro_f1", "macro_f1_present", "macro_pr_auc_present"),
        ):
            assert abs(v - float(rec_gen[col])) < 1.1e-4, f"T0 {m_name} gen_29 {col}"

    # Table 1: Unified V2 comparison (14 rows)
    t_v2 = tables[1]
    assert len(t_v2[1:]) == 14
    for row in t_v2[1:]:
        m_name = _extract_backtick_name(row[1])
        assert abs(float(_strip_md(row[3])) - float(final_lookup[(m_name, "train_cv5")]["internal_score"])) < 1.1e-4
        for col_idx, split_name in (
            (4, "train_cv5"),
            (5, "train_group_cv5"),
            (6, "ht_masked_a354"),
            (7, "test_151"),
        ):
            vals = _parse_slash_nums(row[col_idx])
            rec = final_lookup[(m_name, split_name)]
            for v, col in zip(vals, ("subset_accuracy", "micro_f1", "macro_f1_present")):
                assert abs(v - float(rec[col])) < 1.1e-4, f"T1 {m_name} {split_name} {col}"
        vals_gen = _parse_slash_nums(row[8])
        rec_gen = final_lookup[(m_name, "gen_29")]
        for v, col in zip(vals_gen, ("subset_accuracy", "micro_f1", "macro_pr_auc_present")):
            assert abs(v - float(rec_gen[col])) < 1.1e-4, f"T1 {m_name} gen_29 {col}"

    # Table 2: MultiSeed-5 (12 rows)
    t_ms = tables[2]
    assert len(t_ms[1:]) == 12
    ms_col_specs = [
        (1, "multiseed5_test_20pct", "subset_accuracy"),
        (2, "multiseed5_test_20pct", "micro_f1"),
        (3, "multiseed5_test_20pct", "macro_f1_present"),
        (4, "multiseed5_gen_29", "subset_accuracy"),
        (5, "multiseed5_gen_29", "micro_f1"),
        (6, "multiseed5_gen_29", "macro_pr_auc_present"),
    ]
    for row in t_ms[1:]:
        m_name = _extract_backtick_name(row[0])
        for col_idx, prefix, metric_col in ms_col_specs:
            mean_str, std_str = [s.strip() for s in _strip_md(row[col_idx]).split("±")]
            mean_ref = float(final_lookup[(m_name, f"{prefix}_mean")][metric_col])
            std_ref = float(final_lookup[(m_name, f"{prefix}_std")][metric_col])
            assert abs(float(mean_str) - mean_ref) < 1.1e-4, f"T2 {m_name} {prefix} {metric_col} mean"
            assert abs(float(std_str) - std_ref) < 1.1e-4, f"T2 {m_name} {prefix} {metric_col} std"

    # Table 3: Diagnostic control comparison (16 rows)
    t_ctrl = tables[3]
    assert len(t_ctrl[1:]) == 16
    mode_test_split = {
        "untouched": "test_151",
        "train_only_reconcile": "test_151",
        "full_reconcile_dedup": "test_149",
        "full_drop_conflicts": "test_147",
    }
    current_mode = ""
    for row in t_ctrl[1:]:
        if row[0].strip():
            current_mode = _extract_backtick_name(row[0])
        m_name = _extract_backtick_name(row[1])
        for col_idx, split_name in (
            (2, "train_cv5"),
            (3, mode_test_split[current_mode]),
            (4, "gen_29"),
        ):
            vals = _parse_slash_nums(row[col_idx])
            rec = ctrl_lookup[(current_mode, m_name, split_name)]
            for v, col in zip(vals, ("subset_accuracy", "micro_f1", "macro_f1_present")):
                assert abs(v - float(rec[col])) < 1.1e-4, f"T3 {current_mode} {m_name} {split_name} {col}"

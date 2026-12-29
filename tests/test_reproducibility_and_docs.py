"""Artifact schema, deterministic reproducibility, and doc-vs-output consistency tests."""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.config import (
    DOCS_DIR,
    MULTI_SEEDS,
    OUTPUTS_DIR,
    PAPER_TABLE_1,
    PAPER_TABLE_2,
    RANDOM_SEED,
    TARGET_COLS,
)
from src.data_utils import (
    get_canonical_split,
    load_generalization_dataset,
    load_merged_dataset,
)
from src.features import ACTIVE_COMP_COLS, GlassCeramicFeatureEngineer
from src.metrics import evaluate_multilabel, extract_positive_probs

BASELINE_MODELS = [
    "PaperRepro-RF",
    "PaperRepro-CART",
    "PaperRepro-KNN",
    "PaperRepro-MLP",
    "PaperRepro-XGBoost",
    "Clean-RF-Default",
    "Clean-RF-CVTuned",
]
BASELINE_SPLITS = ["train_in_sample", "train_cv5_oof", "test_151", "gen_29"]
METRIC_COLS = [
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


def _strip_md(cell: str) -> str:
    return cell.strip().strip("*").strip()


def _parse_md_tables(md_text: str) -> list[list[list[str]]]:
    """Extract all markdown tables as lists of rows of stripped cell strings."""
    tables: list[list[list[str]]] = []
    current: list[list[str]] = []
    for line in md_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            cells = [_strip_md(c) for c in stripped.strip("|").split("|")]
            # Skip separator rows like :---:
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


def test_baseline_outputs_exist_and_consistent() -> None:
    json_path = OUTPUTS_DIR / "baseline_metrics.json"
    comp_path = OUTPUTS_DIR / "baseline_comparison.csv"
    pc_path = OUTPUTS_DIR / "baseline_per_class.csv"

    assert json_path.is_file(), f"Missing {json_path}"
    assert comp_path.is_file(), f"Missing {comp_path}"
    assert pc_path.is_file(), f"Missing {pc_path}"

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["dataset_summary"] == {
        "merged_rows": 751,
        "train_rows": 600,
        "test_rows": 151,
        "gen_rows": 29,
        "n_raw_features": 33,
        "n_targets": 13,
    }
    assert set(payload["models"].keys()) == set(BASELINE_MODELS)

    comp_df = pd.read_csv(comp_path, encoding="utf-8")
    assert len(comp_df) == len(BASELINE_MODELS) * len(BASELINE_SPLITS)
    assert not comp_df[METRIC_COLS].isna().any().any()

    for _, row in comp_df.iterrows():
        m_json = payload["models"][row["model"]]["splits"][row["split"]]
        for col in METRIC_COLS:
            assert np.isclose(float(row[col]), float(m_json[col]), atol=1e-12)

    pc_df = pd.read_csv(pc_path, encoding="utf-8")
    assert len(pc_df) == len(BASELINE_MODELS) * len(BASELINE_SPLITS) * len(TARGET_COLS)
    assert set(pc_df["phase"].unique()) == set(TARGET_COLS)


def test_clean_rf_default_deterministic_reproducibility() -> None:
    """Re-running Clean-RF-Default reproduces outputs/baseline_metrics.json identically."""
    payload = json.loads((OUTPUTS_DIR / "baseline_metrics.json").read_text(encoding="utf-8"))
    saved = payload["models"]["Clean-RF-Default"]["splits"]

    _, X_c, Y_c = load_merged_dataset()
    _, X_gen, Y_gen = load_generalization_dataset()
    X_train, X_test, Y_train, Y_test = get_canonical_split(X_c, Y_c)

    rf = RandomForestClassifier(n_estimators=100, random_state=RANDOM_SEED, n_jobs=-1)
    rf.fit(X_train, Y_train)

    for split_name, X_eval, Y_eval in (
        ("test_151", X_test, Y_test),
        ("gen_29", X_gen, Y_gen),
    ):
        m = evaluate_multilabel(
            Y_eval,
            rf.predict(X_eval),
            extract_positive_probs(rf, X_eval),
        )
        for key in (
            "subset_accuracy",
            "hamming_loss",
            "micro_f1",
            "macro_f1_present",
            "samples_f1",
            "macro_pr_auc_present",
        ):
            assert np.isclose(float(m[key]), float(saved[split_name][key]), atol=1e-9)


def test_doc_01_matches_baseline_outputs_and_paper_tables() -> None:
    doc_path = DOCS_DIR / "01_data_and_baseline_summary.md"
    assert doc_path.is_file(), f"Missing {doc_path}"

    comp_df = pd.read_csv(OUTPUTS_DIR / "baseline_comparison.csv", encoding="utf-8")
    lookup = {
        (row["model"], row["split"]): row
        for _, row in comp_df.iterrows()
    }

    tables = _parse_md_tables(doc_path.read_text(encoding="utf-8"))
    assert len(tables) >= 3

    cols_expected = [
        "subset_accuracy",
        "hamming_loss",
        "micro_f1",
        "macro_f1_present",
        "samples_f1",
        "macro_pr_auc_present",
    ]

    # Table 0: Test-151, Table 1: Gen-29, Table 2: Train-CV-5
    t_test, t_gen, t_cv = tables[0], tables[1], tables[2]

    checked_test = 0
    for row in t_test[1:]:
        label = row[0]
        if label.startswith("论文 Table 1 — "):
            alg = label.split("—")[-1].strip()
            ref = PAPER_TABLE_1[alg]
            for idx, k in enumerate(("subset_accuracy", "hamming_loss", "micro_f1"), start=1):
                assert abs(float(row[idx]) - ref[k]) < 1e-4
        elif (label, "test_151") in lookup:
            rec = lookup[(label, "test_151")]
            for idx, col in enumerate(cols_expected, start=1):
                assert abs(float(row[idx]) - float(rec[col])) < 1e-4, f"Test-151 {label} {col}"
            checked_test += 1
    assert checked_test == len(BASELINE_MODELS)

    checked_gen = 0
    for row in t_gen[1:]:
        label = row[0]
        if label.startswith("论文 Table 2 — "):
            alg = label.split("—")[-1].strip()
            ref = PAPER_TABLE_2[alg]
            for idx, k in enumerate(("subset_accuracy", "hamming_loss", "micro_f1"), start=1):
                assert abs(float(row[idx]) - ref[k]) < 1e-4
        elif (label, "gen_29") in lookup:
            rec = lookup[(label, "gen_29")]
            for idx, col in enumerate(cols_expected, start=1):
                assert abs(float(row[idx]) - float(rec[col])) < 1e-4, f"Gen-29 {label} {col}"
            checked_gen += 1
    assert checked_gen == len(BASELINE_MODELS)

    cv_row_map = {
        "PaperRepro-RF (Train In-Sample)": ("PaperRepro-RF", "train_in_sample"),
        "PaperRepro-RF (CV-5 OOF)": ("PaperRepro-RF", "train_cv5_oof"),
        "Clean-RF-Default (CV-5 OOF)": ("Clean-RF-Default", "train_cv5_oof"),
        "Clean-RF-CVTuned (CV-5 OOF)": ("Clean-RF-CVTuned", "train_cv5_oof"),
    }
    checked_cv = 0
    for row in t_cv[1:]:
        label = row[0]
        if label in cv_row_map:
            rec = lookup[cv_row_map[label]]
            for idx, col in enumerate(cols_expected, start=1):
                assert abs(float(row[idx]) - float(rec[col])) < 1e-4, f"CV {label} {col}"
            checked_cv += 1
    assert checked_cv == len(cv_row_map)


def _parse_slash_nums(cell: str) -> list[float]:
    return [float(_strip_md(p)) for p in cell.split("/")]


def _extract_backtick_name(cell: str) -> str:
    m = re.search(r"`([^`]+)`", cell)
    return m.group(1).strip() if m else _strip_md(cell)


def test_milestone2_outputs_exist_and_schemas() -> None:
    required_files = [
        "rf_ablation_results.csv",
        "rf_ablation_results.json",
        "rf_best_config.json",
        "final_model_comparison.csv",
        "final_model_comparison.json",
        "multiseed_stability.csv",
        "group_cv_diagnostic.csv",
        "feature_importance.csv",
        "error_analysis.csv",
    ]
    for fname in required_files:
        assert (OUTPUTS_DIR / fname).is_file(), f"Missing {OUTPUTS_DIR / fname}"

    # 1. Ablation results (34 experiments x 3 splits = 102 rows)
    abl_df = pd.read_csv(OUTPUTS_DIR / "rf_ablation_results.csv", encoding="utf-8")
    abl_json = json.loads((OUTPUTS_DIR / "rf_ablation_results.json").read_text(encoding="utf-8"))
    assert len(abl_df) == 102
    assert set(abl_df["split"].unique()) == {"train_cv5_oof", "test_151", "gen_29"}
    assert not abl_df[METRIC_COLS].isna().any().any()
    assert len(abl_json["experiments"]) == 34

    # 2. Best config matches A1_active31 & Converged-RF
    best_cfg = json.loads((OUTPUTS_DIR / "rf_best_config.json").read_text(encoding="utf-8"))
    assert best_cfg["winner_experiment"] == "A1_active31"
    assert best_cfg["feature_mode"] == "active31"
    assert best_cfg["rf_params"]["n_estimators"] == 200
    assert best_cfg["rf_params"]["max_features"] == "sqrt"
    assert set(best_cfg["oof_thresholds"].keys()) == set(TARGET_COLS)

    # 3. Final model comparison (8 models x 3 splits = 24 rows)
    final_df = pd.read_csv(OUTPUTS_DIR / "final_model_comparison.csv", encoding="utf-8")
    final_json = json.loads(
        (OUTPUTS_DIR / "final_model_comparison.json").read_text(encoding="utf-8")
    )
    expected_final_models = {
        "Clean-RF-Default",
        "Converged-RF",
        "Alt-ExtraTrees",
        "Alt-XGBoost",
        "Alt-LightGBM",
        "Alt-CatBoost",
        "Alt-MLP",
        "Alt-SVC",
    }
    assert len(final_df) == 24
    assert set(final_df["model"].unique()) == expected_final_models
    assert not final_df[METRIC_COLS].isna().any().any()
    final_models_by_name = {m["model"]: m for m in final_json["models"]}
    assert set(final_models_by_name.keys()) == expected_final_models

    for _, row in final_df.iterrows():
        m_json = final_models_by_name[row["model"]]["splits"][row["split"]]
        for col in METRIC_COLS:
            assert np.isclose(float(row[col]), float(m_json[col]), atol=1e-12)

    # Converged-RF matches A1_active31 in ablation results and rf_best_config
    for split_name in ("train_cv5_oof", "test_151", "gen_29"):
        r_fin = final_df[(final_df["model"] == "Converged-RF") & (final_df["split"] == split_name)].iloc[0]
        r_abl = abl_df[(abl_df["model"] == "A1_active31") & (abl_df["split"] == split_name)].iloc[0]
        m_best = best_cfg["metrics_summary"][split_name]
        for col in METRIC_COLS:
            assert np.isclose(float(r_fin[col]), float(r_abl[col]), atol=1e-12)
            assert np.isclose(float(r_fin[col]), float(m_best[col]), atol=1e-12)

    # 4. MultiSeed-5 stability (8 models x 2 splits x (5 seeds + mean + std) = 112 rows)
    ms_df = pd.read_csv(OUTPUTS_DIR / "multiseed_stability.csv", encoding="utf-8")
    assert len(ms_df) == 8 * 2 * (len(MULTI_SEEDS) + 2)
    assert set(ms_df["model"].unique()) == expected_final_models
    assert set(ms_df["split"].unique()) == {"test_20pct", "gen_29"}
    assert not ms_df[METRIC_COLS].isna().any().any()

    # 5. GroupCV-5 diagnostic (4 models x 2 splits = 8 rows)
    gcv_df = pd.read_csv(OUTPUTS_DIR / "group_cv_diagnostic.csv", encoding="utf-8")
    assert len(gcv_df) == 8
    assert set(gcv_df["split"].unique()) == {"Dataset-C-751", "Dataset-A-449"}
    assert set(gcv_df.loc[gcv_df["split"] == "Dataset-C-751", "n_unique_groups"]) == {550}
    assert set(gcv_df.loc[gcv_df["split"] == "Dataset-A-449", "n_unique_groups"]) == {248}
    assert not gcv_df[METRIC_COLS].isna().any().any()

    # 6. Feature importance (31 active features)
    fi_df = pd.read_csv(OUTPUTS_DIR / "feature_importance.csv", encoding="utf-8")
    assert len(fi_df) == 31
    assert set(fi_df["feature"]) == set(ACTIVE_COMP_COLS + ["T_nucleation", "t1", "T_crystal", "t2"])
    assert bool((fi_df["mean_abs_shap"] >= 0.0).all())
    assert bool((fi_df["gini_importance"] >= 0.0).all())

    # 7. Error analysis (151 test_151 + 29 gen_29 = 180 rows)
    err_df = pd.read_csv(OUTPUTS_DIR / "error_analysis.csv", encoding="utf-8")
    assert len(err_df) == 180
    assert int((err_df["split"] == "test_151").sum()) == 151
    assert int((err_df["split"] == "gen_29").sum()) == 29


def test_converged_rf_deterministic_reproducibility() -> None:
    """Re-running Converged-RF (active31, n=200, sqrt) matches final_model_comparison.json."""
    final_json = json.loads(
        (OUTPUTS_DIR / "final_model_comparison.json").read_text(encoding="utf-8")
    )
    final_models_by_name = {m["model"]: m for m in final_json["models"]}
    saved = final_models_by_name["Converged-RF"]["splits"]

    _, X_c, Y_c = load_merged_dataset()
    _, X_gen, Y_gen = load_generalization_dataset()
    X_train, X_test, Y_train, Y_test = get_canonical_split(X_c, Y_c)

    fe = GlassCeramicFeatureEngineer(feature_set="active31")
    X_tr_f = fe.fit_transform(X_train)
    X_te_f = fe.transform(X_test)
    X_ge_f = fe.transform(X_gen)

    rf = RandomForestClassifier(
        n_estimators=200,
        max_features="sqrt",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    rf.fit(X_tr_f, Y_train)

    for split_name, X_eval, Y_eval in (
        ("test_151", X_te_f, Y_test),
        ("gen_29", X_ge_f, Y_gen),
    ):
        m = evaluate_multilabel(
            Y_eval,
            rf.predict(X_eval),
            extract_positive_probs(rf, X_eval),
        )
        for key in (
            "subset_accuracy",
            "hamming_loss",
            "micro_f1",
            "macro_f1_present",
            "samples_f1",
            "macro_pr_auc_present",
        ):
            assert np.isclose(float(m[key]), float(saved[split_name][key]), atol=1e-9)


def test_doc_02_matches_outputs_and_has_valid_urls() -> None:
    doc_path = DOCS_DIR / "02_rf_workflow_and_optimization_guide.md"
    assert doc_path.is_file(), f"Missing {doc_path}"
    md_text = doc_path.read_text(encoding="utf-8")

    abl_df = pd.read_csv(OUTPUTS_DIR / "rf_ablation_results.csv", encoding="utf-8")
    abl_lookup = {(r["model"], r["split"]): r for _, r in abl_df.iterrows()}

    final_df = pd.read_csv(OUTPUTS_DIR / "final_model_comparison.csv", encoding="utf-8")
    final_lookup = {(r["model"], r["split"]): r for _, r in final_df.iterrows()}

    ms_df = pd.read_csv(OUTPUTS_DIR / "multiseed_stability.csv", encoding="utf-8")
    ms_lookup = {(r["model"], r["split"], str(r["seed"])): r for _, r in ms_df.iterrows()}

    gcv_df = pd.read_csv(OUTPUTS_DIR / "group_cv_diagnostic.csv", encoding="utf-8")
    gcv_lookup = {(r["model"], r["split"]): r for _, r in gcv_df.iterrows()}

    tables = _parse_md_tables(md_text)
    assert len(tables) == 6

    # Table 0: Axis A (12 rows)
    t_axis_a = tables[0]
    assert len(t_axis_a[1:]) == 12
    for row in t_axis_a[1:]:
        exp_name = _extract_backtick_name(row[0])
        assert int(row[1]) == int(abl_lookup[(exp_name, "train_cv5_oof")]["n_features_used"])
        for split_col, split_name in ((2, "train_cv5_oof"), (3, "test_151"), (4, "gen_29")):
            vals = _parse_slash_nums(row[split_col])
            rec = abl_lookup[(exp_name, split_name)]
            for v, col in zip(vals, ("subset_accuracy", "micro_f1", "macro_f1_present")):
                assert abs(v - float(rec[col])) < 1.1e-4, f"{exp_name} {split_name} {col}"
        assert abs(float(row[5]) - float(abl_lookup[(exp_name, "gen_29")]["macro_pr_auc_present"])) < 1.1e-4

    # Table 1: Axis B/C/D (19 rows)
    t_axis_bcd = tables[1]
    assert len(t_axis_bcd[1:]) == 19
    for row in t_axis_bcd[1:]:
        exp_name = _extract_backtick_name(row[0])
        for split_col, split_name in ((2, "train_cv5_oof"), (3, "test_151"), (4, "gen_29")):
            vals = _parse_slash_nums(row[split_col])
            rec = abl_lookup[(exp_name, split_name)]
            for v, col in zip(vals, ("subset_accuracy", "micro_f1", "macro_f1_present")):
                assert abs(v - float(rec[col])) < 1.1e-4, f"{exp_name} {split_name} {col}"

    # Table 2: Phase 2 candidates (4 rows)
    t_p2 = tables[2]
    assert len(t_p2[1:]) == 4
    for row in t_p2[1:]:
        exp_name = _extract_backtick_name(row[0])
        for split_col, split_name in ((1, "train_cv5_oof"), (2, "test_151"), (3, "gen_29")):
            vals = _parse_slash_nums(row[split_col])
            rec = abl_lookup[(exp_name, split_name)]
            for v, col in zip(vals, ("subset_accuracy", "micro_f1", "macro_f1_present")):
                assert abs(v - float(rec[col])) < 1.1e-4, f"{exp_name} {split_name} {col}"

    # Table 3: Final model comparison (8 rows)
    t_final = tables[3]
    assert len(t_final[1:]) == 8
    for row in t_final[1:]:
        model_name = _extract_backtick_name(row[0])
        vals_cv = _parse_slash_nums(row[1])
        rec_cv = final_lookup[(model_name, "train_cv5_oof")]
        for v, col in zip(vals_cv, ("subset_accuracy", "micro_f1", "macro_f1_present")):
            assert abs(v - float(rec_cv[col])) < 1.1e-4
        for split_col, split_name in ((2, "test_151"), (3, "gen_29")):
            vals = _parse_slash_nums(row[split_col])
            rec = final_lookup[(model_name, split_name)]
            for v, col in zip(
                vals, ("subset_accuracy", "hamming_loss", "micro_f1", "macro_f1_present")
            ):
                assert abs(v - float(rec[col])) < 1.1e-4, f"{model_name} {split_name} {col}"

    # Table 4: MultiSeed-5 (8 rows)
    t_ms = tables[4]
    assert len(t_ms[1:]) == 8
    ms_col_specs = [
        (1, "test_20pct", "subset_accuracy"),
        (2, "test_20pct", "micro_f1"),
        (3, "test_20pct", "macro_f1_present"),
        (4, "gen_29", "subset_accuracy"),
        (5, "gen_29", "micro_f1"),
        (6, "gen_29", "macro_f1_present"),
    ]
    for row in t_ms[1:]:
        model_name = _extract_backtick_name(row[0])
        for col_idx, split_name, metric_col in ms_col_specs:
            mean_str, std_str = [s.strip() for s in row[col_idx].split("±")]
            mean_ref = float(ms_lookup[(model_name, split_name, "mean")][metric_col])
            std_ref = float(ms_lookup[(model_name, split_name, "std")][metric_col])
            assert abs(float(mean_str) - mean_ref) < 1.1e-4
            assert abs(float(std_str) - std_ref) < 1.1e-4

    # Table 5: GroupCV-5 (4 rows)
    t_gcv = tables[5]
    assert len(t_gcv[1:]) == 4
    for row in t_gcv[1:]:
        model_name = _extract_backtick_name(row[0])
        vals_c = _parse_slash_nums(row[1])
        rec_c = gcv_lookup[(model_name, "Dataset-C-751")]
        for v, col in zip(vals_c, ("subset_accuracy", "micro_f1", "macro_f1_present")):
            assert abs(v - float(rec_c[col])) < 1.1e-4
        vals_a = _parse_slash_nums(row[2])
        rec_a = gcv_lookup[(model_name, "Dataset-A-449")]
        for v, col in zip(
            vals_a, ("subset_accuracy", "hamming_loss", "micro_f1", "macro_pr_auc_present")
        ):
            assert abs(v - float(rec_a[col])) < 1.1e-4

    # Cross-check error analysis counts cited in §4.4
    err_df = pd.read_csv(OUTPUTS_DIR / "error_analysis.csv", encoding="utf-8")
    test_err = err_df[err_df["split"] == "test_151"]
    gen_err = err_df[err_df["split"] == "gen_29"]
    assert int(test_err[test_err["regime"] == "Dataset_B"]["converged_rf_exact_match"].sum()) == 54
    assert int((test_err["regime"] == "Dataset_B").sum()) == 56
    assert int(test_err[test_err["regime"] == "Dataset_A"]["converged_rf_exact_match"].sum()) == 76
    assert int((test_err["regime"] == "Dataset_A").sum()) == 95
    assert int(gen_err[gen_err["regime"] == "Gen_HT_present"]["converged_rf_exact_match"].sum()) == 22
    assert int((gen_err["regime"] == "Gen_HT_present").sum()) == 24
    assert int(gen_err[gen_err["regime"] == "Gen_HT_missing"]["converged_rf_exact_match"].sum()) == 3
    assert int((gen_err["regime"] == "Gen_HT_missing").sum()) == 5

    # External URLs verification (Section 6)
    urls = re.findall(r"https://[^\s`)\]>]+", md_text)
    assert len(urls) >= 12
    for u in urls:
        assert "example.com" not in u and "placeholder" not in u.lower()

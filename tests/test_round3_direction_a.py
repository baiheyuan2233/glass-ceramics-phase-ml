"""Tests for Milestone 2: Direction A V3 (Pure Random Forest V3)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from src.calibration_v3 import get_regime_masks
from src.config import (
    COMPOSITION_COLS,
    DATA_GEN_PATH,
    DATA_MERGED_PATH,
    DATASET_A_COUNT,
    HEAT_TREATMENT_COLS,
    MULTI_SEEDS,
    OUTPUTS_DIR,
    RANDOM_SEED,
    TARGET_COLS,
)
from src.data_utils import (
    get_canonical_split,
    load_generalization_dataset,
    load_merged_dataset,
)
from src.direction_a_v3 import (
    CalibratedDirectionAV3Estimator,
    CompOnlyHTBlendForest,
    RARE_EXPERT_TARGET_INDICES,
    RARE_EXPERT_TARGET_NAMES,
    RFProximityRefinerV3,
    RareExpertBlendForest,
    build_direction_a_v3_templates,
    make_direction_a_v3_estimator,
)
from src.features_v3 import (
    GlassCeramicFeatureEngineerV3,
    is_thermal_or_regime_feature,
    screen_v3_features_joint_cv,
)
from src.metrics import evaluate_multilabel, extract_positive_probs
from src.validation import mask_multicomponent_ht

EXPECTED_SHA256_MERGED = "367330E8C866C6D55A1C83EEE8D594BE0E2B4290C517EA76B502334B72EA98ED"
EXPECTED_SHA256_GEN = "7193CC5EFB2BB5EC6518E39D73C7FA86DFD3B1B9BF4B042CA09CA362FCCC7013"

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

EXPECTED_V3_ABLATION_MODELS = [
    "A_combined_converged_r2",
    "A_v3_1_phys",
    "A_v3_2_ht_comp_blend",
    "A_v3_3_prox_lp_tuned",
    "A_v3_4_rare_expert",
    "A_v3_5_calibrated",
    "A_v3_best",
]


def _sha256_upper(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def _assert_no_blind_keys_recursive(obj: Any, path: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            k_low = str(k).lower()
            assert "test_151" not in k_low, f"Found forbidden key {k} at {path}"
            assert "gen_29" not in k_low, f"Found forbidden key {k} at {path}"
            _assert_no_blind_keys_recursive(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_no_blind_keys_recursive(item, f"{path}[{idx}]")


@pytest.fixture(scope="module")
def sample_data():
    _, X_c, Y_c = load_merged_dataset()
    _, X_gen, Y_gen = load_generalization_dataset()
    X_train, X_test, Y_train, Y_test = get_canonical_split(X_c, Y_c)

    is_a = X_train.index < DATASET_A_COUNT
    X_a_sub = X_train.loc[is_a].iloc[:60].reset_index(drop=True)
    Y_a_sub = Y_train.loc[is_a].iloc[:60].reset_index(drop=True)
    X_b_sub = X_train.loc[~is_a].iloc[:40].reset_index(drop=True)
    Y_b_sub = Y_train.loc[~is_a].iloc[:40].reset_index(drop=True)

    X_tr_sub = pd.concat([X_a_sub, X_b_sub], axis=0).reset_index(drop=True)
    Y_tr_sub = pd.concat([Y_a_sub, Y_b_sub], axis=0).reset_index(drop=True)
    X_ev_sub = pd.concat([X_test.iloc[:15], X_gen], axis=0).reset_index(drop=True)

    return {
        "X_c": X_c,
        "Y_c": Y_c,
        "X_train": X_train,
        "Y_train": Y_train,
        "X_test": X_test,
        "Y_test": Y_test,
        "X_gen": X_gen,
        "Y_gen": Y_gen,
        "X_a_only": X_a_sub,
        "Y_a_only": Y_a_sub,
        "X_b_only": X_b_sub,
        "Y_b_only": Y_b_sub,
        "X_tr_sub": X_tr_sub,
        "Y_tr_sub": Y_tr_sub,
        "X_ev_sub": X_ev_sub,
    }


def test_componly_ht_blend_thermal_stripping_and_regime_a0_blending(sample_data) -> None:
    X_tr = sample_data["X_tr_sub"]
    Y_tr = sample_data["Y_tr_sub"]
    X_a = sample_data["X_a_only"]
    X_b = sample_data["X_b_only"]
    X_gen = sample_data["X_gen"]

    # Deliberately include thermal descriptors in selected_phys_features to verify stripping
    phys_with_thermal = ["optical_basicity", "delta_T", "thermal_budget_ratio", "zro2_tio2_log_ratio"]
    est = CompOnlyHTBlendForest(
        estimator_a=RandomForestClassifier(n_estimators=20, random_state=42, n_jobs=1),
        estimator_b=RandomForestClassifier(n_estimators=20, random_state=42, n_jobs=1),
        componly_estimator=RandomForestClassifier(n_estimators=20, random_state=42, n_jobs=1),
        selected_phys_features=phys_with_thermal,
        p_drop=0.20,
        copy_weight=0.50,
        w_comp=0.45,
        random_state=42,
        n_jobs=1,
    ).fit(X_tr, Y_tr)

    # 1. Thermal/regime features strictly stripped from auxiliary composition-only RF
    comp_cols = est.componly_feature_names_
    assert len(comp_cols) >= 27
    for col in comp_cols:
        assert not is_thermal_or_regime_feature(col), f"Forbidden thermal/regime col leaked: {col}"
    for bad in HEAT_TREATMENT_COLS + ["is_ht_missing", "is_ternary_phase_diagram", "delta_T", "thermal_budget_ratio"]:
        assert bad not in comp_cols
    assert "optical_basicity" in comp_cols
    assert "zro2_tio2_log_ratio" in comp_cols

    # 2. Check Regime_A1, Regime_B, and Regime_A0 blending behavior on Gen-29 + masked A
    X_mix_eval = pd.concat([X_a.iloc[:8], mask_multicomponent_ht(X_a.iloc[:8]), X_b.iloc[:8], X_gen], axis=0).reset_index(drop=True)
    p_blend, p_prim, p_comp, a0_mask = est.predict_components(X_mix_eval)
    masks = get_regime_masks(X_mix_eval)
    assert np.array_equal(a0_mask, masks["A0"])
    assert int(a0_mask.sum()) >= 8 + 5  # 8 masked A + 5 Gen-29 HT=0 rows

    # Regime_A1 and Regime_B must equal P_primary identically
    assert np.allclose(p_blend[masks["A1"]], p_prim[masks["A1"]], atol=1e-12)
    assert np.allclose(p_blend[masks["B"]], p_prim[masks["B"]], atol=1e-12)

    # Regime_A0 must equal (1 - w_comp) * P_primary + w_comp * P_componly
    expected_a0 = (1.0 - 0.45) * p_prim[a0_mask] + 0.45 * p_comp[a0_mask]
    assert np.allclose(p_blend[a0_mask], expected_a0, atol=1e-12)

    # CompOnly branch must produce identical predictions for X_a[:8] whether HT is masked or not
    X_a_masked = mask_multicomponent_ht(X_a.iloc[:8])
    p_comp_unmasked = est.componly_branch_.predict_proba(est.fe_comp_.transform(X_a.iloc[:8]))
    p_comp_masked = est.componly_branch_.predict_proba(est.fe_comp_.transform(X_a_masked))
    assert np.allclose(p_comp_unmasked, p_comp_masked, atol=1e-12)


def test_componly_ht_blend_empty_regime_guards(sample_data) -> None:
    X_a = sample_data["X_a_only"]
    Y_a = sample_data["Y_a_only"]
    X_b = sample_data["X_b_only"]
    Y_b = sample_data["Y_b_only"]
    X_ev = sample_data["X_ev_sub"]

    def _make_est() -> CompOnlyHTBlendForest:
        return CompOnlyHTBlendForest(
            estimator_a=RandomForestClassifier(n_estimators=15, random_state=42, n_jobs=1),
            estimator_b=RandomForestClassifier(n_estimators=15, random_state=42, n_jobs=1),
            componly_estimator=RandomForestClassifier(n_estimators=15, random_state=42, n_jobs=1),
            selected_phys_features=["optical_basicity"],
            p_drop=0.20,
            w_comp=0.40,
            random_state=42,
            n_jobs=1,
        )

    # 1. Pure Regime A fit (has_b_ == False)
    est_a = _make_est().fit(X_a, Y_a)
    assert est_a.has_a_ is True
    assert est_a.has_b_ is False
    for batch in (X_a.iloc[:5], mask_multicomponent_ht(X_a.iloc[:5]), X_b.iloc[:5], X_ev):
        p = est_a.predict_proba(batch)
        y = est_a.predict(batch)
        assert p.shape == (len(batch), 13)
        assert np.isfinite(p).all() and float(p.min()) >= 0.0 and float(p.max()) <= 1.0
        assert y.shape == (len(batch), 13) and set(np.unique(y)).issubset({0, 1})
    assert est_a.predict_proba(X_a.iloc[:0]).shape == (0, 13)
    assert est_a.predict(X_a.iloc[:0]).shape == (0, 13)

    # 2. Pure Regime B fit (has_a_ == False)
    est_b = _make_est().fit(X_b, Y_b)
    assert est_b.has_a_ is False
    assert est_b.has_b_ is True
    assert est_b.componly_branch_ is None
    for batch in (X_a.iloc[:5], mask_multicomponent_ht(X_a.iloc[:5]), X_b.iloc[:5], X_ev):
        p = est_b.predict_proba(batch)
        y = est_b.predict(batch)
        assert p.shape == (len(batch), 13)
        assert np.isfinite(p).all() and float(p.min()) >= 0.0 and float(p.max()) <= 1.0
        assert y.shape == (len(batch), 13) and set(np.unique(y)).issubset({0, 1})


def test_rare_expert_target_masking_and_proximity_v3(sample_data) -> None:
    X_tr = sample_data["X_tr_sub"]
    Y_tr = sample_data["Y_tr_sub"]
    X_ev = sample_data["X_ev_sub"]

    # 1. RFProximityRefinerV3 standalone mixed-regime check
    fe_v3 = GlassCeramicFeatureEngineerV3(
        feature_set="wt_norm_31_v3phys",
        selected_phys_features=["optical_basicity", "zro2_tio2_log_ratio"],
        screen_with_joint_cv=False,
    )
    prox = RFProximityRefinerV3(
        base_estimator=RandomForestClassifier(n_estimators=20, random_state=42, n_jobs=1),
        feature_engineer=fe_v3,
        beta=0.25,
        top_k=10,
        isolate_by_regime=True,
        random_state=42,
        n_jobs=1,
    ).fit(X_tr, Y_tr)
    p_prox = prox.predict_proba(X_ev)
    assert p_prox.shape == (len(X_ev), 13)
    assert np.isfinite(p_prox).all()

    # 2. RareExpertBlendForest strict target masking: non-rare columns untouched
    base = CompOnlyHTBlendForest(
        estimator_a=RandomForestClassifier(n_estimators=20, random_state=42, n_jobs=1),
        estimator_b=RandomForestClassifier(n_estimators=20, random_state=42, n_jobs=1),
        componly_estimator=RandomForestClassifier(n_estimators=20, random_state=42, n_jobs=1),
        selected_phys_features=["optical_basicity", "zro2_tio2_log_ratio"],
        w_comp=0.40,
        random_state=42,
        n_jobs=1,
    )
    rare_est = RareExpertBlendForest(
        base_estimator=base,
        selected_phys_features=["optical_basicity", "zro2_tio2_log_ratio"],
        rare_target_indices=RARE_EXPERT_TARGET_INDICES,
        eta=0.30,
        n_estimators=25,
        random_state=42,
        n_jobs=1,
    ).fit(X_tr, Y_tr)

    p_total = rare_est.predict_proba(X_ev)
    p_base = rare_est.base_estimator_.predict_proba(X_ev)
    p_exp = rare_est.expert_routed_.predict_proba(X_ev)

    non_rare_idx = [j for j in range(13) if j not in RARE_EXPERT_TARGET_INDICES]
    assert len(non_rare_idx) == 13 - len(RARE_EXPERT_TARGET_NAMES) == 8
    assert np.allclose(p_total[:, non_rare_idx], p_base[:, non_rare_idx], atol=1e-12)

    expected_rare = 0.70 * p_base[:, RARE_EXPERT_TARGET_INDICES] + 0.30 * p_exp
    assert np.allclose(p_total[:, RARE_EXPERT_TARGET_INDICES], expected_rare, atol=1e-12)


def test_factory_builders_pure_rf_and_determinism(sample_data) -> None:
    X_tr = sample_data["X_tr_sub"]
    Y_tr = sample_data["Y_tr_sub"]
    X_ev = sample_data["X_ev_sub"]

    cfg = {
        "winning_model": "A_v3_4_rare_expert",
        "best_uncalibrated_model": "A_v3_4_rare_expert",
        "calibrator_accepted": True,
        "state": {
            "fe_mode": "wt_norm_31_v3phys",
            "p_drop": 0.20,
            "copy_weight": 0.50,
            "comp_weight_alpha": 0.50,
            "w_comp": 0.40,
            "n_estimators": 20,
            "max_features": "sqrt",
            "use_proximity": True,
            "beta": 0.25,
            "top_k": 10,
            "use_lp_hybrid": True,
            "lam": 0.75,
            "use_comp_blend": True,
            "use_rare_expert": True,
            "rare_eta": 0.20,
            "rare_n_estimators": 20,
            "calibrator_config": {
                "method": "regime_threshold",
                "reg_lambda": 0.05,
                "min_support": 8,
                "rescue_floor": None,
                "multiseed_inner_splits": 2,
            },
        },
    }
    phys = ["optical_basicity", "zro2_tio2_log_ratio"]

    templates_1 = build_direction_a_v3_templates(cfg, phys, random_state=42, n_jobs=1)
    templates_2 = build_direction_a_v3_templates(cfg, phys, random_state=42, n_jobs=1)
    assert "A_v3_best" in templates_1
    assert "A_v3_5_calibrated" in templates_1

    for name in ("A_v3_1_phys", "A_v3_2_ht_comp_blend", "A_v3_3_prox_lp_tuned", "A_v3_4_rare_expert", "A_v3_best"):
        e1 = templates_1[name].fit(X_tr, Y_tr)
        e2 = templates_2[name].fit(X_tr, Y_tr)
        p1 = e1.predict_proba(X_ev)
        p2 = e2.predict_proba(X_ev)
        y1 = e1.predict(X_ev)
        assert p1.shape == (len(X_ev), 13)
        assert np.isfinite(p1).all() and (p1 >= 0.0).all() and (p1 <= 1.0).all()
        assert set(np.unique(y1)).issubset({0, 1})
        assert np.allclose(p1, p2, atol=1e-12)

    cal_est = make_direction_a_v3_estimator("A_v3_5_calibrated", cfg, phys, random_state=42, n_jobs=1)
    assert isinstance(cal_est, CalibratedDirectionAV3Estimator)
    cal_est.fit(X_tr, Y_tr)
    pc = cal_est.predict_proba(X_ev)
    yc = cal_est.predict(X_ev)
    assert pc.shape == (len(X_ev), 13) and np.isfinite(pc).all()
    assert yc.shape == (len(X_ev), 13) and set(np.unique(yc)).issubset({0, 1})


def test_direction_a_v3_test151_perturbation_invariance(sample_data) -> None:
    X_c = sample_data["X_c"]
    Y_c = sample_data["Y_c"]
    X_test = sample_data["X_test"]
    X_gen = sample_data["X_gen"]

    X_c_pert = X_c.copy()
    Y_c_pert = Y_c.copy()
    X_c_pert.loc[X_test.index, COMPOSITION_COLS] = 0.0
    X_c_pert.loc[X_test.index, "SiO2"] = 999.0
    X_c_pert.loc[X_test.index, HEAT_TREATMENT_COLS] = 4000.0
    Y_c_pert.loc[X_test.index, TARGET_COLS] = 1 - Y_c_pert.loc[X_test.index, TARGET_COLS]

    X_tr_1, _, Y_tr_1, _ = get_canonical_split(X_c, Y_c, random_state=42)
    X_tr_2, _, Y_tr_2, _ = get_canonical_split(X_c_pert, Y_c_pert, random_state=42)

    # Re-screen on Train-600 with fast n_estimators=20
    scr_1 = screen_v3_features_joint_cv(X_tr_1, Y_tr_1, n_estimators=20, random_state=42, n_jobs=1)
    scr_2 = screen_v3_features_joint_cv(X_tr_2, Y_tr_2, n_estimators=20, random_state=42, n_jobs=1)
    assert scr_1["selected_features"] == scr_2["selected_features"]

    cfg = {
        "winning_model": "A_v3_4_rare_expert",
        "state": {"n_estimators": 20, "rare_n_estimators": 20, "w_comp": 0.40, "rare_eta": 0.20},
    }
    est_1 = make_direction_a_v3_estimator("A_v3_best", cfg, scr_1["selected_features"], random_state=42, n_jobs=1).fit(X_tr_1, Y_tr_1)
    est_2 = make_direction_a_v3_estimator("A_v3_best", cfg, scr_2["selected_features"], random_state=42, n_jobs=1).fit(X_tr_2, Y_tr_2)

    assert np.allclose(est_1.predict_proba(X_gen), est_2.predict_proba(X_gen), atol=1e-12)
    assert np.array_equal(est_1.predict(X_gen), est_2.predict(X_gen))


def test_direction_a_v3_artifacts_and_zero_leakage(sample_data) -> None:
    best_path = OUTPUTS_DIR / "v3_direction_a_best_config.json"
    sel_path = OUTPUTS_DIR / "v3_direction_a_selection_log.json"
    abl_csv = OUTPUTS_DIR / "v3_direction_a_ablations.csv"
    abl_json = OUTPUTS_DIR / "v3_direction_a_ablations.json"
    ms_csv = OUTPUTS_DIR / "v3_direction_a_multiseed.csv"

    for p in (best_path, sel_path, abl_csv, abl_json, ms_csv):
        assert p.is_file(), f"Missing Direction A V3 artifact: {p}"

    # 1. Selection log & best_config must contain ZERO test_151 or gen_29 keys
    best_cfg = json.loads(best_path.read_text(encoding="utf-8"))
    sel_log = json.loads(sel_path.read_text(encoding="utf-8"))
    _assert_no_blind_keys_recursive(best_cfg, "best_config")
    _assert_no_blind_keys_recursive(sel_log, "selection_log")

    assert "winning_model" in best_cfg
    assert "selected_phys" in best_cfg
    assert isinstance(best_cfg["winning_internal_score"], float)
    assert len(sel_log["v3_feature_screening"]["selected_features"]) > 0
    assert len(sel_log["a_v3_2_ht_comp_blend_tuning"]) > 0
    assert len(sel_log["a_v3_3_prox_lp_tuning"]) > 0
    assert len(sel_log["a_v3_4_rare_expert_tuning"]) == 4
    assert len(sel_log["a_v3_5_calibration_tuning"]) > 0

    # 2. Ablations CSV & JSON
    abl_df = pd.read_csv(abl_csv, encoding="utf-8")
    assert set(EXPECTED_V3_ABLATION_MODELS).issubset(set(abl_df["model"].unique()))
    expected_splits = {"train_cv5", "train_group_cv5", "ht_masked_a354", "ht_masked_600", "test_151", "gen_29"}
    assert set(abl_df["split"].unique()) == expected_splits
    assert not abl_df[METRIC_COLS + ["internal_score", "cv5_comp", "gcv5_comp", "htm_comp"]].isna().any().any()

    # 3. MultiSeed-5 CSV
    ms_df = pd.read_csv(ms_csv, encoding="utf-8")
    assert set(ms_df["split"].unique()) == {"test_20pct", "gen_29"}
    assert set(ms_df["seed"].astype(str).unique()) == ({str(s) for s in MULTI_SEEDS} | {"mean", "std"})
    assert "A_v3_best" in set(ms_df["model"].unique())
    assert not ms_df[METRIC_COLS].isna().any().any()

    # 4. NPZ files exist and match logged CSV metrics
    Y_train = sample_data["Y_train"]
    Y_test = sample_data["Y_test"]
    Y_gen = sample_data["Y_gen"]
    abl_lookup = {(r["model"], r["split"]): r for _, r in abl_df.iterrows()}

    for model_name in EXPECTED_V3_ABLATION_MODELS:
        npz_path = OUTPUTS_DIR / f"v3_direction_a_oof_{model_name}.npz"
        assert npz_path.is_file(), f"Missing {npz_path}"
        with np.load(npz_path, allow_pickle=False) as data:
            assert list(data["target_cols"]) == TARGET_COLS
            for split_name, y_true, pred_k, prob_k, n_rows in (
                ("train_cv5", Y_train, "oof_pred_cv5", "oof_prob_cv5", 600),
                ("train_group_cv5", Y_train, "oof_pred_group_cv5", "oof_prob_group_cv5", 600),
                ("ht_masked_600", Y_train, "oof_pred_ht_masked", "oof_prob_ht_masked", 600),
                ("test_151", Y_test, "test_pred", "test_prob", 151),
                ("gen_29", Y_gen, "gen_pred", "gen_prob", 29),
            ):
                assert data[pred_k].shape == (n_rows, 13)
                assert data[prob_k].shape == (n_rows, 13)
                assert np.isfinite(data[prob_k]).all()
                m = evaluate_multilabel(y_true, data[pred_k], Y_prob=data[prob_k])
                row = abl_lookup[(model_name, split_name)]
                assert np.isclose(float(m["micro_f1"]), float(row["micro_f1"]), atol=1e-9)
                assert np.isclose(float(m["macro_f1_present"]), float(row["macro_f1_present"]), atol=1e-9)

    # 5. Raw CSV immutability
    assert _sha256_upper(DATA_MERGED_PATH) == EXPECTED_SHA256_MERGED
    assert _sha256_upper(DATA_GEN_PATH) == EXPECTED_SHA256_GEN

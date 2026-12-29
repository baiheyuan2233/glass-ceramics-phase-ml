"""Tests for Milestone 1: V3 domain descriptors, joint CV screening, and regime calibration."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from src.calibration_v3 import (
    RegimeAwareCalibrator,
    apply_regime_thresholds_and_rescue,
    evaluate_3way_internal_cv_calibrated,
    get_inner_groupcv_splits,
    get_regime_masks,
)
from src.config import (
    COMPOSITION_COLS,
    DATA_GEN_PATH,
    DATA_MERGED_PATH,
    HEAT_TREATMENT_COLS,
    MOLAR_MASS,
    RAW_FEATURE_COLS,
    TARGET_COLS,
)
from src.data_utils import (
    get_canonical_split,
    get_composition_groups,
    load_generalization_dataset,
    load_merged_dataset,
)
from src.features import ACTIVE_COMP_COLS
from src.features_v2 import MINPHYS_CANDIDATE_POOL
from src.features_v3 import (
    MAX_V3_PHYS_FEATURES,
    R2_CURATED_MINPHYS_FEATURES,
    V3_CANDIDATE_POOL,
    V3_COMPOSITION_ONLY_DESCRIPTORS,
    V3_EXTRA_DESCRIPTORS,
    GlassCeramicFeatureEngineerV3,
    compute_domain_descriptors_v3,
    is_thermal_or_regime_feature,
    screen_v3_features_joint_cv,
)
from src.validation import get_train_groupcv5_splits, mask_multicomponent_ht

EXPECTED_SHA256_MERGED = "367330E8C866C6D55A1C83EEE8D594BE0E2B4290C517EA76B502334B72EA98ED"
EXPECTED_SHA256_GEN = "7193CC5EFB2BB5EC6518E39D73C7FA86DFD3B1B9BF4B042CA09CA362FCCC7013"


def _sha256_upper(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def _make_empty_raw_df(n_rows: int) -> pd.DataFrame:
    return pd.DataFrame(0.0, index=range(n_rows), columns=RAW_FEATURE_COLS)


@pytest.fixture(scope="module")
def datasets():
    _, X_c, Y_c = load_merged_dataset()
    _, X_gen, Y_gen = load_generalization_dataset()
    X_train, X_test, Y_train, Y_test = get_canonical_split(X_c, Y_c)
    return {
        "X_c": X_c,
        "Y_c": Y_c,
        "X_gen": X_gen,
        "Y_gen": Y_gen,
        "X_train": X_train,
        "X_test": X_test,
        "Y_train": Y_train,
        "Y_test": Y_test,
    }


def test_v3_descriptors_finiteness_srtio3_edges_and_physics(datasets) -> None:
    X_train = datasets["X_train"]
    X_gen = datasets["X_gen"]

    # 1. Finiteness on Train-600 and Gen-29 (incl. wt=100.11 row 4 and wt=110.00 row 17)
    dom_tr = compute_domain_descriptors_v3(X_train)
    dom_gen = compute_domain_descriptors_v3(X_gen)
    for col in V3_EXTRA_DESCRIPTORS:
        assert col in dom_tr.columns
        assert col in dom_gen.columns

    assert np.isfinite(dom_tr.to_numpy()).all()
    assert np.isfinite(dom_gen.to_numpy()).all()

    # HT=0 rows in Gen-29 [14, 15, 16, 27, 28] must have thermal_budget_ratio == 0.0
    for idx in [14, 15, 16, 27, 28]:
        assert float(dom_gen.iloc[idx]["is_ht_missing"]) == 1.0
        assert float(dom_gen.iloc[idx]["thermal_budget_ratio"]) == 0.0

    # 2. Synthetic SrTiO3 & zero-LAS / zero-HT edge rows
    edge = _make_empty_raw_df(6)
    # Row 0: Pure SrTiO3-like (zero Li2O, Al2O3, SiO2)
    edge.loc[0, ["SrO", "TiO2", "ZrO2", "B2O3"]] = [45.0, 35.0, 5.0, 15.0]
    edge.loc[0, HEAT_TREATMENT_COLS] = [680.0, 2.0, 920.0, 3.0]
    # Row 1: SrTiO3 + SiO2 with Li2O=0, Al2O3=0, HT=0
    edge.loc[1, ["SrO", "TiO2", "SiO2"]] = [40.0, 35.0, 25.0]
    # Row 2: Pure ZrO2 nucleator (TiO2=0)
    edge.loc[2, ["SiO2", "Al2O3", "Li2O", "ZrO2"]] = [65.0, 20.0, 10.0, 5.0]
    # Row 3: Balanced ZrO2_mol == TiO2_mol (using molar masses)
    edge.loc[3, ["SiO2", "Al2O3", "Li2O", "ZrO2", "TiO2"]] = [
        65.0,
        20.0,
        10.0,
        MOLAR_MASS["ZrO2"],
        MOLAR_MASS["TiO2"],
    ]
    # Row 4: Pure TiO2 nucleator (ZrO2=0)
    edge.loc[4, ["SiO2", "Al2O3", "Li2O", "TiO2"]] = [65.0, 20.0, 10.0, 5.0]
    # Row 5: Ideal keatite s.s. (1 Li2O : 1 Al2O3 : 6 SiO2)
    m_li = MOLAR_MASS["Li2O"]
    m_al = MOLAR_MASS["Al2O3"]
    m_si = 6.0 * MOLAR_MASS["SiO2"]
    tot = m_li + m_al + m_si
    edge.loc[5, ["Li2O", "Al2O3", "SiO2"]] = [
        100.0 * m_li / tot,
        100.0 * m_al / tot,
        100.0 * m_si / tot,
    ]
    edge.loc[5, HEAT_TREATMENT_COLS] = [700.0, 1.0, 900.0, 2.0]

    dom_edge = compute_domain_descriptors_v3(edge)
    assert np.isfinite(dom_edge.to_numpy()).all()

    # Zero-LAS row 0 safety; row 1 has SiO2=25 (Li2O=0, Al2O3=0) -> distance to (1/8, 1/8, 6/8) from (0, 0, 1)
    assert float(dom_edge.loc[0, "stoich_dist_keatite"]) == 1.0
    assert float(dom_edge.loc[0, "excess_Li2O_Al2O3_norm"]) == 0.0
    assert float(dom_edge.loc[0, "excess_SiO2_spodumene_mol"]) == 0.0
    assert np.isclose(float(dom_edge.loc[1, "stoich_dist_keatite"]), np.sqrt(6.0 / 64.0), atol=1e-7)
    assert float(dom_edge.loc[1, "thermal_budget_ratio"]) == 0.0

    # zro2_tio2_log_ratio monotonicity: pure-ZrO2 > balanced > pure-TiO2
    lr_zro2 = float(dom_edge.loc[2, "zro2_tio2_log_ratio"])
    lr_bal = float(dom_edge.loc[3, "zro2_tio2_log_ratio"])
    lr_tio2 = float(dom_edge.loc[4, "zro2_tio2_log_ratio"])
    assert lr_zro2 > 0.0
    assert np.isclose(lr_bal, 0.0, atol=1e-9)
    assert lr_tio2 < 0.0
    assert lr_zro2 > lr_bal > lr_tio2

    # Ideal keatite distance == 0.0 and excess_SiO2_spodumene_mol > 0
    assert np.isclose(float(dom_edge.loc[5, "stoich_dist_keatite"]), 0.0, atol=1e-7)
    assert float(dom_edge.loc[5, "excess_SiO2_spodumene_mol"]) > 0.0
    assert float(dom_edge.loc[5, "thermal_budget_ratio"]) > 0.0

    # All-zero degenerate row
    zero_row = _make_empty_raw_df(1)
    dom_zero = compute_domain_descriptors_v3(zero_row)
    assert np.isfinite(dom_zero.to_numpy()).all()
    assert float(dom_zero.loc[0, "zro2_tio2_log_ratio"]) == 0.0


def test_v3_candidate_pools_and_componly_stripping(datasets) -> None:
    X_train = datasets["X_train"]
    Y_train = datasets["Y_train"]
    X_gen = datasets["X_gen"]

    # Candidate pool composition & componly filtering
    assert set(MINPHYS_CANDIDATE_POOL).issubset(set(V3_CANDIDATE_POOL))
    assert set(V3_EXTRA_DESCRIPTORS).issubset(set(V3_CANDIDATE_POOL))
    assert "delta_T" in V3_CANDIDATE_POOL
    assert "thermal_budget_ratio" in V3_CANDIDATE_POOL

    for col in V3_COMPOSITION_ONLY_DESCRIPTORS:
        assert not is_thermal_or_regime_feature(col)
    assert "delta_T" not in V3_COMPOSITION_ONLY_DESCRIPTORS
    assert "thermal_budget_ratio" not in V3_COMPOSITION_ONLY_DESCRIPTORS

    # Test GlassCeramicFeatureEngineerV3 modes
    fe_reg = GlassCeramicFeatureEngineerV3(feature_set="wt_norm_31_regime").fit(X_train, Y_train)
    assert fe_reg.transform(X_gen).shape == (29, 33)

    from src.features_v2 import GlassCeramicFeatureEngineerV2

    fe_r2 = GlassCeramicFeatureEngineerV3(feature_set="wt_norm_31_minphys_r2").fit(X_train, Y_train)
    fe_v2_ref = GlassCeramicFeatureEngineerV2(
        feature_set="wt_norm_31_minphys", selected_phys_features=R2_CURATED_MINPHYS_FEATURES
    ).fit(X_train, Y_train)
    assert fe_r2.selected_phys_features_ == fe_v2_ref.selected_phys_features_
    assert np.allclose(
        fe_r2.transform(X_gen).to_numpy(),
        fe_v2_ref.transform(X_gen).to_numpy(),
        atol=1e-12,
    )

    # CompOnly mode explicitly strips HT cols, regime flags, and thermal descriptors
    # even when thermal descriptors are passed in selected_phys_features
    fe_comp = GlassCeramicFeatureEngineerV3(
        feature_set="wt_norm_27_componly",
        selected_phys_features=[
            "optical_basicity",
            "delta_T",
            "thermal_budget_ratio",
            "zro2_tio2_log_ratio",
            "divalent_modifiers_mol",
        ],
    ).fit(X_train, Y_train)
    comp_cols = list(fe_comp.get_feature_names_out())
    assert set(ACTIVE_COMP_COLS).issubset(set(comp_cols))
    for bad in HEAT_TREATMENT_COLS + ["is_ht_missing", "is_ternary_phase_diagram", "delta_T", "thermal_budget_ratio"]:
        assert bad not in comp_cols
    assert "optical_basicity" in comp_cols
    assert "zro2_tio2_log_ratio" in comp_cols
    assert "divalent_modifiers_mol" in comp_cols

    # CompOnly features must be strictly invariant to HT masking
    X_gen_masked = mask_multicomponent_ht(X_gen)
    assert np.allclose(
        fe_comp.transform(X_gen).to_numpy(),
        fe_comp.transform(X_gen_masked).to_numpy(),
        atol=1e-12,
    )


def test_screen_v3_features_joint_cv_zero_leakage_and_constraints(datasets) -> None:
    X_c = datasets["X_c"]
    Y_c = datasets["Y_c"]
    X_train = datasets["X_train"]
    Y_train = datasets["Y_train"]
    X_test = datasets["X_test"]
    X_gen = datasets["X_gen"]

    # 1. Perturb Test-151 severely -> screening & transformed Gen-29 must be identical
    X_c_pert = X_c.copy()
    Y_c_pert = Y_c.copy()
    X_c_pert.loc[X_test.index, COMPOSITION_COLS] = 0.0
    X_c_pert.loc[X_test.index, "SiO2"] = 999.0
    X_c_pert.loc[X_test.index, HEAT_TREATMENT_COLS] = 5000.0
    Y_c_pert.loc[X_test.index, TARGET_COLS] = 1 - Y_c_pert.loc[X_test.index, TARGET_COLS]

    X_tr_clean, _, Y_tr_clean, _ = get_canonical_split(X_c, Y_c)
    X_tr_pert, _, Y_tr_pert, _ = get_canonical_split(X_c_pert, Y_c_pert)

    res_a = screen_v3_features_joint_cv(
        X_tr_clean,
        Y_tr_clean,
        max_features=MAX_V3_PHYS_FEATURES,
        n_estimators=25,
        min_gain=1e-4,
        patience=2,
        random_state=42,
    )
    res_b = screen_v3_features_joint_cv(
        X_tr_pert,
        Y_tr_pert,
        max_features=MAX_V3_PHYS_FEATURES,
        n_estimators=25,
        min_gain=1e-4,
        patience=2,
        random_state=42,
    )

    assert res_a["selected_features"] == res_b["selected_features"]
    assert np.isclose(res_a["base_score"], res_b["base_score"], atol=1e-12)
    assert np.isclose(res_a["best_score"], res_b["best_score"], atol=1e-12)

    sel = res_a["selected_features"]
    assert len(sel) <= MAX_V3_PHYS_FEATURES
    assert set(sel).issubset(set(V3_CANDIDATE_POOL))
    if len(sel) >= 2:
        corr_arr = compute_domain_descriptors_v3(X_train)[sel].corr().abs().to_numpy(copy=True)
        np.fill_diagonal(corr_arr, 0.0)
        assert float(corr_arr.max()) < 0.85

    # Verify patience=2 does not stop on step 1 if step 1 has no_improve_steps == 1
    if len(res_a["history"]) >= 2 and not res_a["history"][1]["improved"]:
        assert len(res_a["history"]) >= 3  # step 0 + step 1 + step 2 lookahead

    fe_a = GlassCeramicFeatureEngineerV3(
        feature_set="wt_norm_31_v3phys",
        selected_phys_features=sel,
    ).fit(X_tr_clean, Y_tr_clean)
    fe_b = GlassCeramicFeatureEngineerV3(
        feature_set="wt_norm_31_v3phys",
        selected_phys_features=res_b["selected_features"],
    ).fit(X_tr_pert, Y_tr_pert)
    assert np.allclose(
        fe_a.transform(X_gen).to_numpy(),
        fe_b.transform(X_gen).to_numpy(),
        atol=1e-12,
    )

    # Validation guard on min_gain <= 0
    with pytest.raises(ValueError):
        screen_v3_features_joint_cv(X_tr_clean, Y_tr_clean, min_gain=0.0)


def test_regime_aware_calibrator_single_regime_guard_and_fallbacks(datasets) -> None:
    X_train = datasets["X_train"]
    Y_train = datasets["Y_train"]
    masks = get_regime_masks(X_train)

    assert int(masks["A1"].sum()) == 354
    assert int(masks["A0"].sum()) == 0
    assert int(masks["B"].sum()) == 246

    # 1. Single-regime batch guard: fit ONLY on Regime A rows -> predicting on Regime B
    # MUST NOT zero out Regime B predictions!
    X_a = X_train.iloc[masks["A1"]].copy()
    Y_a = Y_train.iloc[masks["A1"]].copy()
    P_a = np.where(Y_a.to_numpy() == 1, 0.85, 0.15)

    cal_single = RegimeAwareCalibrator(method="regime_threshold", min_support=8).fit(
        P_a, X_a, Y_a, P_htm=None
    )
    assert cal_single.use_regime_exclusive_mask_ is False
    assert cal_single.active_mask_a_ is None
    assert cal_single.active_mask_b_ is None
    assert cal_single.a0_source_ == "fallback_a1"
    assert np.allclose(cal_single.thresholds_a0_, cal_single.thresholds_a1_)

    X_b = X_train.iloc[masks["B"]].copy()
    P_b_high = np.full((len(X_b), len(TARGET_COLS)), 0.90)
    pred_b_from_single = cal_single.predict(P_b_high, X_b)
    assert bool((pred_b_from_single.sum(axis=1) > 0).all())

    # 2. Dual-regime fit: Regime_A0 shares Regime_A's active-phase mask,
    # B-only phases are zeroed on Regime_A1 & Regime_A0, A-only on Regime_B.
    P_all = np.where(Y_train.to_numpy() == 1, 0.85, 0.15)
    P_htm = np.where(Y_train.to_numpy() == 1, 0.80, 0.20)
    cal_dual = RegimeAwareCalibrator(
        method="logit_bias_shrink", reg_lambda=0.05, min_support=8, rescue_floor=0.35
    ).fit(P_all, X_train, Y_train, P_htm=P_htm)
    assert cal_dual.use_regime_exclusive_mask_ is True
    assert cal_dual.a0_source_ == "ht_masked_oof"

    # KMK has support 4 (< min_support=8) in Regime A -> threshold locked at 0.5
    kmk_idx = TARGET_COLS.index("KMK")
    assert np.isclose(cal_dual.thresholds_a1_[kmk_idx], 0.5)
    assert np.isclose(cal_dual.thresholds_a0_[kmk_idx], 0.5)

    # Active-phase masking on Regime A0 (masked X_a)
    X_a_masked = mask_multicomponent_ht(X_a)
    P_high_all = np.full((len(X_a_masked), len(TARGET_COLS)), 0.95)
    pred_a0 = cal_dual.predict(P_high_all, X_a_masked)
    b_only_cols = [TARGET_COLS.index(c) for c in ("Cristobalite", "Li4SiO4", "Mullite", "Tridymite")]
    assert np.all(pred_a0[:, b_only_cols] == 0)

    pred_b = cal_dual.predict(np.full((len(X_b), len(TARGET_COLS)), 0.95), X_b)
    a_only_cols = [TARGET_COLS.index(c) for c in ("β-quartz s.s.", "Petalite", "Keatite", "LiAlSi3O8", "LiAlSi2O6", "KMK")]
    assert np.all(pred_b[:, a_only_cols] == 0)


def test_apply_regime_thresholds_and_rescue_behavior(datasets) -> None:
    X_train = datasets["X_train"]
    X_sample = pd.concat(
        [
            X_train.iloc[:1],                           # Regime A1
            mask_multicomponent_ht(X_train.iloc[:1]),   # Regime A0
            X_train.iloc[[-1]],                         # Regime B (or pick explicit B row)
        ],
        ignore_index=True,
    )
    # Ensure row 2 is definitely Regime B
    masks_tr = get_regime_masks(X_train)
    b_idx = int(np.where(masks_tr["B"])[0][0])
    X_sample.iloc[2] = X_train.iloc[b_idx]

    active_a = np.array([True, True, False] + [False] * 10)
    active_b = np.array([False, True, True] + [False] * 10)

    P = np.zeros((3, 13), dtype=float)
    # Row 0 (A1): below 0.5, max active is col 0 = 0.42 (col 2 = 0.99 inactive!)
    P[0, 0] = 0.42
    P[0, 2] = 0.99
    # Row 1 (A0): below 0.5, max active is col 1 = 0.30
    P[1, 1] = 0.30
    # Row 2 (B): below 0.5, max active is col 2 = 0.38 (col 0 = 0.99 inactive!)
    P[2, 0] = 0.99
    P[2, 2] = 0.38

    # Without rescue: all zero
    pred_no_rescue = apply_regime_thresholds_and_rescue(
        P, X_sample, thresholds_a1=0.5, active_mask_a=active_a, active_mask_b=active_b, rescue_floor=None
    )
    assert np.all(pred_no_rescue == 0)

    # With rescue_floor=0.35: row 0 rescued to col 0, row 1 stays 0 (0.30 < 0.35), row 2 rescued to col 2
    pred_rescue = apply_regime_thresholds_and_rescue(
        P, X_sample, thresholds_a1=0.5, active_mask_a=active_a, active_mask_b=active_b, rescue_floor=0.35
    )
    assert pred_rescue[0].tolist() == [1] + [0] * 12
    assert pred_rescue[1].sum() == 0
    assert pred_rescue[2].tolist() == [0, 0, 1] + [0] * 10


def test_inner_groupcv_and_nested_calibrated_3way_cv_zero_leakage(datasets) -> None:
    X_c = datasets["X_c"]
    Y_c = datasets["Y_c"]
    X_train = datasets["X_train"]
    Y_train = datasets["Y_train"]
    X_test = datasets["X_test"]
    X_gen = datasets["X_gen"]

    # 1. Verify GroupKFold(n_splits=3) inside every outer Train-GroupCV-5 fold has zero group overlap
    outer_gcv5 = get_train_groupcv5_splits(X_train, Y_train, n_splits=5, decimals=2)
    for tr_idx, _ in outer_gcv5:
        X_outer_tr = X_train.iloc[tr_idx]
        Y_outer_tr = Y_train.iloc[tr_idx]
        inner_splits = get_inner_groupcv_splits(X_outer_tr, Y_outer_tr, n_splits=3, decimals=2)
        assert len(inner_splits) == 3
        groups_outer_tr = get_composition_groups(X_outer_tr, decimals=2)
        for itr, iva in inner_splits:
            assert set(groups_outer_tr[itr]).isdisjoint(set(groups_outer_tr[iva]))

    # 2. Nested 3-way calibrated CV zero-leakage Test-151 perturbation test
    X_c_pert = X_c.copy()
    Y_c_pert = Y_c.copy()
    X_c_pert.loc[X_test.index, COMPOSITION_COLS] = 0.0
    X_c_pert.loc[X_test.index, "SiO2"] = 999.0
    X_c_pert.loc[X_test.index, HEAT_TREATMENT_COLS] = 5000.0
    Y_c_pert.loc[X_test.index, TARGET_COLS] = 1 - Y_c_pert.loc[X_test.index, TARGET_COLS]

    X_tr_clean, _, Y_tr_clean, _ = get_canonical_split(X_c, Y_c)
    X_tr_pert, _, Y_tr_pert, _ = get_canonical_split(X_c_pert, Y_c_pert)

    fe = GlassCeramicFeatureEngineerV3(
        feature_set="wt_norm_31_minphys_r2",
        selected_phys_features=R2_CURATED_MINPHYS_FEATURES,
    )
    rf_factory = lambda: RandomForestClassifier(n_estimators=20, random_state=42, n_jobs=1)
    cal_tmpl = RegimeAwareCalibrator(method="regime_threshold", reg_lambda=0.05, min_support=8)

    res_clean = evaluate_3way_internal_cv_calibrated(
        rf_factory,
        X_tr_clean,
        Y_tr_clean,
        calibrator_template=cal_tmpl,
        feature_engineer=fe,
        n_outer_splits=5,
        n_inner_splits=3,
        seed=42,
    )
    res_pert = evaluate_3way_internal_cv_calibrated(
        rf_factory,
        X_tr_pert,
        Y_tr_pert,
        calibrator_template=cal_tmpl,
        feature_engineer=fe,
        n_outer_splits=5,
        n_inner_splits=3,
        seed=42,
    )

    assert np.allclose(res_clean["oof_prob_cv5"], res_pert["oof_prob_cv5"], atol=1e-12)
    assert np.allclose(res_clean["oof_prob_group_cv5"], res_pert["oof_prob_group_cv5"], atol=1e-12)
    assert np.allclose(res_clean["oof_prob_ht_masked"], res_pert["oof_prob_ht_masked"], atol=1e-12)
    assert np.array_equal(res_clean["oof_pred_cv5"], res_pert["oof_pred_cv5"])
    assert np.array_equal(res_clean["oof_pred_group_cv5"], res_pert["oof_pred_group_cv5"])
    assert np.array_equal(res_clean["oof_pred_ht_masked"], res_pert["oof_pred_ht_masked"])

    # In GroupCV-5 calibrators, P_htm is omitted by default -> fallback_a1
    for cal_g in res_clean["fold_calibrators_gcv5"]:
        assert cal_g.a0_source_ == "fallback_a1"
    for cal_c in res_clean["fold_calibrators_cv5"]:
        assert cal_c.a0_source_ == "ht_masked_oof"

    # Full calibrator predicts cleanly on Gen-29
    full_rf = rf_factory()
    fe_fit = fe.fit_transform(X_tr_clean, Y_tr_clean)
    full_rf.fit(fe_fit, Y_tr_clean)
    from src.metrics import extract_positive_probs

    p_gen = extract_positive_probs(full_rf, fe.transform(X_gen))
    pred_gen = res_clean["full_calibrator"].predict(p_gen, X_gen)
    assert pred_gen.shape == (29, 13)
    assert set(np.unique(pred_gen)).issubset({0, 1})

    # Raw CSVs untouched
    assert _sha256_upper(DATA_MERGED_PATH) == EXPECTED_SHA256_MERGED
    assert _sha256_upper(DATA_GEN_PATH) == EXPECTED_SHA256_GEN

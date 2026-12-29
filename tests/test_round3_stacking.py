"""Unit, zero-leakage, and artifact integrity tests for Milestone M4: Cross-Family Stacking V3."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from src.calibration_v3 import RegimeAwareCalibrator, get_regime_masks
from src.config import (
    COMPOSITION_COLS,
    DATA_GEN_PATH,
    DATA_MERGED_PATH,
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
from src.direction_a_models import RegimeRoutedForest
from src.features_v3 import GlassCeramicFeatureEngineerV3
from src.metrics import evaluate_multilabel
from src.run_stacking import PerLabelLogitStacker, SimplexBlendStacker
from src.stacking_v3 import (
    RegimeSimplexBlendStacker,
    build_v3_level1_templates_for_multiseed,
    evaluate_stacker_v3_nested_3way,
    generate_seed_level1_oofs_and_blind,
    load_v3_level1_archives,
    score_v3_level1_archives_internal,
    select_v3_level1_pools,
)
from src.validation import compute_internal_score, mask_multicomponent_ht

EXPECTED_SHA256_MERGED = "367330E8C866C6D55A1C83EEE8D594BE0E2B4290C517EA76B502334B72EA98ED"
EXPECTED_SHA256_GEN = "7193CC5EFB2BB5EC6518E39D73C7FA86DFD3B1B9BF4B042CA09CA362FCCC7013"

EXPECTED_SPLITS = [
    "train_cv5",
    "train_group_cv5",
    "ht_masked_a354",
    "ht_masked_600",
    "test_151",
    "gen_29",
]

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


def _sha256_upper(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def _has_forbidden_keys_recursive(
    obj: Any, forbidden: tuple[str, ...] = ("test_151", "gen_29")
) -> bool:
    if isinstance(obj, dict):
        for k, v in obj.items():
            k_low = str(k).lower()
            if any(f in k_low for f in forbidden):
                return True
            if _has_forbidden_keys_recursive(v, forbidden):
                return True
    elif isinstance(obj, list):
        for item in obj:
            if _has_forbidden_keys_recursive(item, forbidden):
                return True
    return False


@pytest.fixture(scope="module")
def datasets():
    _, X_c, Y_c = load_merged_dataset()
    _, X_gen, Y_gen = load_generalization_dataset()
    X_train, X_test, Y_train, Y_test = get_canonical_split(X_c, Y_c)
    return {
        "X_c": X_c,
        "Y_c": Y_c,
        "X_train": X_train,
        "Y_train": Y_train,
        "X_test": X_test,
        "Y_test": Y_test,
        "X_gen": X_gen,
        "Y_gen": Y_gen,
    }


def test_pool_construction_excludes_retired_and_weak(datasets) -> None:
    X_train = datasets["X_train"]
    Y_train = datasets["Y_train"]

    archives_all = load_v3_level1_archives(
        OUTPUTS_DIR, include_retired=True, include_r2_anchors=False, deduplicate_a_best=True
    )
    ranking = score_v3_level1_archives_internal(archives_all, X_train, Y_train)
    pools = select_v3_level1_pools(ranking)

    assert set(pools.keys()) == {"v3_top_diverse", "v3_elite_4", "v3_fast_trees_plus_icl"}
    for pool_name, pool_list in pools.items():
        assert len(pool_list) >= 4, f"Pool {pool_name} unexpectedly small: {pool_list}"
        assert "B3_RealMLP_TD_v3" not in pool_list
        assert "B4_TabM_D_v3" not in pool_list
        assert "A0_converged_rf" not in pool_list
        assert "A_combined_converged_r2" not in pool_list
        for m in pool_list:
            rec = next(r for r in ranking if r["model"] == m)
            assert rec["htm_comp"] >= 0.75
            assert rec["internal_score"] >= 0.85
            assert rec["eligible"] is True

    # No duplicate A_v3_best & winning alias
    archives_active = load_v3_level1_archives(
        OUTPUTS_DIR, include_retired=False, include_r2_anchors=False, deduplicate_a_best=True
    )
    assert "A_v3_best" in archives_active
    assert "B3_RealMLP_TD_v3" not in archives_active
    assert "B4_TabM_D_v3" not in archives_active


def test_meta_learners_simplex_regime_logit_and_calibrated(datasets) -> None:
    X_train = datasets["X_train"]
    Y_train = datasets["Y_train"]
    X_gen = datasets["X_gen"]
    Y_arr = Y_train.to_numpy(dtype=int)

    archives = load_v3_level1_archives(
        OUTPUTS_DIR, include_retired=False, include_r2_anchors=False, deduplicate_a_best=True
    )
    pool = ["B2_TabICL_v3_LP23", "A_v3_best", "B5_ExtraTrees_v3"]
    P_cv5 = np.stack([archives[m]["oof_prob_cv5"] for m in pool], axis=1)
    P_htm = np.stack([archives[m]["oof_prob_ht_masked"] for m in pool], axis=1)
    P_gen = np.stack([archives[m]["gen_prob"] for m in pool], axis=1)

    # 1. MetaV3_SimplexTuned (simplex sum=1, non-negative)
    for l2 in (0.001, 0.01, 0.05, 0.15):
        sm = SimplexBlendStacker(l2_reg=l2).fit(P_cv5, Y_arr, X_raw=X_train)
        assert sm.weights_.shape == (len(pool), 13)
        assert np.all(sm.weights_ >= -1e-9)
        assert np.allclose(sm.weights_.sum(axis=0), 1.0, atol=1e-6)
        p_g = sm.predict_proba(P_gen, X_raw=X_gen)
        assert p_g.shape == (len(X_gen), 13) and np.isfinite(p_g).all()

    # 2. MetaV3_RegimeSimplex (separate A1, A0 from P_htm, B; fallback to w_A1 when P_htm=None)
    rsm_with_htm = RegimeSimplexBlendStacker(l2_reg=0.01, l2_reg_a0=0.05).fit(
        P_cv5, Y_arr, X_raw=X_train, P_htm=P_htm, X_htm=mask_multicomponent_ht(X_train)
    )
    assert rsm_with_htm.a0_source_ == "ht_masked_and_natural_a0"
    for w_mat in (rsm_with_htm.weights_a1_, rsm_with_htm.weights_a0_, rsm_with_htm.weights_b_):
        assert w_mat.shape == (len(pool), 13)
        assert np.all(w_mat >= -1e-9)
        assert np.allclose(w_mat.sum(axis=0), 1.0, atol=1e-6)

    # GroupCV-5 fallback: when P_htm is None and Train-600 has 0 natural A0 rows -> shrinks to w_A1
    rsm_no_htm = RegimeSimplexBlendStacker(l2_reg=0.01, l2_reg_a0=0.05).fit(
        P_cv5, Y_arr, X_raw=X_train, P_htm=None
    )
    assert rsm_no_htm.a0_source_ == "fallback_shrink_to_a1"
    assert np.allclose(rsm_no_htm.weights_a0_, rsm_no_htm.weights_a1_, atol=1e-12)

    p_g_rsm = rsm_with_htm.predict_proba(P_gen, X_raw=X_gen)
    y_g_rsm = rsm_with_htm.predict(P_gen, X_raw=X_gen)
    assert p_g_rsm.shape == (len(X_gen), 13) and np.isfinite(p_g_rsm).all()
    assert float(p_g_rsm.min()) >= 0.0 and float(p_g_rsm.max()) <= 1.0
    assert set(np.unique(y_g_rsm)).issubset({0, 1})

    # Verify Regime_A0 rows in Gen-29 strictly use weights_a0_
    masks_gen = get_regime_masks(X_gen)
    assert np.any(masks_gen["A0"])
    expected_a0_col0 = P_gen[masks_gen["A0"], :, 0] @ rsm_with_htm.weights_a0_[:, 0]
    assert np.allclose(p_g_rsm[masks_gen["A0"], 0], expected_a0_col0, atol=1e-12)

    # 3. MetaV3_LogitStack (C grid & context modes)
    for ctx_mode in ("ternary_only", "concat_htm_both"):
        ls = PerLabelLogitStacker(C=0.1, context_mode=ctx_mode, random_state=42).fit(
            P_cv5, Y_arr, X_raw=X_train
        )
        p_g_ls = ls.predict_proba(P_gen, X_raw=X_gen)
        assert p_g_ls.shape == (len(X_gen), 13) and np.isfinite(p_g_ls).all()

    # 4. MetaV3_Calibrated (nested inner 3-fold CV inside outer CV-5 and GroupCV-5)
    cal_tmpl = RegimeAwareCalibrator(
        method="regime_threshold", reg_lambda=0.10, min_support=8, rescue_floor=0.35
    )
    cal_res = evaluate_stacker_v3_nested_3way(
        RegimeSimplexBlendStacker(l2_reg=0.01, l2_reg_a0=0.05),
        archives,
        pool,
        X_train,
        Y_train,
        calibrator_template=cal_tmpl,
        n_inner_splits=3,
        seed=RANDOM_SEED,
    )
    assert cal_res["full_calibrator"] is not None
    assert 0.85 <= cal_res["internal_score"] <= 1.0
    oof = cal_res["oof"]
    for k in ("oof_prob_cv5", "oof_prob_group_cv5", "oof_prob_ht_masked"):
        assert oof[k].shape == (600, 13) and np.isfinite(oof[k]).all()
    for k in ("oof_pred_cv5", "oof_pred_group_cv5", "oof_pred_ht_masked"):
        assert oof[k].shape == (600, 13) and set(np.unique(oof[k])).issubset({0, 1})


def test_nested_cv_zero_leakage_and_multiseed_htm_oof_generation(datasets) -> None:
    X_c = datasets["X_c"]
    Y_c = datasets["Y_c"]
    X_test = datasets["X_test"]
    X_gen = datasets["X_gen"]

    # 1. Test-151 perturbation invariance for Level-2 stacking + RegimeAwareCalibrator
    X_c_pert = X_c.copy()
    Y_c_pert = Y_c.copy()
    X_c_pert.loc[X_test.index, COMPOSITION_COLS] = 0.0
    X_c_pert.loc[X_test.index, "SiO2"] = 999.0
    X_c_pert.loc[X_test.index, HEAT_TREATMENT_COLS] = 4000.0
    Y_c_pert.loc[X_test.index, TARGET_COLS] = 1 - Y_c_pert.loc[X_test.index, TARGET_COLS]

    X_tr_1, X_te_1, Y_tr_1, _ = get_canonical_split(X_c, Y_c, random_state=42)
    X_tr_2, X_te_2, Y_tr_2, _ = get_canonical_split(X_c_pert, Y_c_pert, random_state=42)

    # Fast pure-RF templates mimicking MultiSeed-5 Level-1 inner OOF generation (unmasked + HTM)
    def _make_fast_l1(seed_val: int) -> dict[str, RegimeRoutedForest]:
        fe1 = GlassCeramicFeatureEngineerV3(
            feature_set="wt_norm_31_regime", screen_with_joint_cv=False, random_state=seed_val
        )
        fe2 = GlassCeramicFeatureEngineerV3(
            feature_set="wt_norm_31_regime", screen_with_joint_cv=False, random_state=seed_val
        )
        return {
            "M1": RegimeRoutedForest(
                estimator_a=RandomForestClassifier(n_estimators=12, random_state=seed_val, n_jobs=1),
                estimator_b=RandomForestClassifier(n_estimators=12, random_state=seed_val, n_jobs=1),
                feature_engineer_a=fe1,
                feature_engineer_b=fe2,
                p_drop=0.20,
                random_state=seed_val,
            ),
            "M2": RegimeRoutedForest(
                estimator_a=RandomForestClassifier(n_estimators=12, max_features=0.3, random_state=seed_val + 1, n_jobs=1),
                estimator_b=RandomForestClassifier(n_estimators=12, max_features=0.3, random_state=seed_val + 1, n_jobs=1),
                feature_engineer_a=fe1,
                feature_engineer_b=fe2,
                p_drop=0.15,
                random_state=seed_val + 1,
            ),
        }

    arch_1 = generate_seed_level1_oofs_and_blind(
        _make_fast_l1(42), X_tr_1.iloc[:120], Y_tr_1.iloc[:120], X_te_1, X_gen, n_splits=3, seed=42
    )
    arch_2 = generate_seed_level1_oofs_and_blind(
        _make_fast_l1(42), X_tr_2.iloc[:120], Y_tr_2.iloc[:120], X_te_2, X_gen, n_splits=3, seed=42
    )
    for m_name in ("M1", "M2"):
        assert "oof_prob_cv5" in arch_1[m_name]
        assert "oof_prob_ht_masked" in arch_1[m_name]
        assert np.allclose(arch_1[m_name]["oof_prob_cv5"], arch_2[m_name]["oof_prob_cv5"], atol=1e-12)
        assert np.allclose(arch_1[m_name]["oof_prob_ht_masked"], arch_2[m_name]["oof_prob_ht_masked"], atol=1e-12)
        assert np.allclose(arch_1[m_name]["gen_prob"], arch_2[m_name]["gen_prob"], atol=1e-12)

    P_oof_1 = np.stack([arch_1[m]["oof_prob_cv5"] for m in ("M1", "M2")], axis=1)
    P_htm_1 = np.stack([arch_1[m]["oof_prob_ht_masked"] for m in ("M1", "M2")], axis=1)
    P_gen_1 = np.stack([arch_1[m]["gen_prob"] for m in ("M1", "M2")], axis=1)

    P_oof_2 = np.stack([arch_2[m]["oof_prob_cv5"] for m in ("M1", "M2")], axis=1)
    P_htm_2 = np.stack([arch_2[m]["oof_prob_ht_masked"] for m in ("M1", "M2")], axis=1)
    P_gen_2 = np.stack([arch_2[m]["gen_prob"] for m in ("M1", "M2")], axis=1)

    rsm1 = RegimeSimplexBlendStacker(l2_reg=0.01, l2_reg_a0=0.05).fit(
        P_oof_1, Y_tr_1.iloc[:120].to_numpy(dtype=int), X_raw=X_tr_1.iloc[:120], P_htm=P_htm_1
    )
    rsm2 = RegimeSimplexBlendStacker(l2_reg=0.01, l2_reg_a0=0.05).fit(
        P_oof_2, Y_tr_2.iloc[:120].to_numpy(dtype=int), X_raw=X_tr_2.iloc[:120], P_htm=P_htm_2
    )
    assert np.allclose(rsm1.predict_proba(P_gen_1, X_raw=X_gen), rsm2.predict_proba(P_gen_2, X_raw=X_gen), atol=1e-12)

    # 2. Verify M2/M3 factory integration for MultiSeed-5 builds active templates cleanly
    tmpls = build_v3_level1_templates_for_multiseed(
        ["A_v3_best", "B5_ExtraTrees_v3", "B6_CatBoost_v3"],
        selected_phys=["ratio_alkali_Al2O3_mol"],
        device="cpu",
        random_state=42,
        n_jobs=1,
    )
    assert set(tmpls.keys()) == {"A_v3_best", "B5_ExtraTrees_v3", "B6_CatBoost_v3"}


def test_v3_stacking_artifacts_zero_leakage_and_consistency(datasets) -> None:
    best_path = OUTPUTS_DIR / "v3_stacking_best_config.json"
    sel_path = OUTPUTS_DIR / "v3_stacking_selection_log.json"
    res_csv = OUTPUTS_DIR / "v3_stacking_results.csv"
    res_json = OUTPUTS_DIR / "v3_stacking_results.json"
    w_csv = OUTPUTS_DIR / "v3_stacking_weights.csv"
    ms_csv = OUTPUTS_DIR / "v3_stacking_multiseed.csv"

    for p in (best_path, sel_path, res_csv, res_json, w_csv, ms_csv):
        assert p.is_file(), f"Missing M4 V3 stacking artifact: {p}"

    # 1. Selection log & best_config must contain ZERO test_151 / gen_29 keys
    best_cfg = json.loads(best_path.read_text(encoding="utf-8"))
    sel_log = json.loads(sel_path.read_text(encoding="utf-8"))
    assert not _has_forbidden_keys_recursive(best_cfg), "v3_stacking_best_config.json leaked blind keys!"
    assert not _has_forbidden_keys_recursive(sel_log), "v3_stacking_selection_log.json leaked blind keys!"

    assert "winning_stacker" in best_cfg
    assert "stacking_gain_over_best_single" in best_cfg
    assert np.isclose(
        float(best_cfg["stacking_gain_over_best_single"]),
        float(best_cfg["winning_internal_score"]) - float(best_cfg["best_level1_internal_score"]),
        atol=1e-12,
    )
    assert "B3_RealMLP_TD_v3" not in best_cfg["pool"]
    assert "B4_TabM_D_v3" not in best_cfg["pool"]
    assert "A0_converged_rf" not in best_cfg["pool"]

    # 2. Results CSV & JSON consistency
    res_df = pd.read_csv(res_csv, encoding="utf-8")
    assert set(res_df["split"].unique()) == set(EXPECTED_SPLITS)
    assert not res_df[METRIC_COLS + ["internal_score", "cv5_comp", "gcv5_comp", "htm_comp"]].isna().any().any()
    assert best_cfg["winning_stacker"] in set(res_df["model"].unique())

    res_payload = json.loads(res_json.read_text(encoding="utf-8"))
    for s_rec in res_payload["stackers"]:
        sp = s_rec["splits"]
        exp_int = compute_internal_score(sp["train_cv5"], sp["train_group_cv5"], sp["ht_masked_a354"])
        assert np.isclose(float(s_rec["internal_score"]), exp_int, atol=1e-12)

    # 3. Weights CSV validity
    w_df = pd.read_csv(w_csv, encoding="utf-8")
    assert {"stacker", "weight_type", "target", "level1_model", "value"}.issubset(set(w_df.columns))
    assert not w_df["value"].isna().any()
    simplex_w = w_df[w_df["weight_type"].str.contains("simplex")]
    assert len(simplex_w) > 0
    for (_, _, _), grp in simplex_w.groupby(["stacker", "weight_type", "target"]):
        assert np.isclose(float(grp["value"].sum()), 1.0, atol=1e-5)

    # 4. MultiSeed-5 CSV validity
    ms_df = pd.read_csv(ms_csv, encoding="utf-8")
    assert "Stacker_Best_v3" in set(ms_df["model"].unique())
    assert set(ms_df["split"].unique()) == {"test_20pct", "gen_29"}
    assert set(ms_df["seed"].astype(str).unique()) == ({str(s) for s in MULTI_SEEDS} | {"mean", "std"})
    assert not ms_df[METRIC_COLS].isna().any().any()

    # 5. NPZ consistency with CSV
    Y_train = datasets["Y_train"]
    Y_test = datasets["Y_test"]
    Y_gen = datasets["Y_gen"]
    lookup = {(r["model"], r["split"]): r for _, r in res_df.iterrows()}

    best_npz = OUTPUTS_DIR / "v3_stacking_oof_Stacker_Best_v3.npz"
    assert best_npz.is_file()
    win_name = best_cfg["winning_stacker"]

    with np.load(best_npz, allow_pickle=False) as z:
        assert list(z["target_cols"]) == TARGET_COLS
        for split_name, y_true, pk, prk, n_rows in (
            ("train_cv5", Y_train, "oof_pred_cv5", "oof_prob_cv5", 600),
            ("train_group_cv5", Y_train, "oof_pred_group_cv5", "oof_prob_group_cv5", 600),
            ("ht_masked_600", Y_train, "oof_pred_ht_masked", "oof_prob_ht_masked", 600),
            ("test_151", Y_test, "test_pred", "test_prob", 151),
            ("gen_29", Y_gen, "gen_pred", "gen_prob", 29),
        ):
            assert z[pk].shape == (n_rows, 13)
            assert z[prk].shape == (n_rows, 13)
            assert np.isfinite(z[prk]).all()
            assert float(z[prk].min()) >= 0.0 and float(z[prk].max()) <= 1.0
            assert set(np.unique(z[pk])).issubset({0, 1})
            m = evaluate_multilabel(y_true, z[pk], Y_prob=z[prk])
            row = lookup[(win_name, split_name)]
            assert np.isclose(float(m["micro_f1"]), float(row["micro_f1"]), atol=1e-9)
            assert np.isclose(float(m["macro_f1_present"]), float(row["macro_f1_present"]), atol=1e-9)

    # 6. Raw CSV immutability
    assert _sha256_upper(DATA_MERGED_PATH) == EXPECTED_SHA256_MERGED
    assert _sha256_upper(DATA_GEN_PATH) == EXPECTED_SHA256_GEN

"""Gate 2 Challenger regression tests: SrTiO3/single-row edges, .npz-CSV differential checks, and docs/04 prose accuracy."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

from src.calibration_v3 import (
    RegimeAwareCalibrator,
    apply_regime_thresholds_and_rescue,
)
from src.config import HEAT_TREATMENT_COLS, OUTPUTS_DIR, RANDOM_SEED, RAW_FEATURE_COLS, TARGET_COLS
from src.data_utils import get_canonical_split, load_generalization_dataset, load_merged_dataset
from src.direction_a_models import LabelPowersetHybridClassifier
from src.direction_a_v3 import CompOnlyHTBlendForest
from src.direction_b_models import MultiLabelDirectionBEstimator
from src.direction_b_v3 import (
    RegimeRoutedDirectionBEstimator,
    StratifiedBaggedDirectionBEstimator,
    build_tree_v3_estimator,
)
from src.features_v3 import GlassCeramicFeatureEngineerV3, compute_domain_descriptors_v3
from src.metrics import evaluate_multilabel
from src.validation import compute_internal_score_breakdown, get_multicomponent_mask

DOCS_V3_PATH = OUTPUTS_DIR.parent / "docs" / "04_round3_optimization_and_audit.md"


def _make_adversarial_srtio3_batch() -> pd.DataFrame:
    X = pd.DataFrame(0.0, index=range(8), columns=RAW_FEATURE_COLS)
    X.loc[0, ["SrO", "TiO2", "B2O3"]] = [50.0, 35.0, 15.0]  # 0% LAS, HT=0, 0 nucleators
    X.loc[1, ["SrO", "TiO2", "Nb2O5", "BaO"]] = [60.0, 45.0, 25.0, 20.0]  # 150 wt%
    X.loc[1, HEAT_TREATMENT_COLS] = [700.0, 2.0, 950.0, 4.0]
    # row 2: all-zero degenerate
    X.loc[3, ["Li2O", "Al2O3", "SiO2"]] = [15.0, 30.0, 105.0]  # Regime B ternary, 150 wt%
    X.loc[4, ["SrO", "SiO2", "MgO"]] = [30.0, 60.0, 10.0]  # Regime A0, 0% Li2O/Al2O3
    X.loc[5, ["SrO", "SiO2", "ZrO2"]] = [30.0, 65.0, 5.0]  # Regime A1, pure ZrO2
    X.loc[5, HEAT_TREATMENT_COLS] = [650.0, 1.0, 880.0, 2.0]
    X.loc[6, ["SrO", "TiO2", "ZrO2", "P2O5", "SnO2"]] = [50.0, 40.0, 25.0, 20.0, 15.0]
    X.loc[7, ["Li2O", "Al2O3"]] = [40.0, 60.0]  # Regime B ternary, 0% SiO2
    return X


def test_srtio3_single_row_and_single_class_edge_safety() -> None:
    X_adv = _make_adversarial_srtio3_batch()
    dom = compute_domain_descriptors_v3(X_adv)
    assert dom.shape[0] == 8 and np.isfinite(dom.to_numpy(dtype=float)).all()

    Y_sc = np.zeros((8, len(TARGET_COLS)), dtype=int)
    Y_sc[:, 0] = 1  # single-class all-1 col 0, all-0 cols 1..12

    for mode in ("wt_norm_31_regime", "wt_norm_31_minphys_r2", "wt_norm_31_v3phys", "wt_norm_27_componly"):
        for sr_idx in (0, 3, 4):
            fe = GlassCeramicFeatureEngineerV3(
                feature_set=mode,  # type: ignore[arg-type]
                screen_with_joint_cv=False,
            ).fit(X_adv.iloc[[sr_idx]], Y_sc[[sr_idx]])
            Xt = fe.transform(X_adv)
            assert np.isfinite(Xt.to_numpy(dtype=float)).all()

    # CompOnlyHTBlendForest on single-row A0, single-row B, and single-class batch
    for X_tr, Y_tr in (
        (X_adv, Y_sc),
        (X_adv.iloc[[4]], np.ones((1, 13), dtype=int)),
        (X_adv.iloc[[3]], np.zeros((1, 13), dtype=int)),
    ):
        est_a = CompOnlyHTBlendForest(
            estimator_a=RandomForestClassifier(n_estimators=10, random_state=42, n_jobs=1),
            estimator_b=RandomForestClassifier(n_estimators=10, random_state=42, n_jobs=1),
            componly_estimator=RandomForestClassifier(n_estimators=10, random_state=42, n_jobs=1),
            selected_phys_features=["ratio_alkali_Al2O3_mol", "stoich_dist_keatite"],
            w_comp=0.40,
            random_state=42,
            n_jobs=1,
        ).fit(X_tr, Y_tr)
        p = est_a.predict_proba(X_adv)
        y = est_a.predict(X_adv)
        assert p.shape == (8, 13) and np.isfinite(p).all() and 0.0 <= p.min() and p.max() <= 1.0
        assert y.shape == (8, 13) and set(np.unique(y)).issubset({0, 1})

    # RegimeRoutedDirectionBEstimator (MO & LP23-style) on single-row A0 and single-class batch
    def _et_ml() -> MultiLabelDirectionBEstimator:
        return MultiLabelDirectionBEstimator(
            base_estimator=ExtraTreesClassifier(n_estimators=10, random_state=42, n_jobs=1),
            use_rare_class_guard=False,
            clear_cuda_cache_per_label=False,
            random_state=42,
            n_jobs=1,
        )

    for X_tr, Y_tr in ((X_adv, Y_sc), (X_adv.iloc[[4]], np.ones((1, 13), dtype=int))):
        est_b = RegimeRoutedDirectionBEstimator(
            estimator_a=_et_ml(),
            estimator_b=_et_ml(),
            feature_engineer_a=GlassCeramicFeatureEngineerV3("wt_norm_31_v3phys", selected_phys_features=["stoich_dist_keatite"], screen_with_joint_cv=False),
            feature_engineer_b=GlassCeramicFeatureEngineerV3("wt_norm_31_v3phys", selected_phys_features=["stoich_dist_keatite"], screen_with_joint_cv=False),
            componly_estimator=_et_ml(),
            componly_feature_engineer=GlassCeramicFeatureEngineerV3("wt_norm_27_componly", selected_phys_features=["stoich_dist_keatite"], screen_with_joint_cv=False),
            w_comp=0.55,
            ht_dropout_p=0.20,
            clear_cuda_cache_after_branch=False,
            random_state=42,
        ).fit(X_tr, Y_tr)
        pb = est_b.predict_proba(X_adv)
        assert pb.shape == (8, 13) and np.isfinite(pb).all()

        est_lp = RegimeRoutedDirectionBEstimator(
            estimator_a=LabelPowersetHybridClassifier(
                lp_estimator=ExtraTreesClassifier(n_estimators=10, random_state=42, n_jobs=1),
                marg_estimator=_et_ml(),
                lam=0.65,
                random_state=42,
            ),
            estimator_b=LabelPowersetHybridClassifier(
                lp_estimator=ExtraTreesClassifier(n_estimators=10, random_state=42, n_jobs=1),
                marg_estimator=_et_ml(),
                lam=0.65,
                random_state=42,
            ),
            feature_engineer_a=GlassCeramicFeatureEngineerV3("wt_norm_31_minphys_r2", screen_with_joint_cv=False),
            feature_engineer_b=GlassCeramicFeatureEngineerV3("wt_norm_31_minphys_r2", screen_with_joint_cv=False),
            w_comp=0.0,
            ht_dropout_p=0.20,
            zero_inactive_targets=False,
            clear_cuda_cache_after_branch=False,
            random_state=42,
        ).fit(X_tr, Y_tr)
        plp = est_lp.predict_proba(X_adv)
        assert plp.shape == (8, 13) and np.isfinite(plp).all()

    # Tree V3 & StratifiedBagged edge fits
    est_tree = build_tree_v3_estimator(
        tree_kind="extratrees",
        fe_mode="wt_norm_31_v3phys",
        selected_phys=["stoich_dist_keatite"],
        w_comp=0.55,
        core_kwargs={"n_estimators": 10, "n_jobs": 1},
    ).fit(X_adv.iloc[[4]], np.ones((1, 13), dtype=int))
    assert np.isfinite(est_tree.predict_proba(X_adv)).all()

    bag = StratifiedBaggedDirectionBEstimator(
        base_estimator=RandomForestClassifier(n_estimators=5, random_state=42, n_jobs=1),
        n_bag=2,
        clear_cuda_cache_per_label=False,
    ).fit(X_adv.iloc[:1].to_numpy(dtype=np.float32), np.ones((1, 13), dtype=int))
    assert np.isfinite(bag.predict_proba(X_adv.to_numpy(dtype=np.float32))).all()

    # RegimeAwareCalibrator & rescue with all-False active masks
    for method in ("regime_threshold", "logit_bias_shrink"):
        cal = RegimeAwareCalibrator(method=method, rescue_floor=0.35).fit(
            np.full((8, 13), 0.4), X_adv, np.zeros((8, 13), dtype=int), P_htm=np.full((8, 13), 0.4)
        )
        y_cal = cal.predict(np.full((8, 13), 0.4), X_adv)
        assert set(np.unique(y_cal)).issubset({0, 1})

    y_res = apply_regime_thresholds_and_rescue(
        np.full((8, 13), 0.4),
        X_adv,
        active_mask_a=np.zeros(13, dtype=bool),
        active_mask_b=np.zeros(13, dtype=bool),
        rescue_floor=0.35,
    )
    assert np.all(y_res.sum(axis=1) == 1)


def test_npz_to_final_comparison_and_ht_masked_a354_differential() -> None:
    _, X_c, Y_c = load_merged_dataset()
    _, _, Y_gen = load_generalization_dataset()
    X_train, _, Y_train, Y_test = get_canonical_split(X_c, Y_c, random_state=RANDOM_SEED)
    a_mask = get_multicomponent_mask(X_train)

    df_final = pd.read_csv(OUTPUTS_DIR / "v3_final_comparison.csv")
    df_r3 = df_final[df_final["round"] == "R3"]
    st_best = json.loads((OUTPUTS_DIR / "v3_stacking_best_config.json").read_text(encoding="utf-8"))
    win_stacker = st_best["winning_stacker"]

    # Verify exact 0.40/0.40/0.20 internal_score formula in v3_final_comparison.csv
    sub_int = df_final.dropna(subset=["internal_score", "cv5_comp", "gcv5_comp", "htm_comp"])
    expected_int = 0.40 * sub_int["cv5_comp"] + 0.40 * sub_int["gcv5_comp"] + 0.20 * sub_int["htm_comp"]
    assert np.allclose(sub_int["internal_score"], expected_int, atol=1e-12)

    npz_models: list[tuple[str, Path]] = []
    for p in sorted(OUTPUTS_DIR.glob("v3_direction_a_oof_*.npz")):
        npz_models.append((p.stem.replace("v3_direction_a_oof_", "", 1), p))
    for p in sorted(OUTPUTS_DIR.glob("v3_direction_b_oof_*.npz")):
        npz_models.append((p.stem.replace("v3_direction_b_oof_", "", 1), p))
    npz_models.append(("Stacker_Best_v3", OUTPUTS_DIR / "v3_stacking_oof_Stacker_Best_v3.npz"))

    for mdl, npz_p in npz_models:
        sub = df_r3[df_r3["model"] == mdl]
        assert not sub.empty, f"Missing {mdl} in v3_final_comparison.csv"
        with np.load(npz_p, allow_pickle=False) as z:
            m_cv5 = evaluate_multilabel(Y_train, z["oof_pred_cv5"], Y_prob=z["oof_prob_cv5"])
            m_gcv5 = evaluate_multilabel(Y_train, z["oof_pred_group_cv5"], Y_prob=z["oof_prob_group_cv5"])
            m_htma = evaluate_multilabel(
                Y_train.iloc[a_mask], z["oof_pred_ht_masked"][a_mask], Y_prob=z["oof_prob_ht_masked"][a_mask]
            )
            m_t151 = evaluate_multilabel(Y_test, z["test_pred"], Y_prob=z["test_prob"])
            m_g29 = evaluate_multilabel(Y_gen, z["gen_pred"], Y_prob=z["gen_prob"])
            bd = compute_internal_score_breakdown(m_cv5, m_gcv5, m_htma)
            for sp_name, m_rec in (
                ("train_cv5", m_cv5),
                ("train_group_cv5", m_gcv5),
                ("ht_masked_a354", m_htma),
                ("test_151", m_t151),
                ("gen_29", m_g29),
            ):
                row = sub[sub["split"] == sp_name].iloc[0]
                assert np.isclose(float(m_rec["subset_accuracy"]), float(row["subset_accuracy"]), atol=1e-9)
                assert np.isclose(float(m_rec["micro_f1"]), float(row["micro_f1"]), atol=1e-9)
                assert np.isclose(float(m_rec["macro_f1_present"]), float(row["macro_f1_present"]), atol=1e-9)
                assert np.isclose(float(m_rec["macro_pr_auc_present"]), float(row["macro_pr_auc_present"]), atol=1e-9)
                assert np.isclose(float(bd["internal_score"]), float(row["internal_score"]), atol=1e-9)
    assert win_stacker in set(pd.read_csv(OUTPUTS_DIR / "v3_stacking_results.csv")["model"])


def test_docs_04_prose_matches_code_and_stacking_weights() -> None:
    """Regression test for prose/weight consistency in docs/04_round3_optimization_and_audit.md."""
    import re

    md_text = DOCS_V3_PATH.read_text(encoding="utf-8")

    # 1. Internal score formula must match src/validation.py (0.40/0.40/0.20), not 0.50/0.30/0.20
    assert "0.50 * CV5 + 0.30 * GroupCV5 + 0.20 * HTM_A354" not in md_text
    assert "0.40 * CV5 + 0.40 * GroupCV5 + 0.20 * HTM_A354" in md_text

    # 2. RegimeAwareCalibrator must be attributed to src/calibration_v3.py, not src/features_v3.py
    assert "`RegimeAwareCalibrator` (`src/features_v3.py`)" not in md_text
    assert "`RegimeAwareCalibrator` (`src/calibration_v3.py`)" in md_text

    # 3. Dynamically read winning_stacker and verify Regime_A1 / Regime_A0 / Regime_B mean simplex weights
    st_best = json.loads((OUTPUTS_DIR / "v3_stacking_best_config.json").read_text(encoding="utf-8"))
    win_stacker = str(st_best["winning_stacker"])
    assert win_stacker in md_text

    df_w = pd.read_csv(OUTPUTS_DIR / "v3_stacking_weights.csv")
    w_sub = df_w[df_w["stacker"] == win_stacker]
    assert not w_sub.empty, f"No weights found for {win_stacker}"
    mean_w = w_sub.groupby(["weight_type", "level1_model"])["value"].mean()

    doc_label_to_wtype = {
        "HT-present multicomponent": "regime_simplex_a1",
        "HT=0 multicomponent": "regime_simplex_a0",
        "Ternary phase diagram": "regime_simplex_b",
    }
    doc_model_alias = {
        "TabICL_v3_LP23": "B2_TabICL_v3_LP23",
        "TabPFN_v3": "B1_TabPFN_v3",
        "ExtraTrees_v3": "B5_ExtraTrees_v3",
        "A_v3_best": "A_v3_best",
    }
    for doc_label, wt_key in doc_label_to_wtype.items():
        m_line = re.search(rf"-\s+`{re.escape(doc_label)}`:\s+(.+)", md_text)
        assert m_line is not None, f"Missing regime weight line for {doc_label} in docs/04"
        line_body = m_line.group(1)
        assert wt_key in line_body, f"Expected {wt_key} label on line for {doc_label}"
        pairs = re.findall(r"`([A-Za-z0-9_]+)\s*=\s*([0-9]+\.[0-9]+)`", line_body)
        assert len(pairs) >= 4, f"Expected 4 model weights on {doc_label} line, got {pairs}"
        for short_m, val_str in pairs:
            full_m = doc_model_alias[short_m]
            expected_w = float(mean_w.loc[(wt_key, full_m)])
            assert abs(float(val_str) - expected_w) < 1e-4, (
                f"{doc_label} ({wt_key}) {full_m}: doc={val_str} vs csv={expected_w:.6f}"
            )

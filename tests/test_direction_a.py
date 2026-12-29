"""Unit and black-box acceptance tests for Milestone M2: Direction A suite."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier

from src.config import (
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
from src.direction_a_models import (
    CascadeForestClassifier,
    CompWeightedEstimator,
    HTDropoutWrapper,
    LabelPowersetHybridClassifier,
    ObliqueRandomForestClassifier,
    PolymorphRefiner,
    RFProximityRefiner,
    RegimeRoutedForest,
    RotationForestClassifier,
    apply_ht_dropout_raw,
)
from src.features import compute_domain_descriptors
from src.features_v2 import GlassCeramicFeatureEngineerV2, compute_regime_flags
from src.metrics import evaluate_multilabel, extract_positive_probs

EXPECTED_ABLATION_MODELS = [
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


@pytest.fixture(scope="module")
def mixed_sample_data():
    _, X_c, Y_c = load_merged_dataset()
    _, X_gen, Y_gen = load_generalization_dataset()
    X_train, X_test, Y_train, Y_test = get_canonical_split(X_c, Y_c)

    # Balanced subset spanning Regime A and Regime B inside Train-600
    is_a = X_train.index < DATASET_A_COUNT
    X_a_sub = X_train.loc[is_a].iloc[:60]
    Y_a_sub = Y_train.loc[is_a].iloc[:60]
    X_b_sub = X_train.loc[~is_a].iloc[:40]
    Y_b_sub = Y_train.loc[~is_a].iloc[:40]

    X_tr_sub = pd.concat([X_a_sub, X_b_sub], axis=0).reset_index(drop=True)
    Y_tr_sub = pd.concat([Y_a_sub, Y_b_sub], axis=0).reset_index(drop=True)
    X_ev_sub = pd.concat([X_test.iloc[:20], X_gen], axis=0).reset_index(drop=True)

    return {
        "X_c": X_c,
        "Y_c": Y_c,
        "X_train": X_train,
        "Y_train": Y_train,
        "X_test": X_test,
        "Y_test": Y_test,
        "X_gen": X_gen,
        "Y_gen": Y_gen,
        "X_tr_sub": X_tr_sub,
        "Y_tr_sub": Y_tr_sub,
        "X_ev_sub": X_ev_sub,
        "X_a_only": X_a_sub.reset_index(drop=True),
        "Y_a_only": Y_a_sub.reset_index(drop=True),
        "X_b_only": X_b_sub.reset_index(drop=True),
        "Y_b_only": Y_b_sub.reset_index(drop=True),
    }


def _make_direction_a_estimator(name: str) -> Any:
    fe = GlassCeramicFeatureEngineerV2(feature_set="wt_norm_31_regime")
    fast_rf = RandomForestClassifier(
        n_estimators=15, max_features="sqrt", random_state=RANDOM_SEED, n_jobs=1
    )
    if name == "HTDropoutWrapper":
        return HTDropoutWrapper(
            base_estimator=fast_rf,
            feature_engineer=fe,
            p_drop=0.20,
            copy_weight=0.5,
            random_state=RANDOM_SEED,
        )
    if name == "RegimeRoutedForest":
        return RegimeRoutedForest(
            estimator_a=fast_rf,
            estimator_b=RandomForestClassifier(
                n_estimators=15, max_features="sqrt", random_state=RANDOM_SEED, n_jobs=1
            ),
            feature_engineer_a=fe,
            feature_engineer_b=GlassCeramicFeatureEngineerV2(feature_set="wt_norm_31_regime"),
            p_drop=0.20,
            random_state=RANDOM_SEED,
        )
    if name == "CompWeightedEstimator":
        return CompWeightedEstimator(
            base_estimator=fast_rf,
            feature_engineer=fe,
            alpha=0.5,
            random_state=RANDOM_SEED,
        )
    if name == "RotationForestClassifier":
        return RotationForestClassifier(
            n_estimators=10,
            n_subsets=5,
            bootstrap_frac=0.75,
            feature_engineer=fe,
            random_state=RANDOM_SEED,
            n_jobs=1,
        )
    if name == "ObliqueRandomForestClassifier":
        return ObliqueRandomForestClassifier(
            n_estimators=10,
            n_projections=8,
            k_proj=3,
            max_depth=8,
            feature_engineer=fe,
            random_state=RANDOM_SEED,
            n_jobs=1,
        )
    if name == "CascadeForestClassifier":
        return CascadeForestClassifier(
            n_layers_max=2,
            patience=1,
            n_estimators_per_forest=10,
            n_cv_folds=3,
            feature_engineer=fe,
            random_state=RANDOM_SEED,
            n_jobs=1,
        )
    if name == "LabelPowersetHybridClassifier":
        return LabelPowersetHybridClassifier(
            lp_estimator=fast_rf,
            marg_estimator=RandomForestClassifier(
                n_estimators=15, max_features="sqrt", random_state=RANDOM_SEED, n_jobs=1
            ),
            feature_engineer=fe,
            lam=0.65,
            empty_conf_thresh=0.5,
            random_state=RANDOM_SEED,
        )
    if name == "RFProximityRefiner":
        return RFProximityRefiner(
            base_estimator=fast_rf,
            feature_engineer=fe,
            beta=0.25,
            top_k=10,
            power=2.0,
            random_state=RANDOM_SEED,
        )
    if name == "PolymorphRefiner":
        return PolymorphRefiner(
            stage1_estimator=fast_rf,
            stage2_estimator=RandomForestClassifier(
                n_estimators=15, max_features="sqrt", random_state=RANDOM_SEED, n_jobs=1
            ),
            feature_engineer=fe,
            gamma=0.35,
            n_inner_splits=2,
            p_drop=0.20,
            random_state=RANDOM_SEED,
        )
    raise ValueError(f"Unknown estimator name: {name}")


@pytest.mark.parametrize(
    "est_name",
    [
        "HTDropoutWrapper",
        "RegimeRoutedForest",
        "CompWeightedEstimator",
        "RotationForestClassifier",
        "ObliqueRandomForestClassifier",
        "CascadeForestClassifier",
        "LabelPowersetHybridClassifier",
        "RFProximityRefiner",
        "PolymorphRefiner",
    ],
)
def test_direction_a_standardized_interface_and_determinism(mixed_sample_data, est_name: str) -> None:
    X_tr = mixed_sample_data["X_tr_sub"]
    Y_tr = mixed_sample_data["Y_tr_sub"]
    X_ev = mixed_sample_data["X_ev_sub"]
    n_ev = len(X_ev)

    est1 = _make_direction_a_estimator(est_name).fit(X_tr, Y_tr)
    est2 = _make_direction_a_estimator(est_name).fit(X_tr, Y_tr)

    prob1 = est1.predict_proba(X_ev)
    prob2 = est2.predict_proba(X_ev)
    pred1 = est1.predict(X_ev)
    pred2 = est2.predict(X_ev)
    prob_via_metric_helper = extract_positive_probs(est1, X_ev)

    assert prob1.shape == (n_ev, 13)
    assert np.isfinite(prob1).all()
    assert float(prob1.min()) >= 0.0
    assert float(prob1.max()) <= 1.0
    assert np.allclose(prob1, prob_via_metric_helper, atol=1e-12)

    assert pred1.shape == (n_ev, 13)
    assert set(np.unique(pred1)).issubset({0, 1})

    # Determinism under RANDOM_SEED=42
    assert np.allclose(prob1, prob2, atol=1e-12)
    assert np.array_equal(pred1, pred2)


def test_regime_routed_forest_empty_regime_and_isolation(mixed_sample_data) -> None:
    X_a = mixed_sample_data["X_a_only"]
    Y_a = mixed_sample_data["Y_a_only"]
    X_b = mixed_sample_data["X_b_only"]
    Y_b = mixed_sample_data["Y_b_only"]
    X_mixed = mixed_sample_data["X_ev_sub"]

    def _make_rr() -> RegimeRoutedForest:
        return RegimeRoutedForest(
            estimator_a=RandomForestClassifier(n_estimators=15, random_state=RANDOM_SEED, n_jobs=1),
            estimator_b=RandomForestClassifier(n_estimators=15, random_state=RANDOM_SEED, n_jobs=1),
            feature_engineer_a=GlassCeramicFeatureEngineerV2("wt_norm_31_regime"),
            feature_engineer_b=GlassCeramicFeatureEngineerV2("wt_norm_31_regime"),
            p_drop=0.20,
            random_state=RANDOM_SEED,
        )

    # 1. Pure Regime A fit (n_b=0)
    rr_only_a = _make_rr().fit(X_a, Y_a)
    assert rr_only_a.has_a_ is True
    assert rr_only_a.has_b_ is False
    for batch in (X_a[:10], X_b[:10], X_mixed):
        p = rr_only_a.predict_proba(batch)
        y = rr_only_a.predict(batch)
        assert p.shape == (len(batch), 13)
        assert np.isfinite(p).all() and (p >= 0.0).all() and (p <= 1.0).all()
        assert y.shape == (len(batch), 13) and set(np.unique(y)).issubset({0, 1})

    # 2. Pure Regime B fit (n_a=0)
    rr_only_b = _make_rr().fit(X_b, Y_b)
    assert rr_only_b.has_a_ is False
    assert rr_only_b.has_b_ is True
    for batch in (X_a[:10], X_b[:10], X_mixed):
        p = rr_only_b.predict_proba(batch)
        y = rr_only_b.predict(batch)
        assert p.shape == (len(batch), 13)
        assert np.isfinite(p).all() and (p >= 0.0).all() and (p <= 1.0).all()
        assert y.shape == (len(batch), 13) and set(np.unique(y)).issubset({0, 1})

    # 3. Mixed A+B fit handles empty batch and isolates mutually exclusive regime columns
    rr_mixed = _make_rr().fit(mixed_sample_data["X_tr_sub"], mixed_sample_data["Y_tr_sub"])
    assert rr_mixed.has_a_ is True and rr_mixed.has_b_ is True
    assert rr_mixed.predict_proba(X_a.iloc[:0]).shape == (0, 13)
    assert rr_mixed.predict(X_a.iloc[:0]).shape == (0, 13)

    p_on_b = rr_mixed.predict_proba(X_b[:10])
    for a_only_phase in ("β-quartz s.s.", "Petalite", "Keatite", "LiAlSi3O8", "LiAlSi2O6", "KMK"):
        assert np.allclose(p_on_b[:, TARGET_COLS.index(a_only_phase)], 0.0)

    p_on_a = rr_mixed.predict_proba(X_a[:10])
    for b_only_phase in ("Mullite", "Tridymite", "Cristobalite", "Li4SiO4"):
        assert np.allclose(p_on_a[:, TARGET_COLS.index(b_only_phase)], 0.0)


def test_rare_class_and_singleton_lp_safety(mixed_sample_data) -> None:
    # Construct 30-row multi-label targets containing:
    # - col 0: common label
    # - col 1: rare n_pos=2
    # - col 2: ultra-rare n_pos=1 (singleton!)
    # - col 3: all-zero label (n_pos=0)
    # - row 29: singleton LP combination + row 28: empty all-zero target
    X_raw = mixed_sample_data["X_a_only"].iloc[:30].reset_index(drop=True)
    Y_rare = np.zeros((30, 13), dtype=int)
    Y_rare[:18, 0] = 1
    Y_rare[18:24, 4] = 1
    Y_rare[0:2, 1] = 1          # n_pos = 2
    Y_rare[2, 2] = 1            # n_pos = 1 (also singleton LP combo [1,0,1,0,...])
    Y_rare[25:28, 5] = 1        # [0,...,1,...]
    # row 28 remains all zeros (empty LP class), row 29 gets unique combo [1,0,0,0,1,...]
    Y_rare[29, 0] = 1
    Y_rare[29, 4] = 1

    fe = GlassCeramicFeatureEngineerV2("wt_norm_31_regime")

    # 1. RotationForestClassifier in both multi-label and singleton multi-class LP modes
    rot_ml = RotationForestClassifier(
        n_estimators=8, n_subsets=4, bootstrap_frac=0.75, feature_engineer=fe, random_state=42, n_jobs=1
    ).fit(X_raw, Y_rare)
    p_rot_ml = rot_ml.predict_proba(X_raw[:10])
    assert p_rot_ml.shape == (10, 13)
    assert np.isfinite(p_rot_ml).all()
    assert np.allclose(p_rot_ml[:, 3], 0.0)  # all-zero column

    # Multi-class LP target with a singleton class (class 2 appears once at row 2)
    y_lp_single = np.array([0] * 15 + [1] * 14 + [2], dtype=int)
    rot_mc = RotationForestClassifier(
        n_estimators=8, n_subsets=4, bootstrap_frac=0.75, feature_engineer=fe, random_state=42, n_jobs=1
    ).fit(X_raw, y_lp_single)
    p_rot_mc = rot_mc.predict_proba(X_raw[:10])
    assert p_rot_mc.shape == (10, 3)
    assert np.isfinite(p_rot_mc).all()

    # 2. CascadeForestClassifier with n_cv_folds=5 must trigger OOB rare-class guard cleanly
    cas = CascadeForestClassifier(
        n_layers_max=2,
        patience=1,
        n_estimators_per_forest=10,
        n_cv_folds=5,
        feature_engineer=fe,
        random_state=42,
        n_jobs=1,
    ).fit(X_raw, Y_rare)
    p_cas = cas.predict_proba(X_raw[:10])
    assert p_cas.shape == (10, 13)
    assert np.isfinite(p_cas).all()
    assert (p_cas >= 0.0).all() and (p_cas <= 1.0).all()

    # 3. LabelPowersetHybridClassifier with singleton LP classes & non-empty rescue decoding
    lp_hyb = LabelPowersetHybridClassifier(
        lp_estimator=RandomForestClassifier(n_estimators=15, random_state=42, n_jobs=1),
        marg_estimator=RandomForestClassifier(n_estimators=15, random_state=42, n_jobs=1),
        feature_engineer=fe,
        lam=0.5,
        threshold=0.95,          # force thresholded binary predictions to all-zero to test rescue
        empty_conf_thresh=0.60,
        rescue_mode="top1_marginal",
        random_state=42,
    ).fit(X_raw, Y_rare)
    p_lp = lp_hyb.predict_proba(X_raw[:5])
    pred_lp = lp_hyb.predict(X_raw[:5])
    assert p_lp.shape == (5, 13)
    assert np.isfinite(p_lp).all()
    # Non-empty rescue must trigger for active samples where P_LP(empty) < 0.60
    assert bool((pred_lp.sum(axis=1) >= 1).all())


class _RecordingTransformer(BaseEstimator, TransformerMixin):
    """Spy transformer verifying HTDropoutWrapper runs HT-Dropout BEFORE feature engineering."""

    def __init__(self) -> None:
        self.inner = GlassCeramicFeatureEngineerV2(feature_set="wt_norm_31_minphys", selected_phys_features=["delta_T"])
        self.fit_input_shape: tuple[int, int] | None = None
        self.fit_ht_missing_count: int | None = None
        self.fit_ternary_count: int | None = None
        self.fit_delta_t_zero_on_dropped: bool | None = None

    def fit(self, X: pd.DataFrame, y: Any = None) -> "_RecordingTransformer":
        X_fe = self.inner.fit_transform(X, y)
        flags = compute_regime_flags(X)
        dom = compute_domain_descriptors(X)
        self.fit_input_shape = X_fe.shape
        ht_miss = flags["is_ht_missing"].to_numpy() > 0.5
        self.fit_ht_missing_count = int(ht_miss.sum())
        self.fit_ternary_count = int((flags["is_ternary_phase_diagram"].to_numpy() > 0.5).sum())
        self.fit_delta_t_zero_on_dropped = bool(
            np.allclose(dom.loc[ht_miss, "delta_T"].to_numpy(), 0.0)
        ) if np.any(ht_miss) else False
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.inner.transform(X)


def test_ht_dropout_applies_before_feature_engineering(mixed_sample_data) -> None:
    X_a = mixed_sample_data["X_a_only"].iloc[:40].reset_index(drop=True)
    Y_a = mixed_sample_data["Y_a_only"].iloc[:40].reset_index(drop=True)

    # Raw helper check: copies only multi-component HT-present rows, zeroes HT cols, preserves comp
    X_aug, Y_aug, sw = apply_ht_dropout_raw(X_a, Y_a, p_drop=0.25, random_state=42)
    assert len(X_aug) == 50  # 40 + 10 synthetic HT=0 rows
    assert len(Y_aug) == 50
    assert sw is not None and np.isclose(float(np.mean(sw)), 1.0, atol=1e-12)
    assert bool((X_aug.iloc[40:][HEAT_TREATMENT_COLS] == 0.0).all().all())
    flags_aug = compute_regime_flags(X_aug)
    assert int((flags_aug["is_ht_missing"] == 1.0).sum()) == 10
    assert int((flags_aug["is_ternary_phase_diagram"] == 1.0).sum()) == 0

    # Wrapper check: spy transformer receives augmented 50-row input with updated regime & delta_T=0
    spy = _RecordingTransformer()
    wrapper = HTDropoutWrapper(
        base_estimator=RandomForestClassifier(n_estimators=10, random_state=42, n_jobs=1),
        feature_engineer=spy,
        p_drop=0.25,
        random_state=42,
    ).fit(X_a, Y_a)

    fe_recorded: _RecordingTransformer = wrapper.feature_engineer_
    assert fe_recorded.fit_input_shape == (50, 34)  # 31 + 2 regime + 1 delta_T
    assert fe_recorded.fit_ht_missing_count == 10
    assert fe_recorded.fit_ternary_count == 0
    assert fe_recorded.fit_delta_t_zero_on_dropped is True


def test_direction_a_saved_artifacts_integrity(mixed_sample_data) -> None:
    abl_csv = OUTPUTS_DIR / "direction_a_ablations.csv"
    abl_json = OUTPUTS_DIR / "direction_a_ablations.json"
    best_json = OUTPUTS_DIR / "direction_a_best_config.json"
    sel_json = OUTPUTS_DIR / "direction_a_selection_log.json"
    ms_csv = OUTPUTS_DIR / "direction_a_multiseed.csv"

    for p in (abl_csv, abl_json, best_json, sel_json, ms_csv):
        assert p.is_file(), f"Missing M2 artifact: {p}"

    # 1. Ablations CSV & JSON
    abl_df = pd.read_csv(abl_csv, encoding="utf-8")
    assert len(abl_df) == len(EXPECTED_ABLATION_MODELS) * len(EXPECTED_SPLITS)
    assert set(abl_df["model"].unique()) == set(EXPECTED_ABLATION_MODELS)
    assert set(abl_df["split"].unique()) == set(EXPECTED_SPLITS)
    assert not abl_df[METRIC_COLS + ["internal_score", "cv5_comp", "gcv5_comp", "htm_comp"]].isna().any().any()

    abl_payload = json.loads(abl_json.read_text(encoding="utf-8"))
    assert len(abl_payload["ablations"]) == len(EXPECTED_ABLATION_MODELS)

    # 2. Best config & selection log
    best_cfg = json.loads(best_json.read_text(encoding="utf-8"))
    assert best_cfg["winning_model"] == "A_combined_converged"
    assert isinstance(best_cfg["winning_internal_score"], float)
    assert "state" in best_cfg and "internal_metrics" in best_cfg

    sel_log = json.loads(sel_json.read_text(encoding="utf-8"))
    for key in (
        "a1_tuning",
        "a2_minphys_screening",
        "a3_comp_weight_tuning",
        "a6_lp_tuning",
        "a7_proximity_tuning",
        "a8_polymorph_tuning",
        "additive_integration",
    ):
        assert len(sel_log[key]) > 0, f"Empty selection_log section: {key}"

    # 3. MultiSeed-5 CSV
    ms_df = pd.read_csv(ms_csv, encoding="utf-8")
    assert set(ms_df["split"].unique()) == {"test_20pct", "gen_29"}
    expected_seeds = {str(s) for s in MULTI_SEEDS} | {"mean", "std"}
    assert set(ms_df["seed"].astype(str).unique()) == expected_seeds
    assert not ms_df[METRIC_COLS].isna().any().any()

    # 4. OOF / Test-151 / Gen-29 .npz artifacts: shapes, [0, 1] finiteness, and metric match
    Y_train = mixed_sample_data["Y_train"]
    Y_test = mixed_sample_data["Y_test"]
    Y_gen = mixed_sample_data["Y_gen"]
    abl_lookup = {(r["model"], r["split"]): r for _, r in abl_df.iterrows()}

    for model_name in EXPECTED_ABLATION_MODELS:
        npz_path = OUTPUTS_DIR / f"direction_a_oof_{model_name}.npz"
        assert npz_path.is_file(), f"Missing {npz_path}"
        with np.load(npz_path, allow_pickle=False) as data:
            assert list(data["target_cols"]) == TARGET_COLS
            for prob_key, pred_key, expected_rows in (
                ("oof_prob_cv5", "oof_pred_cv5", 600),
                ("oof_prob_group_cv5", "oof_pred_group_cv5", 600),
                ("oof_prob_ht_masked", "oof_pred_ht_masked", 600),
                ("test_prob", "test_pred", 151),
                ("gen_prob", "gen_pred", 29),
            ):
                probs = data[prob_key]
                preds = data[pred_key]
                assert probs.shape == (expected_rows, 13), f"{npz_path.name} {prob_key}"
                assert preds.shape == (expected_rows, 13), f"{npz_path.name} {pred_key}"
                assert np.isfinite(probs).all()
                assert float(probs.min()) >= 0.0 and float(probs.max()) <= 1.0
                assert set(np.unique(preds)).issubset({0, 1})

            # Cross-verify saved arrays reproduce logged CSV metrics
            for split_name, y_true, p_key, pr_key in (
                ("train_cv5", Y_train, "oof_pred_cv5", "oof_prob_cv5"),
                ("train_group_cv5", Y_train, "oof_pred_group_cv5", "oof_prob_group_cv5"),
                ("ht_masked_600", Y_train, "oof_pred_ht_masked", "oof_prob_ht_masked"),
                ("test_151", Y_test, "test_pred", "test_prob"),
                ("gen_29", Y_gen, "gen_pred", "gen_prob"),
            ):
                m = evaluate_multilabel(y_true, data[p_key], Y_prob=data[pr_key])
                row = abl_lookup[(model_name, split_name)]
                assert np.isclose(float(m["micro_f1"]), float(row["micro_f1"]), atol=1e-9)
                assert np.isclose(
                    float(m["macro_f1_present"]), float(row["macro_f1_present"]), atol=1e-9
                )

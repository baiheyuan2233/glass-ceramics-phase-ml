"""Unit and black-box acceptance tests for Milestone M3: Direction B & Stacking."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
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
from src.direction_b_models import (
    MultiLabelDirectionBEstimator,
    RareClassGuardedBinaryEstimator,
    apply_ht_dropout_replication,
    clear_cuda_cache,
    make_realmlp_td_classifier,
    make_tabm_d_classifier,
    resolve_torch_device,
)
from src.features import compute_domain_descriptors
from src.features_v2 import GlassCeramicFeatureEngineerV2, compute_regime_flags
from src.metrics import evaluate_multilabel, extract_positive_probs
from src.validation import compute_internal_score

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


@pytest.mark.parametrize("factory_name", ["realmlp", "tabm"])
@pytest.mark.parametrize("n_pos", [0, 1, 3])
def test_rare_class_guarded_binary_estimator_edge_cases(
    factory_name: str, n_pos: int
) -> None:
    rng = np.random.default_rng(42)
    n_samples = 32
    X = rng.normal(size=(n_samples, 10)).astype(np.float32)
    y = np.zeros(n_samples, dtype=int)
    if n_pos > 0:
        y[:n_pos] = 1

    dev = resolve_torch_device("auto")
    base = (
        make_realmlp_td_classifier(device=dev, n_epochs=2, random_state=42)
        if factory_name == "realmlp"
        else make_tabm_d_classifier(device=dev, n_epochs=2, random_state=42)
    )
    fallback = RandomForestClassifier(n_estimators=10, random_state=42, n_jobs=1)

    guarded = RareClassGuardedBinaryEstimator(
        estimator=base,
        min_samples_for_val=5,
        allow_no_val_fit=True,
        fallback_estimator=fallback,
        random_state=42,
    ).fit(X, y)

    assert list(guarded.classes_) == [0, 1]
    if n_pos == 0:
        assert guarded._mode_ == "constant"
    elif n_pos == 1:
        assert guarded._mode_ == "fallback"
    elif factory_name == "realmlp":
        assert guarded._mode_ == "no_val"
    else:
        assert guarded._mode_ == "fallback"

    proba = guarded.predict_proba(X[:8])
    pred = guarded.predict(X[:8])
    assert proba.shape == (8, 2)
    assert np.isfinite(proba).all()
    assert float(proba.min()) >= 0.0 and float(proba.max()) <= 1.0
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)
    assert pred.shape == (8,) and set(np.unique(pred)).issubset({0, 1})
    if n_pos == 0:
        assert np.allclose(proba, np.tile([1.0, 0.0], (8, 1)))
        assert np.array_equal(pred, np.zeros(8, dtype=int))

    # Also verify all-1 single-class constant behavior
    if factory_name == "tabm" and n_pos == 0:
        guarded_all1 = RareClassGuardedBinaryEstimator(
            estimator=base, fallback_estimator=fallback, random_state=42
        ).fit(X, np.ones(n_samples, dtype=int))
        assert guarded_all1._mode_ == "constant"
        p_all1 = guarded_all1.predict_proba(X[:4])
        assert np.allclose(p_all1, np.tile([0.0, 1.0], (4, 1)))


class _NoSampleWeightBinaryClassifier(ClassifierMixin, BaseEstimator):
    """Binary classifier that rejects sample_weight to enforce Direction B contract."""

    def __init__(self, random_state: int = RANDOM_SEED) -> None:
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "_NoSampleWeightBinaryClassifier":
        rf = RandomForestClassifier(
            n_estimators=10, random_state=self.random_state, n_jobs=1
        )
        rf.fit(X, y)
        self.rf_ = rf
        self.classes_ = rf.classes_
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        return self.rf_.predict_proba(X)

    def predict(self, X: Any) -> np.ndarray:
        return self.rf_.predict(X)


class _SpyFeV2(BaseEstimator, TransformerMixin):
    def __init__(self) -> None:
        self.inner = GlassCeramicFeatureEngineerV2(
            feature_set="wt_norm_31_minphys", selected_phys_features=["delta_T"]
        )
        self.fit_rows: int = 0
        self.ht_missing_rows: int = 0
        self.ternary_rows: int = 0
        self.delta_t_zero_on_ht_missing: bool = False

    def fit(self, X: pd.DataFrame, y: Any = None) -> "_SpyFeV2":
        X_fe = self.inner.fit_transform(X, y)
        flags = compute_regime_flags(X)
        dom = compute_domain_descriptors(X)
        self.fit_rows = len(X_fe)
        ht_miss = flags["is_ht_missing"].to_numpy() > 0.5
        self.ht_missing_rows = int(ht_miss.sum())
        self.ternary_rows = int((flags["is_ternary_phase_diagram"].to_numpy() > 0.5).sum())
        self.delta_t_zero_on_ht_missing = (
            bool(np.allclose(dom.loc[ht_miss, "delta_T"].to_numpy(), 0.0))
            if np.any(ht_miss)
            else False
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.inner.transform(X)


def test_ht_dropout_replication_and_multilabel_direction_b_interface(datasets) -> None:
    X_train = datasets["X_train"]
    Y_train = datasets["Y_train"]
    X_test = datasets["X_test"]

    # Pick 40 Regime-A rows and 20 Regime-B rows from Train-600
    is_a = X_train.index < DATASET_A_COUNT
    X_a = X_train.loc[is_a].iloc[:40].reset_index(drop=True)
    Y_a = Y_train.loc[is_a].iloc[:40].reset_index(drop=True)
    X_b = X_train.loc[~is_a].iloc[:20].reset_index(drop=True)
    Y_b = Y_train.loc[~is_a].iloc[:20].reset_index(drop=True)

    # 1. Pure Regime-B rows are never duplicated by HT-dropout replication
    X_b_aug, Y_b_aug = apply_ht_dropout_replication(X_b, Y_b, p_drop=0.25, random_state=42)
    assert len(X_b_aug) == 20 and len(Y_b_aug) == 20

    # 2. Multi-component rows get deterministic HT=0 copies (no sample_weight)
    X_a_aug, Y_a_aug = apply_ht_dropout_replication(X_a, Y_a, p_drop=0.25, random_state=42)
    assert len(X_a_aug) == 50 and len(Y_a_aug) == 50
    assert bool((X_a_aug.iloc[40:][HEAT_TREATMENT_COLS] == 0.0).all().all())
    flags_aug = compute_regime_flags(X_a_aug)
    assert int((flags_aug["is_ht_missing"] == 1.0).sum()) == 10
    assert int((flags_aug["is_ternary_phase_diagram"] == 1.0).sum()) == 0

    # 3. MultiLabelDirectionBEstimator enforces n_jobs=1, never passes sample_weight,
    # and runs HT-dropout replication BEFORE feature engineering
    spy_fe = _SpyFeV2()
    est = MultiLabelDirectionBEstimator(
        base_estimator=_NoSampleWeightBinaryClassifier(random_state=42),
        feature_engineer=spy_fe,
        ht_dropout_p=0.25,
        ht_dropout_replicates=1,
        use_rare_class_guard=True,
        min_samples_for_val=5,
        clear_cuda_cache_per_label=False,
        random_state=42,
        n_jobs=-1,
    )
    assert est.n_jobs == 1
    est.fit(X_a, Y_a)

    recorded: _SpyFeV2 = est.feature_engineer_
    assert recorded.fit_rows == 50
    assert recorded.ht_missing_rows == 10
    assert recorded.ternary_rows == 0
    assert recorded.delta_t_zero_on_ht_missing is True

    X_ev = X_test.iloc[:15]
    prob = est.predict_proba(X_ev)
    pred = est.predict(X_ev)
    assert prob.shape == (15, 13)
    assert np.isfinite(prob).all()
    assert float(prob.min()) >= 0.0 and float(prob.max()) <= 1.0
    assert np.allclose(prob, extract_positive_probs(est, X_ev), atol=1e-12)
    assert pred.shape == (15, 13) and set(np.unique(pred)).issubset({0, 1})


def test_gpu_cuda_sm120_and_tabm_multilabel_smoke(datasets) -> None:
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU is not available in this environment.")

    # 1. Lightweight CUDA tensor matmul smoke test
    a = torch.randn((64, 32), device="cuda", dtype=torch.float32)
    b = torch.randn((32, 16), device="cuda", dtype=torch.float32)
    c = a @ b
    torch.cuda.synchronize()
    assert c.shape == (64, 16)
    assert bool(torch.isfinite(c).all().item())
    clear_cuda_cache()

    # 2. Fast MultiLabelDirectionBEstimator GPU smoke check with TabM-D (2 epochs)
    X_train = datasets["X_train"].iloc[:60]
    Y_train = datasets["Y_train"].iloc[:60]
    X_ev = datasets["X_gen"].iloc[:10]

    fe = GlassCeramicFeatureEngineerV2(feature_set="wt_norm_31_regime")
    tabm_base = make_tabm_d_classifier(
        device="cuda",
        n_epochs=2,
        val_fraction=0.2,
        random_state=RANDOM_SEED,
        verbosity=0,
    )
    ml_tabm = MultiLabelDirectionBEstimator(
        base_estimator=tabm_base,
        feature_engineer=fe,
        ht_dropout_p=0.15,
        use_rare_class_guard=True,
        min_samples_for_val=5,
        clear_cuda_cache_per_label=True,
        random_state=RANDOM_SEED,
        n_jobs=1,
    ).fit(X_train, Y_train)

    modes = [getattr(head, "_mode_", None) for head in ml_tabm.estimators_]
    assert "primary" in modes  # common labels hit GPU TabM primary mode
    assert any(m in ("constant", "fallback") for m in modes)  # rare/absent labels guarded

    prob = ml_tabm.predict_proba(X_ev)
    pred = ml_tabm.predict(X_ev)
    assert prob.shape == (10, 13)
    assert np.isfinite(prob).all()
    assert float(prob.min()) >= 0.0 and float(prob.max()) <= 1.0
    assert pred.shape == (10, 13) and set(np.unique(pred)).issubset({0, 1})


def test_direction_b_saved_artifacts_integrity(datasets) -> None:
    res_csv = OUTPUTS_DIR / "direction_b_results.csv"
    res_json = OUTPUTS_DIR / "direction_b_results.json"
    best_json = OUTPUTS_DIR / "direction_b_best_config.json"
    sel_json = OUTPUTS_DIR / "direction_b_selection_log.json"
    ms_csv = OUTPUTS_DIR / "direction_b_multiseed.csv"

    for p in (res_csv, res_json, best_json, sel_json, ms_csv):
        assert p.is_file(), f"Missing M3 Direction B artifact: {p}"

    df = pd.read_csv(res_csv, encoding="utf-8")
    assert len(df) == len(EXPECTED_DIR_B_MODELS) * len(EXPECTED_SPLITS)
    assert set(df["model"].unique()) == set(EXPECTED_DIR_B_MODELS)
    assert set(df["split"].unique()) == set(EXPECTED_SPLITS)
    assert not df[METRIC_COLS + ["internal_score", "cv5_comp", "gcv5_comp", "htm_comp"]].isna().any().any()

    best_cfg = json.loads(best_json.read_text(encoding="utf-8"))
    ranked_top = max(
        df[["model", "internal_score"]].drop_duplicates().to_dict("records"),
        key=lambda r: float(r["internal_score"]),
    )
    assert best_cfg["winning_model"] == ranked_top["model"]
    assert np.isclose(best_cfg["winning_internal_score"], float(ranked_top["internal_score"]), atol=1e-12)
    # Selection artifacts must never store blind Test-151 / Gen-29 metrics
    assert "test_151" not in best_cfg and "gen_29" not in best_cfg
    sel_log = json.loads(sel_json.read_text(encoding="utf-8"))
    assert len(sel_log["tabpfn_ablations"]) == 4
    assert len(sel_log["tabicl_mo_ablations"]) == 2
    for rec in sel_log["candidate_internal_ranking"]:
        assert "test_151" not in rec and "gen_29" not in rec

    ms_df = pd.read_csv(ms_csv, encoding="utf-8")
    assert len(ms_df) == len(EXPECTED_DIR_B_MODELS) * 2 * (len(MULTI_SEEDS) + 2)
    assert set(ms_df["model"].unique()) == set(EXPECTED_DIR_B_MODELS)
    assert set(ms_df["split"].unique()) == {"test_20pct", "gen_29"}
    assert set(ms_df["seed"].astype(str).unique()) == ({str(s) for s in MULTI_SEEDS} | {"mean", "std"})
    assert not ms_df[METRIC_COLS].isna().any().any()

    Y_train = datasets["Y_train"]
    Y_test = datasets["Y_test"]
    Y_gen = datasets["Y_gen"]
    lookup = {(r["model"], r["split"]): r for _, r in df.iterrows()}

    for model_name in EXPECTED_DIR_B_MODELS:
        npz_path = OUTPUTS_DIR / f"direction_b_oof_{model_name}.npz"
        assert npz_path.is_file(), f"Missing {npz_path}"
        with np.load(npz_path, allow_pickle=False) as z:
            assert list(z["target_cols"]) == TARGET_COLS
            for prob_k, pred_k, n_rows in (
                ("oof_prob_cv5", "oof_pred_cv5", 600),
                ("oof_prob_group_cv5", "oof_pred_group_cv5", 600),
                ("oof_prob_ht_masked", "oof_pred_ht_masked", 600),
                ("test_prob", "test_pred", 151),
                ("gen_prob", "gen_pred", 29),
            ):
                probs = z[prob_k]
                preds = z[pred_k]
                assert probs.shape == (n_rows, 13)
                assert preds.shape == (n_rows, 13)
                assert np.isfinite(probs).all()
                assert float(probs.min()) >= 0.0 and float(probs.max()) <= 1.0
                assert set(np.unique(preds)).issubset({0, 1})

            for split_name, y_true, pk, prk in (
                ("train_cv5", Y_train, "oof_pred_cv5", "oof_prob_cv5"),
                ("train_group_cv5", Y_train, "oof_pred_group_cv5", "oof_prob_group_cv5"),
                ("ht_masked_600", Y_train, "oof_pred_ht_masked", "oof_prob_ht_masked"),
                ("test_151", Y_test, "test_pred", "test_prob"),
                ("gen_29", Y_gen, "gen_pred", "gen_prob"),
            ):
                m = evaluate_multilabel(y_true, z[pk], Y_prob=z[prk])
                row = lookup[(model_name, split_name)]
                assert np.isclose(float(m["micro_f1"]), float(row["micro_f1"]), atol=1e-9)
                assert np.isclose(float(m["macro_f1_present"]), float(row["macro_f1_present"]), atol=1e-9)


def test_stacking_saved_artifacts_integrity_and_zero_leakage(datasets) -> None:
    res_csv = OUTPUTS_DIR / "stacking_results.csv"
    res_json = OUTPUTS_DIR / "stacking_results.json"
    best_json = OUTPUTS_DIR / "stacking_best_config.json"
    weights_csv = OUTPUTS_DIR / "stacking_weights.csv"
    ms_csv = OUTPUTS_DIR / "stacking_multiseed.csv"
    best_npz = OUTPUTS_DIR / "stacking_oof_Stacker_Best.npz"

    for p in (res_csv, res_json, best_json, weights_csv, ms_csv, best_npz):
        assert p.is_file(), f"Missing M3 Stacking artifact: {p}"

    df = pd.read_csv(res_csv, encoding="utf-8")
    assert set(df["split"].unique()) == set(EXPECTED_SPLITS)
    assert len(df) % len(EXPECTED_SPLITS) == 0
    assert not df[METRIC_COLS + ["internal_score", "cv5_comp", "gcv5_comp", "htm_comp"]].isna().any().any()

    res_payload = json.loads(res_json.read_text(encoding="utf-8"))
    best_cfg = json.loads(best_json.read_text(encoding="utf-8"))

    # Anti-leakage verification:
    # 1. best_config contains zero blind Test-151 or Gen-29 keys
    assert "test_151" not in best_cfg and "gen_29" not in best_cfg
    for rec in best_cfg["level1_internal_ranking"]:
        assert "test_151" not in rec and "gen_29" not in rec

    # 2. Winning stacker must strictly maximize internal_score across all stacker candidates
    stackers = res_payload["stackers"]
    assert len(stackers) >= 10
    top_stacker = max(stackers, key=lambda s: float(s["internal_score"]))
    assert best_cfg["winning_stacker"] == top_stacker["model"]
    assert np.isclose(
        best_cfg["winning_internal_score"], float(top_stacker["internal_score"]), atol=1e-12
    )

    # 3. Verify internal_score matches exact 3-way formula on every stacker record
    for s in stackers:
        sp = s["splits"]
        expected_int = compute_internal_score(
            sp["train_cv5"], sp["train_group_cv5"], sp["ht_masked_a354"]
        )
        assert np.isclose(float(s["internal_score"]), expected_int, atol=1e-12)

    # 4. Verify stacking_weights.csv validity (simplex weights sum to 1.0 in [0, 1])
    w_df = pd.read_csv(weights_csv, encoding="utf-8")
    assert len(w_df) > 0
    assert np.isfinite(w_df["value"].to_numpy()).all()
    simplex_df = w_df[w_df["weight_type"] == "simplex_weight"]
    assert len(simplex_df) > 0
    assert bool((simplex_df["value"] >= -1e-9).all()) and bool((simplex_df["value"] <= 1.0 + 1e-9).all())
    grp_sums = simplex_df.groupby(["stacker", "target"])["value"].sum()
    assert np.allclose(grp_sums.to_numpy(), 1.0, atol=1e-5)

    # 5. Verify stacking_multiseed.csv schema
    ms_df = pd.read_csv(ms_csv, encoding="utf-8")
    assert set(ms_df["split"].unique()) == {"test_20pct", "gen_29"}
    assert set(ms_df["seed"].astype(str).unique()) == ({str(s) for s in MULTI_SEEDS} | {"mean", "std"})
    assert "Stacker_Best" in set(ms_df["model"].unique())
    assert not ms_df[METRIC_COLS].isna().any().any()

    # 6. Verify Stacker_Best and all saved stacking_oof_*.npz shapes & consistency
    Y_train = datasets["Y_train"]
    Y_test = datasets["Y_test"]
    Y_gen = datasets["Y_gen"]
    winner_lookup = {(r["model"], r["split"]): r for _, r in df.iterrows()}

    npz_files = sorted(OUTPUTS_DIR.glob("stacking_oof_*.npz"))
    assert len(npz_files) >= 1
    for npz_path in npz_files:
        with np.load(npz_path, allow_pickle=False) as z:
            assert list(z["target_cols"]) == TARGET_COLS
            for prob_k, pred_k, n_rows in (
                ("oof_prob_cv5", "oof_pred_cv5", 600),
                ("oof_prob_group_cv5", "oof_pred_group_cv5", 600),
                ("oof_prob_ht_masked", "oof_pred_ht_masked", 600),
                ("test_prob", "test_pred", 151),
                ("gen_prob", "gen_pred", 29),
            ):
                probs = z[prob_k]
                preds = z[pred_k]
                assert probs.shape == (n_rows, 13)
                assert preds.shape == (n_rows, 13)
                assert np.isfinite(probs).all()
                assert float(probs.min()) >= 0.0 and float(probs.max()) <= 1.0
                assert set(np.unique(preds)).issubset({0, 1})

            if npz_path.name == "stacking_oof_Stacker_Best.npz":
                win_name = best_cfg["winning_stacker"]
                for split_name, y_true, pk, prk in (
                    ("train_cv5", Y_train, "oof_pred_cv5", "oof_prob_cv5"),
                    ("train_group_cv5", Y_train, "oof_pred_group_cv5", "oof_prob_group_cv5"),
                    ("ht_masked_600", Y_train, "oof_pred_ht_masked", "oof_prob_ht_masked"),
                    ("test_151", Y_test, "test_pred", "test_prob"),
                    ("gen_29", Y_gen, "gen_pred", "gen_prob"),
                ):
                    m = evaluate_multilabel(y_true, z[pk], Y_prob=z[prk])
                    row = winner_lookup[(win_name, split_name)]
                    assert np.isclose(float(m["micro_f1"]), float(row["micro_f1"]), atol=1e-9)
                    assert np.isclose(float(m["macro_f1_present"]), float(row["macro_f1_present"]), atol=1e-9)


def test_build_level1_templates_for_multiseed_instantiation_and_clone() -> None:
    from src.run_stacking import _build_level1_templates_for_multiseed

    all_pool = [
        "A_combined_converged",
        "A4_rotation_rf",
        "A5_cascade_forest",
        "B1_TabPFN_v2",
        "B2_TabICL_v2_MO",
        "B2_TabICL_v2_LP23",
        "B3_RealMLP_TD",
        "B4_TabM_D",
        "B5_ExtraTrees_v2",
        "B6_CatBoost_v2",
        "B7_LightGBM_v2",
    ]
    selected_phys = ["optical_basicity", "ratio_SiO2_Al2O3_mol"]

    templates = _build_level1_templates_for_multiseed(all_pool, selected_phys)
    assert set(templates.keys()) == set(all_pool)

    for name, est in templates.items():
        cloned = clone(est)
        assert type(cloned) is type(est), f"Clone type mismatch for {name}"
        assert hasattr(cloned, "fit") and hasattr(cloned, "predict_proba")

    # Verify CascadeForestClassifier and RotationForestClassifier parameters directly
    cas_est = templates["A5_cascade_forest"].estimator_a
    assert cas_est.n_estimators_per_forest == 100
    assert cas_est.n_layers_max == 4
    rot_est = templates["A4_rotation_rf"].estimator_a
    assert rot_est.n_estimators == 60
    assert rot_est.subset_size == 6

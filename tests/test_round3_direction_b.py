"""Unit, zero-leakage, and artifact integrity tests for Milestone M3: Direction B V3."""

from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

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
from src.direction_a_models import HTDropoutWrapper, LabelPowersetHybridClassifier
from src.direction_b_models import clear_cuda_cache, resolve_torch_device
from src.direction_b_v3 import (
    CompOnlyHTBlendTreeEstimator,
    RegimeRoutedDirectionBEstimator,
    StratifiedBaggedDirectionBEstimator,
    build_direction_b_v3_templates,
    build_realmlp_td_v3_multilabel,
    build_tabicl_v3_lp23,
    build_tabicl_v3_multilabel,
    build_tabm_d_v3_multilabel,
    build_tabpfn_v3_multilabel,
    build_tree_v3_estimator,
    make_direction_b_v3_estimator,
)
from src.features_v2 import compute_regime_flags
from src.features_v3 import (
    GlassCeramicFeatureEngineerV3,
    is_thermal_or_regime_feature,
    screen_v3_features_joint_cv,
)
from src.metrics import evaluate_multilabel, extract_positive_probs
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


def _has_forbidden_keys_recursive(obj: Any, forbidden: tuple[str, ...] = ("test_151", "gen_29")) -> bool:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k) in forbidden:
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


class _NoSampleWeightSpyEstimator(ClassifierMixin, BaseEstimator):
    """Spy estimator whose fit() strictly rejects sample_weight and records regime/feature invariants."""

    def __init__(self, expected_regime: str | None = None, forbid_thermal: bool = False) -> None:
        self.expected_regime = expected_regime
        self.forbid_thermal = forbid_thermal

    def fit(self, X: Any, y: Any) -> "_NoSampleWeightSpyEstimator":
        # Note: intentionally NO sample_weight parameter in signature -> TypeError if passed!
        if isinstance(X, pd.DataFrame):
            self.fit_columns_ = list(X.columns)
            if self.forbid_thermal:
                bad = [c for c in self.fit_columns_ if is_thermal_or_regime_feature(c)]
                assert not bad, f"Thermal/regime cols leaked into CompOnly branch: {bad}"
            if self.expected_regime == "A" and "is_ternary_phase_diagram" in X.columns:
                assert bool((X["is_ternary_phase_diagram"] == 0.0).all())
            elif self.expected_regime == "B" and "is_ternary_phase_diagram" in X.columns:
                assert bool((X["is_ternary_phase_diagram"] == 1.0).all())
        self.fit_n_rows_ = len(X)
        y_raw = np.asarray(y, dtype=int)
        if y_raw.ndim == 1 and np.unique(y_raw).size > 2:
            self._is_multiclass_ = True
            self.rf_ = RandomForestClassifier(n_estimators=15, random_state=42, n_jobs=1).fit(X, y_raw)
            self.classes_ = self.rf_.classes_
            self.n_targets_ = 1
        else:
            self._is_multiclass_ = False
            y_arr = y_raw[:, None] if y_raw.ndim == 1 else y_raw
            self.n_targets_ = y_arr.shape[1]
            y_fit = y_arr.ravel() if self.n_targets_ == 1 else y_arr
            self.rf_ = RandomForestClassifier(n_estimators=15, random_state=42, n_jobs=1).fit(X, y_fit)
            self.classes_ = [np.array([0, 1], dtype=int) for _ in range(self.n_targets_)]
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        if getattr(self, "_is_multiclass_", False):
            return np.asarray(self.rf_.predict_proba(X), dtype=float)
        return extract_positive_probs(self.rf_, X)

    def predict(self, X: Any) -> np.ndarray:
        if getattr(self, "_is_multiclass_", False):
            return np.asarray(self.rf_.predict(X), dtype=int)
        return (self.predict_proba(X) >= 0.5).astype(int)


def test_regime_routed_direction_b_enforces_no_sample_weight_and_isolation(datasets) -> None:
    X_train = datasets["X_train"]
    Y_train = datasets["Y_train"]
    flags_tr = compute_regime_flags(X_train)
    idx_a = np.where(flags_tr["is_ternary_phase_diagram"].to_numpy() < 0.5)[0][:40]
    idx_b = np.where(flags_tr["is_ternary_phase_diagram"].to_numpy() > 0.5)[0][:30]
    sub_idx = np.concatenate([idx_a, idx_b])
    X_sub = X_train.iloc[sub_idx].reset_index(drop=True)
    Y_sub = Y_train.iloc[sub_idx].reset_index(drop=True)

    fe_a = GlassCeramicFeatureEngineerV3(feature_set="wt_norm_31_regime")
    fe_b = GlassCeramicFeatureEngineerV3(feature_set="wt_norm_31_regime")

    # 1. Attempting to pass use_sample_weight=True or fit(..., sample_weight=...) is hard-blocked
    est0 = RegimeRoutedDirectionBEstimator(
        estimator_a=_NoSampleWeightSpyEstimator(expected_regime="A"),
        estimator_b=_NoSampleWeightSpyEstimator(expected_regime="B"),
        feature_engineer_a=fe_a,
        feature_engineer_b=fe_b,
        componly_estimator=_NoSampleWeightSpyEstimator(forbid_thermal=True),
        componly_feature_engineer=GlassCeramicFeatureEngineerV3(
            feature_set="wt_norm_27_componly", screen_with_joint_cv=False
        ),
        w_comp=0.0,
        ht_dropout_p=0.20,
        use_sample_weight=True,
        clear_cuda_cache_after_branch=False,
    )
    assert est0.use_sample_weight is False

    sw_dummy = np.ones(len(X_sub), dtype=float)
    est0.fit(X_sub, Y_sub, sample_weight=sw_dummy)
    assert est0.has_a_ is True and est0.has_b_ is True
    # 40 Regime A rows + 20% = 8 HT-dropout copies = 48 rows; Regime B untouched = 30 rows
    assert est0.branch_a_.fitted_estimator_.fit_n_rows_ == 48
    assert est0.branch_b_.fitted_estimator_.fit_n_rows_ == 30

    # 2. Wrapping HTDropoutWrapper(use_sample_weight=True) & LabelPowersetHybridClassifier also enforces unweighted
    ht_wrapped = HTDropoutWrapper(
        base_estimator=_NoSampleWeightSpyEstimator(),
        feature_engineer=GlassCeramicFeatureEngineerV3(feature_set="wt_norm_31_regime"),
        p_drop=0.0,
        comp_weight_alpha=0.5,
        use_sample_weight=True,
    )
    lp_wrapped = LabelPowersetHybridClassifier(
        lp_estimator=_NoSampleWeightSpyEstimator(),
        marg_estimator=_NoSampleWeightSpyEstimator(),
    )
    est_ht_lp = RegimeRoutedDirectionBEstimator(
        estimator_a=ht_wrapped,
        estimator_b=lp_wrapped,
        feature_engineer_a=None,
        feature_engineer_b=GlassCeramicFeatureEngineerV3(feature_set="wt_norm_31_regime"),
        use_sample_weight=True,
        clear_cuda_cache_after_branch=False,
    ).fit(X_sub, Y_sub, sample_weight=sw_dummy)
    assert est_ht_lp.branch_a_.fitted_estimator_.use_sample_weight is False
    p_ht_lp = est_ht_lp.predict_proba(X_sub[:10])
    assert p_ht_lp.shape == (10, 13) and np.isfinite(p_ht_lp).all()

    # 3. w_comp > 0 blends ONLY on Regime_A0, leaving Regime_A1 and Regime_B identical to w_comp=0
    est_blend = clone(est0).set_params(w_comp=0.50).fit(X_sub, Y_sub)
    X_eval = pd.concat(
        [
            X_sub.iloc[:5],                           # Regime A1
            mask_multicomponent_ht(X_sub.iloc[:5]),   # Regime A0
            X_sub.iloc[-5:],                          # Regime B
        ],
        ignore_index=True,
    )
    p0 = est0.predict_proba(X_eval)
    p_blend = est_blend.predict_proba(X_eval)
    assert np.allclose(p0[:5], p_blend[:5], atol=1e-12)     # Regime A1 unchanged
    assert np.allclose(p0[-5:], p_blend[-5:], atol=1e-12)   # Regime B unchanged
    assert not np.allclose(p0[5:10], p_blend[5:10], atol=1e-6)  # Regime A0 blended


def test_regime_routed_lp_nonempty_rescue_preserved_with_w_comp(datasets) -> None:
    """Verify w_comp > 0 preserves identical LP non-empty rescue predictions on Regime_A1 & Regime_B."""
    X_train = datasets["X_train"]
    Y_train = datasets["Y_train"]
    flags_tr = compute_regime_flags(X_train)
    idx_a = np.where(flags_tr["is_ternary_phase_diagram"].to_numpy() < 0.5)[0][:45]
    idx_b = np.where(flags_tr["is_ternary_phase_diagram"].to_numpy() > 0.5)[0][:35]
    sub_idx = np.concatenate([idx_a, idx_b])
    X_sub = X_train.iloc[sub_idx].reset_index(drop=True)
    Y_sub = Y_train.iloc[sub_idx].reset_index(drop=True)

    def _make_lp_head() -> LabelPowersetHybridClassifier:
        return LabelPowersetHybridClassifier(
            lp_estimator=_NoSampleWeightSpyEstimator(),
            marg_estimator=_NoSampleWeightSpyEstimator(),
            lam=0.65,
            threshold=0.99,  # force all probs < threshold so non-empty LP rescue must fire
            empty_conf_thresh=1.0,
            rescue_mode="top1_marginal",
            random_state=RANDOM_SEED,
        )

    base_kw = dict(
        estimator_a=_make_lp_head(),
        estimator_b=_make_lp_head(),
        feature_engineer_a=GlassCeramicFeatureEngineerV3(
            feature_set="wt_norm_31_regime", screen_with_joint_cv=False
        ),
        feature_engineer_b=GlassCeramicFeatureEngineerV3(
            feature_set="wt_norm_31_regime", screen_with_joint_cv=False
        ),
        componly_estimator=_NoSampleWeightSpyEstimator(forbid_thermal=True),
        componly_feature_engineer=GlassCeramicFeatureEngineerV3(
            feature_set="wt_norm_27_componly", screen_with_joint_cv=False
        ),
        ht_dropout_p=0.0,
        zero_inactive_targets=False,
        clear_cuda_cache_after_branch=False,
        random_state=RANDOM_SEED,
        threshold=0.99,
    )
    est0 = RegimeRoutedDirectionBEstimator(w_comp=0.0, **base_kw).fit(X_sub, Y_sub)
    est_blend = RegimeRoutedDirectionBEstimator(w_comp=0.55, **base_kw).fit(X_sub, Y_sub)

    X_eval = pd.concat(
        [
            X_sub.iloc[:8],                           # Regime A1
            mask_multicomponent_ht(X_sub.iloc[:8]),   # Regime A0
            X_sub.iloc[-8:],                          # Regime B
        ],
        ignore_index=True,
    )
    pred_0 = est0.predict(X_eval)
    pred_blend = est_blend.predict(X_eval)

    # LP non-empty rescue must remain active across ALL three subsets
    assert bool((pred_0.sum(axis=1) >= 1).all())
    assert bool((pred_blend.sum(axis=1) >= 1).all())
    # Regime_A1 and Regime_B predictions (including LP rescue) must be bit-identical
    assert np.array_equal(pred_0[:8], pred_blend[:8])
    assert np.array_equal(pred_0[-8:], pred_blend[-8:])


def test_regime_routed_direction_b_empty_regime_handling(datasets) -> None:
    X_train = datasets["X_train"]
    Y_train = datasets["Y_train"]
    flags_tr = compute_regime_flags(X_train)
    idx_a = np.where(flags_tr["is_ternary_phase_diagram"].to_numpy() < 0.5)[0][:30]
    idx_b = np.where(flags_tr["is_ternary_phase_diagram"].to_numpy() > 0.5)[0][:30]

    X_a_only = X_train.iloc[idx_a].reset_index(drop=True)
    Y_a_only = Y_train.iloc[idx_a].reset_index(drop=True)
    X_b_only = X_train.iloc[idx_b].reset_index(drop=True)
    Y_b_only = Y_train.iloc[idx_b].reset_index(drop=True)
    X_mixed = pd.concat([X_a_only.iloc[:4], X_b_only.iloc[:4]], ignore_index=True)

    # Fit only on Regime A -> has_b_ == False
    est_a_only = RegimeRoutedDirectionBEstimator(
        estimator_a=_NoSampleWeightSpyEstimator(),
        estimator_b=_NoSampleWeightSpyEstimator(),
        componly_estimator=_NoSampleWeightSpyEstimator(forbid_thermal=True),
        w_comp=0.40,
        ht_dropout_p=0.15,
        clear_cuda_cache_after_branch=False,
    ).fit(X_a_only, Y_a_only)
    assert est_a_only.has_a_ is True and est_a_only.has_b_ is False
    p_mix_a = est_a_only.predict_proba(X_mixed)
    pred_mix_a = est_a_only.predict(X_mixed)
    assert p_mix_a.shape == (8, 13) and np.isfinite(p_mix_a).all()
    assert pred_mix_a.shape == (8, 13) and set(np.unique(pred_mix_a)).issubset({0, 1})

    # Fit only on Regime B -> has_a_ == False
    est_b_only = RegimeRoutedDirectionBEstimator(
        estimator_a=_NoSampleWeightSpyEstimator(),
        estimator_b=_NoSampleWeightSpyEstimator(),
        componly_estimator=_NoSampleWeightSpyEstimator(forbid_thermal=True),
        w_comp=0.40,
        ht_dropout_p=0.15,
        clear_cuda_cache_after_branch=False,
    ).fit(X_b_only, Y_b_only)
    assert est_b_only.has_a_ is False and est_b_only.has_b_ is True
    p_mix_b = est_b_only.predict_proba(X_mixed)
    pred_mix_b = est_b_only.predict(X_mixed)
    assert p_mix_b.shape == (8, 13) and np.isfinite(p_mix_b).all()
    assert pred_mix_b.shape == (8, 13) and set(np.unique(pred_mix_b)).issubset({0, 1})


def test_stratified_bagged_deep_tabular_rare_class_and_smoke(datasets) -> None:
    # 1. Synthetic rare-class edge cases (0, 1, 3, 12 positives) with n_bag=3
    rng = np.random.default_rng(42)
    X_syn = rng.normal(size=(40, 8)).astype(np.float32)
    Y_syn = np.zeros((40, 4), dtype=int)
    Y_syn[:1, 1] = 1
    Y_syn[:3, 2] = 1
    Y_syn[:12, 3] = 1

    bagger = StratifiedBaggedDirectionBEstimator(
        base_estimator=RandomForestClassifier(n_estimators=10, random_state=42, n_jobs=1),
        n_bag=3,
        subsample_frac=0.85,
        min_samples_for_val=5,
        use_quantile_scaler=True,
        clear_cuda_cache_per_label=False,
        random_state=42,
    ).fit(X_syn, Y_syn)

    assert len(bagger.target_bags_) == 4
    assert len(bagger.target_bags_[0]) == 1  # constant
    assert len(bagger.target_bags_[1]) == 3  # rare-class guarded
    assert len(bagger.target_bags_[2]) == 3  # rare-class guarded
    assert len(bagger.target_bags_[3]) == 3  # stratified bagged

    p_syn = bagger.predict_proba(X_syn[:8])
    assert p_syn.shape == (8, 4) and np.isfinite(p_syn).all()
    assert np.allclose(p_syn[:, 0], 0.0)

    # 2. Smoke check with RealMLP_TD_v3 & TabM_D_v3 (2 epochs) inside RegimeRoutedDirectionBEstimator
    dev = resolve_torch_device("auto")
    X_train = datasets["X_train"].iloc[:60]
    Y_train = datasets["Y_train"].iloc[:60]
    X_ev = datasets["X_gen"].iloc[:8]

    gc.collect()
    clear_cuda_cache()
    for builder in (build_realmlp_td_v3_multilabel, build_tabm_d_v3_multilabel):
        est = builder(
            device=dev,
            fe_mode="wt_norm_31_regime",
            ht_dropout_p=0.15,
            n_bag=2,
            n_epochs=2,
            min_samples_for_val=5,
            random_state=RANDOM_SEED,
        ).fit(X_train, Y_train)
        p_ev = est.predict_proba(X_ev)
        pred_ev = est.predict(X_ev)
        assert p_ev.shape == (8, 13) and np.isfinite(p_ev).all()
        assert float(p_ev.min()) >= 0.0 and float(p_ev.max()) <= 1.0
        assert pred_ev.shape == (8, 13) and set(np.unique(pred_ev)).issubset({0, 1})
        # Verify fitted bag torch modules were offloaded to CPU after fit/predict
        if dev.startswith("cuda"):
            for br in (est.branch_a_, est.branch_b_):
                if br is not None and br.fitted_estimator_ is not None:
                    for bags_j in br.fitted_estimator_.target_bags_:
                        for guarded in bags_j:
                            inner = getattr(guarded, "fitted_estimator_", None)
                            alg = getattr(inner, "alg_interface_", None)
                            if alg is not None:
                                m_rm = getattr(alg, "model", None)
                                if m_rm is not None:
                                    assert all(p.device.type == "cpu" for p in m_rm.parameters())
                                for sub in getattr(alg, "sub_split_interfaces", []) or []:
                                    m_tm = getattr(sub, "model_", None)
                                    if m_tm is not None:
                                        assert all(p.device.type == "cpu" for p in m_tm.parameters())
        del est
        gc.collect()
        clear_cuda_cache()


def test_tree_v3_builders_and_factories(datasets) -> None:
    X_train = datasets["X_train"]
    Y_train = datasets["Y_train"]
    X_ev = datasets["X_gen"].iloc[:8]

    flags = compute_regime_flags(X_train)
    idx_a = np.where(flags["is_ternary_phase_diagram"].to_numpy() < 0.5)[0][:35]
    idx_b = np.where(flags["is_ternary_phase_diagram"].to_numpy() > 0.5)[0][:25]
    sub = np.concatenate([idx_a, idx_b])
    X_sub = X_train.iloc[sub]
    Y_sub = Y_train.iloc[sub]

    phys = ["optical_basicity", "zro2_tio2_log_ratio", "stoich_dist_keatite"]
    for kind, kw in (
        ("extratrees", {"n_estimators": 20, "n_jobs": 1}),
        ("catboost", {"iterations": 15, "depth": 3, "thread_count": 2}),
        ("lightgbm", {"n_estimators": 15, "max_depth": 3}),
        ("xgboost", {"n_estimators": 15, "max_depth": 3}),
    ):
        est = build_tree_v3_estimator(
            tree_kind=kind,  # type: ignore[arg-type]
            fe_mode="wt_norm_31_v3phys",
            selected_phys=phys,
            p_drop=0.20,
            comp_weight_alpha=0.50,
            w_comp=0.40,
            random_state=RANDOM_SEED,
            core_kwargs=kw,
        )
        assert isinstance(est, CompOnlyHTBlendTreeEstimator)
        est_cloned = clone(est).fit(X_sub, Y_sub)
        p_ev = est_cloned.predict_proba(X_ev)
        pred_ev = est_cloned.predict(X_ev)
        assert p_ev.shape == (8, 13) and np.isfinite(p_ev).all()
        assert float(p_ev.min()) >= 0.0 and float(p_ev.max()) <= 1.0
        assert pred_ev.shape == (8, 13) and set(np.unique(pred_ev)).issubset({0, 1})

    # Verify TabICL_LP23_v3 kv_cache settings & sample_weight enforcement
    lp23 = build_tabicl_v3_lp23(
        device="cpu",
        fe_mode="wt_norm_31_v3phys",
        selected_phys=phys,
        ht_dropout_p=0.15,
        lam=0.65,
        n_estimators=8,
    )
    assert lp23.use_sample_weight is False
    assert lp23.estimator_a.lp_estimator.kv_cache is False
    assert lp23.estimator_a.lp_estimator.support_many_classes is True
    assert lp23.estimator_a.marg_estimator.base_estimator.kv_cache is True

    # Verify TabPFN & TabICL MO builders
    pfn_v3 = build_tabpfn_v3_multilabel(device="cpu", selected_phys=phys, ht_dropout_p=0.15)
    icl_mo = build_tabicl_v3_multilabel(device="cpu", selected_phys=phys, ht_dropout_p=0.15)
    assert pfn_v3.use_sample_weight is False and icl_mo.use_sample_weight is False

    # Verify config-driven factories
    cfg_mock = {
        "selected_phys": phys,
        "active_models": [
            "B1_TabPFN_v3",
            "B2_TabICL_v3_MO",
            "B2_TabICL_v3_LP23",
            "B5_ExtraTrees_v3",
            "B6_CatBoost_v3",
            "B7_LightGBM_v3",
            "B8_XGBoost_v3",
        ],
        "retired_models": ["B3_RealMLP_TD_v3", "B4_TabM_D_v3"],
        "model_configs": {
            "B2_TabICL_v3_LP23": {"fe_mode": "wt_norm_31_v3phys", "ht_dropout_p": 0.15, "lam": 0.65, "n_estimators": 8},
            "B8_XGBoost_v3": {"fe_mode": "wt_norm_31_v3phys", "p_drop": 0.20, "comp_weight_alpha": 0.50, "w_comp": 0.40},
        },
    }
    tmpls_active = build_direction_b_v3_templates(cfg_mock, phys, device="cpu", include_retired=False)
    assert set(tmpls_active.keys()) == set(cfg_mock["active_models"])
    tmpls_all = build_direction_b_v3_templates(cfg_mock, phys, device="cpu", include_retired=True)
    assert "B3_RealMLP_TD_v3" in tmpls_all and "B4_TabM_D_v3" in tmpls_all
    for name, est in tmpls_all.items():
        c = clone(est)
        assert type(c) is type(est), f"clone failed for {name}"

    single_xgb = make_direction_b_v3_estimator("B8_XGBoost_v3", cfg_mock, phys, device="cpu")
    assert isinstance(single_xgb, CompOnlyHTBlendTreeEstimator)


def test_direction_b_v3_test151_perturbation_invariance(datasets) -> None:
    X_c = datasets["X_c"]
    Y_c = datasets["Y_c"]
    X_test = datasets["X_test"]
    X_gen = datasets["X_gen"]

    X_c_pert = X_c.copy()
    Y_c_pert = Y_c.copy()
    X_c_pert.loc[X_test.index, COMPOSITION_COLS] = 0.0
    X_c_pert.loc[X_test.index, "SiO2"] = 999.0
    X_c_pert.loc[X_test.index, HEAT_TREATMENT_COLS] = 5000.0
    Y_c_pert.loc[X_test.index, TARGET_COLS] = 1 - Y_c_pert.loc[X_test.index, TARGET_COLS]

    X_tr_clean, _, Y_tr_clean, _ = get_canonical_split(X_c, Y_c)
    X_tr_pert, _, Y_tr_pert, _ = get_canonical_split(X_c_pert, Y_c_pert)

    scr_clean = screen_v3_features_joint_cv(
        X_tr_clean, Y_tr_clean, max_features=3, n_estimators=15, random_state=RANDOM_SEED, n_jobs=1
    )
    scr_pert = screen_v3_features_joint_cv(
        X_tr_pert, Y_tr_pert, max_features=3, n_estimators=15, random_state=RANDOM_SEED, n_jobs=1
    )
    assert scr_clean["selected_features"] == scr_pert["selected_features"]

    xgb_clean = build_tree_v3_estimator(
        tree_kind="xgboost",
        fe_mode="wt_norm_31_v3phys",
        selected_phys=scr_clean["selected_features"],
        w_comp=0.40,
        random_state=RANDOM_SEED,
        core_kwargs={"n_estimators": 20, "max_depth": 3},
    ).fit(X_tr_clean, Y_tr_clean)
    xgb_pert = build_tree_v3_estimator(
        tree_kind="xgboost",
        fe_mode="wt_norm_31_v3phys",
        selected_phys=scr_pert["selected_features"],
        w_comp=0.40,
        random_state=RANDOM_SEED,
        core_kwargs={"n_estimators": 20, "max_depth": 3},
    ).fit(X_tr_pert, Y_tr_pert)

    assert np.allclose(xgb_clean.predict_proba(X_gen), xgb_pert.predict_proba(X_gen), atol=1e-12)
    assert np.array_equal(xgb_clean.predict(X_gen), xgb_pert.predict(X_gen))


def test_direction_b_v3_saved_artifacts_and_zero_leakage(datasets) -> None:
    res_csv = OUTPUTS_DIR / "v3_direction_b_results.csv"
    res_json = OUTPUTS_DIR / "v3_direction_b_results.json"
    best_json = OUTPUTS_DIR / "v3_direction_b_best_config.json"
    sel_json = OUTPUTS_DIR / "v3_direction_b_selection_log.json"
    ms_csv = OUTPUTS_DIR / "v3_direction_b_multiseed.csv"

    for p in (res_csv, res_json, best_json, sel_json, ms_csv):
        assert p.is_file(), f"Missing M3 Direction B V3 artifact: {p}"

    # 1. Zero-leakage check on selection_log and best_config
    sel_log = json.loads(sel_json.read_text(encoding="utf-8"))
    best_cfg = json.loads(best_json.read_text(encoding="utf-8"))
    assert not _has_forbidden_keys_recursive(sel_log), "selection_log leaked blind split keys!"
    assert not _has_forbidden_keys_recursive(best_cfg), "best_config leaked blind split keys!"

    # 2. Deep tabular dialectical re-audit check (< 0.8850 -> retired)
    reaudit = {r["model"]: r for r in sel_log["deep_tabular_reaudit"]}
    assert "B3_RealMLP_TD_v3" in reaudit and "B4_TabM_D_v3" in reaudit
    for dname in ("B3_RealMLP_TD_v3", "B4_TabM_D_v3"):
        rec = reaudit[dname]
        assert rec["prune_threshold"] == pytest.approx(0.8850)
        expected_retained = bool(rec["v3_internal_score"] >= 0.8850)
        assert rec["retained"] is expected_retained
        if not expected_retained:
            assert dname in best_cfg["retired_models"]
            assert dname not in best_cfg["active_models"]

    # 3. Results CSV & JSON consistency
    df = pd.read_csv(res_csv, encoding="utf-8")
    all_models = set(best_cfg["active_models"]) | set(best_cfg["retired_models"])
    assert set(df["model"].unique()) == all_models
    assert set(df["split"].unique()) == set(EXPECTED_SPLITS)
    assert len(df) == len(all_models) * len(EXPECTED_SPLITS)
    assert not df[METRIC_COLS + ["internal_score", "cv5_comp", "gcv5_comp", "htm_comp"]].isna().any().any()

    active_rows = df[df["model"].isin(best_cfg["active_models"])][["model", "internal_score"]].drop_duplicates()
    ranked_top = max(active_rows.to_dict("records"), key=lambda r: float(r["internal_score"]))
    assert best_cfg["winning_model"] == ranked_top["model"]
    assert np.isclose(best_cfg["winning_internal_score"], float(ranked_top["internal_score"]), atol=1e-12)

    res_payload = json.loads(res_json.read_text(encoding="utf-8"))
    for m_rec in res_payload["models"]:
        sp = m_rec["splits"]
        exp_int = compute_internal_score(sp["train_cv5"], sp["train_group_cv5"], sp["ht_masked_a354"])
        assert np.isclose(float(m_rec["internal_score"]), exp_int, atol=1e-12)

    # 4. MultiSeed-5 schema for retained active models
    ms_df = pd.read_csv(ms_csv, encoding="utf-8")
    active_set = set(best_cfg["active_models"])
    assert set(ms_df["model"].unique()) == active_set
    assert len(ms_df) == len(active_set) * 2 * (len(MULTI_SEEDS) + 2)
    assert set(ms_df["split"].unique()) == {"test_20pct", "gen_29"}
    assert set(ms_df["seed"].astype(str).unique()) == ({str(s) for s in MULTI_SEEDS} | {"mean", "std"})
    assert not ms_df[METRIC_COLS].isna().any().any()

    # 5. OOF npz integrity & metric match
    Y_train = datasets["Y_train"]
    Y_test = datasets["Y_test"]
    Y_gen = datasets["Y_gen"]
    lookup = {(r["model"], r["split"]): r for _, r in df.iterrows()}

    for model_name in all_models:
        npz_path = OUTPUTS_DIR / f"v3_direction_b_oof_{model_name}.npz"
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

    # 6. Raw CSV immutability
    assert _sha256_upper(DATA_MERGED_PATH) == EXPECTED_SHA256_MERGED
    assert _sha256_upper(DATA_GEN_PATH) == EXPECTED_SHA256_GEN

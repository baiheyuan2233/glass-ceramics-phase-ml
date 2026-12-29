"""Black-box tests for src/features.py, src/metrics.py, and SafeBinaryEstimator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score
from sklearn.multioutput import ClassifierChain, MultiOutputClassifier

from src.config import (
    COMPOSITION_COLS,
    DATASET_A_COUNT,
    HEAT_TREATMENT_COLS,
    MOLAR_MASS,
    RAW_FEATURE_COLS,
)
from src.data_utils import (
    SafeBinaryEstimator,
    load_generalization_dataset,
    load_merged_dataset,
)
from src.features import (
    GlassCeramicFeatureEngineer,
    compute_domain_descriptors,
    compute_mol_pct,
    compute_wt_normalized,
)
from src.metrics import evaluate_multilabel, extract_positive_probs


def _make_empty_raw_df(n_rows: int) -> pd.DataFrame:
    return pd.DataFrame(0.0, index=range(n_rows), columns=RAW_FEATURE_COLS)


def test_wt_normalization_and_mol_pct_real_and_halide_inputs() -> None:
    _, X_c, _ = load_merged_dataset()
    _, X_gen, _ = load_generalization_dataset()

    # Gen-29 row 17 (110 wt% raw) & row 4 (100.11 wt% raw) normalize cleanly to 100.0
    wt_gen = compute_wt_normalized(X_gen)
    assert np.allclose(wt_gen.sum(axis=1).to_numpy(), 100.0, atol=1e-9)
    assert np.isclose(float(wt_gen.iloc[17].sum()), 100.0, atol=1e-9)
    assert np.isclose(float(wt_gen.iloc[4].sum()), 100.0, atol=1e-9)

    wt_c = compute_wt_normalized(X_c)
    assert np.allclose(wt_c.sum(axis=1).to_numpy(), 100.0, atol=1e-9)

    # mol% sums to 100% including Cl-bearing rows in Dataset C
    mol_c = compute_mol_pct(X_c)
    assert np.allclose(mol_c.sum(axis=1).to_numpy(), 100.0, atol=1e-9)
    cl_rows = X_c["Cl"] > 0.0
    assert int(cl_rows.sum()) == 11
    assert np.allclose(mol_c.loc[cl_rows].sum(axis=1).to_numpy(), 100.0, atol=1e-9)
    assert bool((mol_c.loc[cl_rows, "Cl"] > 0.0).all())

    mol_gen = compute_mol_pct(X_gen)
    assert np.allclose(mol_gen.sum(axis=1).to_numpy(), 100.0, atol=1e-9)

    # Synthetic halide-bearing sample (Cl + F + oxides)
    syn = _make_empty_raw_df(2)
    syn.loc[0, ["SiO2", "Al2O3", "Li2O", "Cl", "F"]] = [60.0, 20.0, 10.0, 6.0, 4.0]
    # Pure ideal beta-spodumene (1 Li2O : 1 Al2O3 : 4 SiO2)
    m_li = MOLAR_MASS["Li2O"]
    m_al = MOLAR_MASS["Al2O3"]
    m_si = 4.0 * MOLAR_MASS["SiO2"]
    tot_m = m_li + m_al + m_si
    syn.loc[1, ["Li2O", "Al2O3", "SiO2"]] = [
        100.0 * m_li / tot_m,
        100.0 * m_al / tot_m,
        100.0 * m_si / tot_m,
    ]
    mol_syn = compute_mol_pct(syn)
    assert np.allclose(mol_syn.sum(axis=1).to_numpy(), 100.0, atol=1e-9)
    assert np.isclose(float(mol_syn.loc[1, "Li2O"]), 100.0 / 6.0, atol=1e-6)
    assert np.isclose(float(mol_syn.loc[1, "Al2O3"]), 100.0 / 6.0, atol=1e-6)
    assert np.isclose(float(mol_syn.loc[1, "SiO2"]), 400.0 / 6.0, atol=1e-6)

    dom_syn = compute_domain_descriptors(syn)
    assert np.isclose(float(dom_syn.loc[1, "stoich_dist_beta_spodumene"]), 0.0, atol=1e-7)
    assert float(dom_syn.loc[0, "halide_mol_pct"]) > 0.0


def test_domain_descriptors_edge_cases_srtio3_and_regime_flags() -> None:
    _, X_c, _ = load_merged_dataset()
    _, X_gen, _ = load_generalization_dataset()

    dom_c = compute_domain_descriptors(X_c)
    dom_gen = compute_domain_descriptors(X_gen)

    # Zero NaNs or Infs on real datasets (incl. Li2O=0, Al2O3=0, Cl-bearing, HT=0)
    assert np.isfinite(dom_c.to_numpy()).all()
    assert np.isfinite(dom_gen.to_numpy()).all()

    # Flag accuracy: Dataset A vs Dataset B vs Gen-29
    assert bool((dom_c.iloc[:DATASET_A_COUNT]["is_ht_missing"] == 0.0).all())
    assert bool((dom_c.iloc[:DATASET_A_COUNT]["is_ternary_phase_diagram"] == 0.0).all())
    assert bool((dom_c.iloc[DATASET_A_COUNT:]["is_ht_missing"] == 1.0).all())
    assert bool((dom_c.iloc[DATASET_A_COUNT:]["is_ternary_phase_diagram"] == 1.0).all())

    ht_zero_idx = [14, 15, 16, 27, 28]
    expected_ht_missing = np.zeros(len(X_gen), dtype=float)
    expected_ht_missing[ht_zero_idx] = 1.0
    assert np.array_equal(dom_gen["is_ht_missing"].to_numpy(), expected_ht_missing)
    # Gen-29 HT=0 rows are multi-component glasses, NOT ternary phase diagrams
    assert bool((dom_gen["is_ternary_phase_diagram"] == 0.0).all())

    # Physical bounds across Dataset C and Gen-29
    for dom in (dom_c, dom_gen):
        assert bool((dom["nbo_t"] >= 0.0).all())
        assert bool((dom["optical_basicity"] >= 0.35).all())
        assert bool((dom["optical_basicity"] <= 1.45).all())
        assert bool((dom["mean_cation_field_strength"] > 0.0).all())
        assert bool((dom["shannon_entropy"] >= 0.0).all())
        assert bool((dom["las_ternary_mol_frac"] >= 0.0).all())
        assert bool((dom["las_ternary_mol_frac"] <= 1.000001).all())
        for col in dom.columns:
            if col.startswith("stoich_dist_"):
                assert bool((dom[col] >= 0.0).all())

    # Synthetic extreme edge cases including SrTiO3-like Li2O=0, Al2O3=0 glass-ceramic
    edge = _make_empty_raw_df(5)
    # Row 0: SrTiO3-based high-dispersion glass-ceramic (Li2O=0, Al2O3=0)
    edge.loc[0, ["SrO", "TiO2", "SiO2", "B2O3", "La2O3"]] = [32.0, 28.0, 25.0, 10.0, 5.0]
    edge.loc[0, HEAT_TREATMENT_COLS] = [680.0, 2.0, 920.0, 3.0]
    # Row 1: Li2O=0, T_nucleation=0, T_crystal>0, Cl>0
    edge.loc[1, ["SiO2", "Al2O3", "MgO", "Cl"]] = [65.0, 20.0, 13.0, 2.0]
    edge.loc[1, HEAT_TREATMENT_COLS] = [0.0, 0.0, 850.0, 2.0]
    # Row 2: Al2O3=0, T_nucleation=0, T_crystal=0, non-LAS>0
    edge.loc[2, ["SiO2", "Li2O", "ZrO2"]] = [70.0, 25.0, 5.0]
    # Row 3: Pure ternary LAS with HT=0 (phase diagram style)
    edge.loc[3, ["SiO2", "Al2O3", "Li2O"]] = [65.0, 22.0, 13.0]
    # Row 4: Completely zero composition & zero HT (degenerate guard)
    dom_edge = compute_domain_descriptors(edge)
    assert np.isfinite(dom_edge.to_numpy()).all()
    assert float(dom_edge.loc[0, "ratio_Li2O_Al2O3_mol"]) == 0.0
    assert float(dom_edge.loc[0, "ratio_AlSi_Li2O_mol"]) == 0.0
    assert float(dom_edge.loc[0, "las_ternary_mol_frac"]) > 0.0
    assert float(dom_edge.loc[0, "stoich_dist_beta_spodumene"]) >= 0.0
    assert float(dom_edge.loc[1, "T_crystal_ratio"]) == 0.0
    assert float(dom_edge.loc[2, "is_ht_missing"]) == 1.0
    assert float(dom_edge.loc[2, "is_ternary_phase_diagram"]) == 0.0
    assert float(dom_edge.loc[3, "is_ht_missing"]) == 1.0
    assert float(dom_edge.loc[3, "is_ternary_phase_diagram"]) == 1.0


@pytest.mark.parametrize(
    "mode,expected_cols",
    [
        ("raw33", 33),
        ("active31", 31),
        ("wt_norm_31", 31),
        ("mol_pct_31", 31),
        ("domain_only", 27),
        ("wt_plus_domain", 58),
        ("mol_plus_domain", 58),
        ("combined", 85),
    ],
)
def test_feature_engineer_modes_and_determinism(mode: str, expected_cols: int) -> None:
    _, X_gen, _ = load_generalization_dataset()

    fe1 = GlassCeramicFeatureEngineer(feature_set=mode)  # type: ignore[arg-type]
    fe2 = GlassCeramicFeatureEngineer(feature_set=mode)  # type: ignore[arg-type]

    out1 = fe1.fit_transform(X_gen)
    out2 = fe2.fit_transform(X_gen.iloc[::-1]).loc[X_gen.index]
    out_np = fe1.transform(X_gen.to_numpy())

    assert out1.shape == (len(X_gen), expected_cols)
    assert len(fe1.get_feature_names_out()) == expected_cols
    assert np.isfinite(out1.to_numpy()).all()
    assert np.allclose(out1.to_numpy(), out2.to_numpy(), atol=1e-12)
    assert np.allclose(out1.to_numpy(), out_np.to_numpy(), atol=1e-12)


def test_evaluate_multilabel_exact_math_and_zero_support() -> None:
    target_names = ["L0", "L1", "L2", "L3"]
    # L3 has 0 support in y_true (simulating Gen-29 inactive labels)
    y_true = np.array(
        [
            [1, 0, 1, 0],
            [1, 1, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=int,
    )
    y_pred = np.array(
        [
            [1, 0, 0, 0],  # missed L2
            [1, 1, 0, 0],  # exact match
            [0, 1, 0, 1],  # false positive on zero-support L3
            [0, 0, 0, 0],  # exact match on 0-label sample
        ],
        dtype=int,
    )
    y_prob = np.array(
        [
            [0.90, 0.10, 0.40, 0.05],
            [0.80, 0.85, 0.10, 0.05],
            [0.20, 0.70, 0.20, 0.60],
            [0.10, 0.20, 0.10, 0.10],
        ],
        dtype=float,
    )

    m = evaluate_multilabel(y_true, y_pred, Y_prob=y_prob, target_names=target_names)

    assert m["n_samples"] == 4
    assert np.isclose(m["subset_accuracy"], 2.0 / 4.0)
    assert np.isclose(m["hamming_loss"], 2.0 / 16.0)
    assert np.isclose(m["micro_f1"], f1_score(y_true, y_pred, average="micro", zero_division=0))
    assert np.isclose(m["macro_f1"], f1_score(y_true, y_pred, average="macro", zero_division=0))
    assert np.isclose(m["samples_f1"], f1_score(y_true, y_pred, average="samples", zero_division=0))
    assert np.isclose(m["weighted_f1"], f1_score(y_true, y_pred, average="weighted", zero_division=0))

    # L0: F1=1.0, L1: F1=1.0, L2: F1=0.0, L3: 0-support (excluded from present)
    assert np.isclose(m["per_class_f1"]["L0"], 1.0)
    assert np.isclose(m["per_class_f1"]["L1"], 1.0)
    assert np.isclose(m["per_class_f1"]["L2"], 0.0)
    assert np.isclose(m["per_class_f1"]["L3"], 0.0)
    assert np.isclose(m["macro_f1_present"], (1.0 + 1.0 + 0.0) / 3.0)
    assert np.isclose(m["macro_f1"], (1.0 + 1.0 + 0.0 + 0.0) / 4.0)

    # PR-AUC checks including 0-support L3 exclusion in macro_pr_auc_present
    ap0 = float(average_precision_score(y_true[:, 0], y_prob[:, 0]))
    ap1 = float(average_precision_score(y_true[:, 1], y_prob[:, 1]))
    ap2 = float(average_precision_score(y_true[:, 2], y_prob[:, 2]))
    assert np.isclose(m["micro_pr_auc"], float(average_precision_score(y_true.ravel(), y_prob.ravel())))
    assert np.isclose(m["macro_pr_auc_present"], (ap0 + ap1 + ap2) / 3.0)
    assert np.isclose(m["macro_pr_auc"], (ap0 + ap1 + ap2 + 0.0) / 4.0)
    assert m["per_class_pr_auc"]["L3"] == 0.0

    # Without Y_prob
    m_no_prob = evaluate_multilabel(y_true, y_pred, Y_prob=None, target_names=target_names)
    assert m_no_prob["micro_pr_auc"] is None
    assert m_no_prob["macro_pr_auc"] is None
    assert m_no_prob["macro_pr_auc_present"] is None
    assert m_no_prob["per_class_pr_auc"] is None


def test_safe_binary_estimator_and_extract_positive_probs() -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(24, 6))
    y_all0 = np.zeros(24, dtype=int)
    y_all1 = np.ones(24, dtype=int)
    y_mixed = np.array([0, 1] * 12, dtype=int)

    # All-0 fold safety
    est0 = SafeBinaryEstimator(RandomForestClassifier(n_estimators=10, random_state=42))
    est0.fit(X, y_all0)
    assert list(est0.classes_) == [0, 1]
    assert np.array_equal(est0.predict(X[:5]), np.zeros(5, dtype=int))
    p0 = est0.predict_proba(X[:5])
    assert p0.shape == (5, 2)
    assert np.allclose(p0, np.tile([1.0, 0.0], (5, 1)))

    # All-1 fold safety
    est1 = SafeBinaryEstimator(RandomForestClassifier(n_estimators=10, random_state=42))
    est1.fit(X, y_all1)
    assert list(est1.classes_) == [0, 1]
    assert np.array_equal(est1.predict(X[:5]), np.ones(5, dtype=int))
    p1 = est1.predict_proba(X[:5])
    assert p1.shape == (5, 2)
    assert np.allclose(p1, np.tile([0.0, 1.0], (5, 1)))

    # Mixed fold delegation
    est_m = SafeBinaryEstimator(RandomForestClassifier(n_estimators=10, random_state=42))
    est_m.fit(X, y_mixed)
    pm = est_m.predict_proba(X[:5])
    assert pm.shape == (5, 2)
    assert np.allclose(pm.sum(axis=1), 1.0)

    # Inside MultiOutputClassifier and ClassifierChain with constant columns
    Y = np.column_stack([y_all0, y_mixed, y_all1])
    moc = MultiOutputClassifier(
        SafeBinaryEstimator(RandomForestClassifier(n_estimators=10, random_state=42))
    )
    moc.fit(X, Y)
    probs_moc = extract_positive_probs(moc, X[:6])
    assert probs_moc.shape == (6, 3)
    assert np.allclose(probs_moc[:, 0], 0.0)
    assert np.allclose(probs_moc[:, 2], 1.0)

    cc = ClassifierChain(
        SafeBinaryEstimator(RandomForestClassifier(n_estimators=10, random_state=42)),
        order="random",
        random_state=42,
    )
    cc.fit(X, Y)
    probs_cc = extract_positive_probs(cc, X[:6])
    assert probs_cc.shape == (6, 3)
    assert np.allclose(probs_cc[:, 0], 0.0)
    assert np.allclose(probs_cc[:, 2], 1.0)

    # Raw MultiOutputClassifier with DummyClassifier producing (n, 1) single-class array
    raw_moc = MultiOutputClassifier(DummyClassifier(strategy="constant", constant=0))
    raw_moc.fit(X, np.column_stack([y_all0, y_all0]))
    probs_raw = extract_positive_probs(raw_moc, X[:4])
    assert probs_raw.shape == (4, 2)
    assert np.allclose(probs_raw, 0.0)

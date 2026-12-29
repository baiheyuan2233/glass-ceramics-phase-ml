"""Black-box acceptance tests for Milestone M1: validation, controls, and v2 features."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from src.config import (
    COMPOSITION_COLS,
    DATA_GEN_PATH,
    DATA_MERGED_PATH,
    DATASET_A_COUNT,
    DATASET_B_COUNT,
    DOCS_DIR,
    HEAT_TREATMENT_COLS,
    RAW_FEATURE_COLS,
    TARGET_COLS,
)
from src.data_controls import (
    CONTROL_MODES,
    build_all_control_datasets,
    build_control_dataset,
    find_contradictory_pairs,
)
from src.data_utils import (
    get_canonical_split,
    get_composition_groups,
    load_generalization_dataset,
    load_merged_dataset,
)
from src.features import ACTIVE_COMP_COLS, compute_domain_descriptors
from src.features_v2 import (
    MAX_MINPHYS_FEATURES,
    MINPHYS_CANDIDATE_POOL,
    NON_LAS_COLS,
    GlassCeramicFeatureEngineerV2,
    compute_inverse_composition_weights,
    compute_regime_flags,
)
from src.validation import (
    compute_internal_score,
    evaluate_3way_internal_cv,
    get_multicomponent_mask,
    get_train_cv5_splits,
    get_train_groupcv5_splits,
    mask_multicomponent_ht,
)

EXPECTED_SHA256_MERGED = "367330E8C866C6D55A1C83EEE8D594BE0E2B4290C517EA76B502334B72EA98ED"
EXPECTED_SHA256_GEN = "7193CC5EFB2BB5EC6518E39D73C7FA86DFD3B1B9BF4B042CA09CA362FCCC7013"
EXPECTED_CONFLICT_PAIRS = [
    [27, 41],
    [29, 44],
    [31, 32],
    [33, 34],
    [35, 36],
    [37, 38],
    [39, 40],
    [345, 346],
]


def _sha256_upper(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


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


def test_raw_data_immutability_sha256_matches_docs() -> None:
    actual_merged = _sha256_upper(DATA_MERGED_PATH)
    actual_gen = _sha256_upper(DATA_GEN_PATH)
    assert actual_merged == EXPECTED_SHA256_MERGED
    assert actual_gen == EXPECTED_SHA256_GEN

    doc_text = (DOCS_DIR / "01_data_and_baseline_summary.md").read_text(encoding="utf-8")
    hashes = re.findall(r"\*\*SHA256\*\*：`([0-9A-Fa-f]{64})`", doc_text)
    assert len(hashes) >= 2
    assert hashes[0].upper() == actual_merged
    assert hashes[1].upper() == actual_gen


@pytest.mark.parametrize("mode", ["wt_norm_31", "wt_norm_31_regime", "wt_norm_31_minphys"])
def test_in_pipeline_wt_normalization_v2(datasets, mode: str) -> None:
    X_c = datasets["X_c"]
    X_gen = datasets["X_gen"]
    X_train = datasets["X_train"]
    Y_train = datasets["Y_train"]

    # Raw Gen-29 anomalies remain unaltered on disk / in raw X_gen
    raw_sums = X_gen[COMPOSITION_COLS].sum(axis=1)
    assert np.isclose(float(raw_sums.iloc[4]), 100.11, atol=0.02)
    assert np.isclose(float(raw_sums.iloc[17]), 110.00, atol=0.02)

    fe = GlassCeramicFeatureEngineerV2(
        feature_set=mode,  # type: ignore[arg-type]
        screening_n_estimators=25,
    )
    X_tr_out = fe.fit_transform(X_train, Y_train)
    X_gen_out = fe.transform(X_gen)
    X_c_out = fe.transform(X_c)
    X_gen_np_out = fe.transform(X_gen.to_numpy())

    assert len(fe.get_feature_names_out()) == X_tr_out.shape[1]
    assert list(X_gen_out.columns) == list(X_tr_out.columns)
    assert np.isfinite(X_gen_out.to_numpy()).all()
    assert np.allclose(X_gen_out.to_numpy(), X_gen_np_out.to_numpy(), atol=1e-12)

    # All 27 active composition columns must sum to 100.0 (incl. Gen-29 rows 4 & 17)
    gen_active_sums = X_gen_out[ACTIVE_COMP_COLS].sum(axis=1).to_numpy()
    c_active_sums = X_c_out[ACTIVE_COMP_COLS].sum(axis=1).to_numpy()
    assert np.isclose(float(gen_active_sums[4]), 100.0, atol=1e-5)
    assert np.isclose(float(gen_active_sums[17]), 100.0, atol=1e-5)
    assert np.allclose(gen_active_sums, 100.0, atol=1e-5)
    assert np.allclose(c_active_sums, 100.0, atol=1e-5)

    if mode == "wt_norm_31":
        assert X_gen_out.shape == (29, 31)
    elif mode == "wt_norm_31_regime":
        assert X_gen_out.shape == (29, 33)
    else:
        assert 33 <= X_gen_out.shape[1] <= 33 + MAX_MINPHYS_FEATURES

    # Raw files on disk remain completely untouched
    assert _sha256_upper(DATA_MERGED_PATH) == EXPECTED_SHA256_MERGED
    assert _sha256_upper(DATA_GEN_PATH) == EXPECTED_SHA256_GEN


def test_ht_zero_two_regime_routing_purely_from_X(datasets) -> None:
    X_c = datasets["X_c"]
    X_gen = datasets["X_gen"]

    flags_c = compute_regime_flags(X_c)
    assert list(flags_c.columns) == ["is_ht_missing", "is_ternary_phase_diagram"]

    # Dataset A (0..448): Regime A1 (0.0, 0.0)
    assert bool((flags_c.iloc[:DATASET_A_COUNT]["is_ht_missing"] == 0.0).all())
    assert bool((flags_c.iloc[:DATASET_A_COUNT]["is_ternary_phase_diagram"] == 0.0).all())

    # Dataset B (449..750): Regime B (1.0, 1.0)
    assert DATASET_A_COUNT + DATASET_B_COUNT == len(X_c)
    assert bool((flags_c.iloc[DATASET_A_COUNT:]["is_ht_missing"] == 1.0).all())
    assert bool((flags_c.iloc[DATASET_A_COUNT:]["is_ternary_phase_diagram"] == 1.0).all())

    # Gen-29: rows [14, 15, 16, 27, 28] are multi-component HT=0 (Regime A0: 1.0, 0.0)
    # NEVER routed to Regime B!
    flags_gen = compute_regime_flags(X_gen)
    gen_ht0_idx = [14, 15, 16, 27, 28]
    expected_ht_missing = np.zeros(len(X_gen), dtype=float)
    expected_ht_missing[gen_ht0_idx] = 1.0
    assert np.array_equal(flags_gen["is_ht_missing"].to_numpy(), expected_ht_missing)
    assert bool((flags_gen["is_ternary_phase_diagram"] == 0.0).all())
    for idx in gen_ht0_idx:
        assert float(flags_gen.iloc[idx]["is_ht_missing"]) == 1.0
        assert float(flags_gen.iloc[idx]["is_ternary_phase_diagram"]) == 0.0

    # Shuffling row order & stripping original indices must yield identical flags
    combined = pd.concat([X_c, X_gen], axis=0, ignore_index=True)
    expected_combined = pd.concat([flags_c, flags_gen], axis=0, ignore_index=True)

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(combined))
    shuffled_df = combined.iloc[perm].reset_index(drop=True)
    flags_shuf_df = compute_regime_flags(shuffled_df)
    flags_shuf_np = compute_regime_flags(shuffled_df.to_numpy())

    inv_perm = np.argsort(perm)
    assert np.array_equal(flags_shuf_df.to_numpy()[inv_perm], expected_combined.to_numpy())
    assert np.array_equal(flags_shuf_np.to_numpy()[inv_perm], expected_combined.to_numpy())


def test_leak_free_3way_cv_splits_and_ht_masking(datasets) -> None:
    X_train = datasets["X_train"]
    Y_train = datasets["Y_train"]
    X_test = datasets["X_test"]
    test_orig_idx = set(X_test.index.tolist())
    train_orig_idx = set(X_train.index.tolist())

    # 1. Train-CV-5: covers all 600 indices disjointly, zero overlap with Test-151
    cv5_splits = get_train_cv5_splits(X_train, Y_train)
    assert len(cv5_splits) == 5
    seen_val_cv5: list[int] = []
    for tr_idx, va_idx in cv5_splits:
        assert set(tr_idx).isdisjoint(set(va_idx))
        assert set(tr_idx) | set(va_idx) == set(range(len(X_train)))
        val_orig = set(X_train.iloc[va_idx].index.tolist())
        assert val_orig.isdisjoint(test_orig_idx)
        seen_val_cv5.extend(va_idx.tolist())
    assert len(seen_val_cv5) == 600
    assert set(seen_val_cv5) == set(range(600))
    assert set(X_train.iloc[seen_val_cv5].index.tolist()) == train_orig_idx

    # 2. Train-GroupCV-5: zero composition-group overlap, >=1 positive per label in all 5 train folds
    gcv5_splits = get_train_groupcv5_splits(X_train, Y_train, decimals=2)
    assert len(gcv5_splits) == 5
    groups = get_composition_groups(X_train, decimals=2)
    seen_val_gcv5: list[int] = []
    for tr_idx, va_idx in gcv5_splits:
        assert set(tr_idx).isdisjoint(set(va_idx))
        assert set(tr_idx) | set(va_idx) == set(range(len(X_train)))
        assert set(groups[tr_idx]).isdisjoint(set(groups[va_idx]))
        pos_counts = Y_train.iloc[tr_idx].sum(axis=0)
        assert bool((pos_counts >= 1).all()), f"Missing label positive in fold: {pos_counts}"
        seen_val_gcv5.extend(va_idx.tolist())
    assert len(seen_val_gcv5) == 600
    assert set(seen_val_gcv5) == set(range(600))

    # 3. HT-Masked-CV: zeroes HT cols ONLY on multi-component rows, independent of row index
    X_c = datasets["X_c"]
    mc_mask_c = get_multicomponent_mask(X_c)
    assert int(mc_mask_c.sum()) == DATASET_A_COUNT
    assert bool(mc_mask_c[:DATASET_A_COUNT].all())
    assert not bool(mc_mask_c[DATASET_A_COUNT:].any())

    X_c_before = X_c.copy()
    X_c_masked = mask_multicomponent_ht(X_c)
    assert X_c.equals(X_c_before)  # does not mutate input
    assert bool((X_c_masked.iloc[:DATASET_A_COUNT][HEAT_TREATMENT_COLS] == 0.0).all().all())
    assert X_c_masked.iloc[DATASET_A_COUNT:].equals(X_c.iloc[DATASET_A_COUNT:])
    assert X_c_masked[COMPOSITION_COLS].equals(X_c[COMPOSITION_COLS])

    # Check index-independence via shuffled DataFrame and numpy array
    rng = np.random.default_rng(123)
    perm = rng.permutation(len(X_c))
    X_shuf = X_c.iloc[perm].copy()
    X_shuf.index = np.arange(1000, 1000 + len(X_shuf))
    masked_shuf = mask_multicomponent_ht(X_shuf)
    masked_shuf_np = mask_multicomponent_ht(X_shuf.to_numpy())
    inv_perm = np.argsort(perm)
    assert np.allclose(masked_shuf.to_numpy()[inv_perm], X_c_masked.to_numpy(), atol=1e-12)
    assert np.allclose(masked_shuf_np[inv_perm], X_c_masked.to_numpy(), atol=1e-12)

    # Regime flags on HT-masked Train-600: 354 A0 rows (1, 0) + 246 B rows (1, 1)
    X_tr_masked = mask_multicomponent_ht(X_train)
    tr_mc_mask = get_multicomponent_mask(X_train)
    assert int(tr_mc_mask.sum()) == 354
    tr_masked_flags = compute_regime_flags(X_tr_masked)
    assert bool((tr_masked_flags["is_ht_missing"] == 1.0).all())
    assert bool((tr_masked_flags.loc[tr_mc_mask, "is_ternary_phase_diagram"] == 0.0).all())
    assert bool((tr_masked_flags.loc[~tr_mc_mask, "is_ternary_phase_diagram"] == 1.0).all())


def test_minphys_screening_determinism_and_zero_test_leakage(datasets) -> None:
    X_c = datasets["X_c"]
    Y_c = datasets["Y_c"]
    X_train = datasets["X_train"]
    Y_train = datasets["Y_train"]
    X_test = datasets["X_test"]
    X_gen = datasets["X_gen"]

    # 1. Canonical default screening on Train-600 produces <= 8 orthogonal features
    fe_default = GlassCeramicFeatureEngineerV2(feature_set="wt_norm_31_minphys")
    fe_default.fit(X_train, Y_train)
    selected = fe_default.selected_phys_features_
    assert len(selected) <= MAX_MINPHYS_FEATURES
    assert set(selected).issubset(set(MINPHYS_CANDIDATE_POOL))
    if len(selected) >= 2:
        corr = compute_domain_descriptors(X_train)[selected].corr().abs()
        np.fill_diagonal(corr.values, 0.0)
        assert float(corr.to_numpy().max()) < 0.85

    # 2. Determinism and zero test leakage: perturb Test-151 severely and re-split
    X_c_perturbed = X_c.copy()
    Y_c_perturbed = Y_c.copy()
    X_c_perturbed.loc[X_test.index, COMPOSITION_COLS] = 0.0
    X_c_perturbed.loc[X_test.index, "SiO2"] = 999.0
    X_c_perturbed.loc[X_test.index, HEAT_TREATMENT_COLS] = 5000.0
    Y_c_perturbed.loc[X_test.index, TARGET_COLS] = 1 - Y_c_perturbed.loc[X_test.index, TARGET_COLS]

    X_tr_clean, _, Y_tr_clean, _ = get_canonical_split(X_c, Y_c)
    X_tr_pert, _, Y_tr_pert, _ = get_canonical_split(X_c_perturbed, Y_c_perturbed)

    fe_a = GlassCeramicFeatureEngineerV2(
        feature_set="wt_norm_31_minphys", screening_n_estimators=25, random_state=42
    ).fit(X_tr_clean, Y_tr_clean)
    fe_b = GlassCeramicFeatureEngineerV2(
        feature_set="wt_norm_31_minphys", screening_n_estimators=25, random_state=42
    ).fit(X_tr_pert, Y_tr_pert)

    assert fe_a.selected_phys_features_ == fe_b.selected_phys_features_
    assert list(fe_a.get_feature_names_out()) == list(fe_b.get_feature_names_out())
    assert np.allclose(fe_a.transform(X_train).to_numpy(), fe_b.transform(X_train).to_numpy(), atol=1e-12)
    assert np.allclose(fe_a.transform(X_gen).to_numpy(), fe_b.transform(X_gen).to_numpy(), atol=1e-12)

    # 3. 3-way internal CV helper consistency & zero test leakage
    rf_factory = lambda: RandomForestClassifier(n_estimators=20, random_state=42, n_jobs=1)
    fe_fast = GlassCeramicFeatureEngineerV2(
        feature_set="wt_norm_31_minphys",
        selected_phys_features=fe_a.selected_phys_features_,
    )
    res_clean = evaluate_3way_internal_cv(rf_factory, X_tr_clean, Y_tr_clean, feature_engineer=fe_fast)
    res_pert = evaluate_3way_internal_cv(rf_factory, X_tr_pert, Y_tr_pert, feature_engineer=fe_fast)

    assert int(res_clean["multicomponent_mask"].sum()) == 354
    assert np.allclose(res_clean["oof_prob_cv5"], res_pert["oof_prob_cv5"], atol=1e-12)
    assert np.allclose(res_clean["oof_prob_group_cv5"], res_pert["oof_prob_group_cv5"], atol=1e-12)
    assert np.allclose(res_clean["oof_prob_ht_masked"], res_pert["oof_prob_ht_masked"], atol=1e-12)
    expected_score = compute_internal_score(
        res_clean["cv5"], res_clean["group_cv5"], res_clean["ht_masked_a"]
    )
    assert np.isclose(res_clean["internal_score"], expected_score, atol=1e-12)

    # Inverse-composition weights normalize cleanly to mean 1.0
    w = compute_inverse_composition_weights(X_train, alpha=0.5)
    assert w.shape == (len(X_train),)
    assert bool((w > 0.0).all())
    assert np.isclose(float(np.mean(w)), 1.0, atol=1e-12)


def test_in_memory_conflicting_label_diagnostic_controls(datasets) -> None:
    X_c = datasets["X_c"]
    Y_c = datasets["Y_c"]

    # 1. Exact 8 pairs (16 rows) detected in data_merged.csv
    pairs = find_contradictory_pairs(X_c, Y_c)
    assert len(pairs) == 8
    assert [p["indices"] for p in pairs] == EXPECTED_CONFLICT_PAIRS

    in_train_pairs = [p for p in pairs if p["wholly_in_train"]]
    spanning_pairs = [p for p in pairs if p["spans_train_test"]]
    assert len(in_train_pairs) == 5
    assert len(spanning_pairs) == 3
    assert [p["indices"] for p in spanning_pairs] == [[31, 32], [33, 34], [39, 40]]

    for p in pairs:
        i0, i1 = p["indices"]
        assert np.allclose(X_c.loc[i0].to_numpy(), X_c.loc[i1].to_numpy(), atol=1e-6)
        assert not np.array_equal(Y_c.loc[i0].to_numpy(), Y_c.loc[i1].to_numpy())
        expected_or = np.maximum(Y_c.loc[i0].to_numpy(), Y_c.loc[i1].to_numpy())
        assert p["reconciled_vector"] == expected_or.tolist()

    # 2. Build all 4 in-memory controls
    controls = build_all_control_datasets(X_c, Y_c)
    assert set(controls.keys()) == set(CONTROL_MODES)

    untouched = controls["untouched"]
    assert len(untouched["X_full"]) == 751
    assert len(untouched["X_train"]) == 600
    assert len(untouched["X_test"]) == 151

    # train_only_reconcile: 595 train rows, Test-151 identical to untouched
    ctrl_a = controls["train_only_reconcile"]
    assert len(ctrl_a["X_train"]) == 595
    assert len(ctrl_a["Y_train"]) == 595
    assert len(ctrl_a["X_full"]) == 746
    assert len(ctrl_a["X_test"]) == 151
    assert ctrl_a["metadata"]["n_pairs_reconciled"] == 5
    assert ctrl_a["metadata"]["untouched_test_preserved"] is True
    pd.testing.assert_frame_equal(ctrl_a["X_test"], untouched["X_test"])
    pd.testing.assert_frame_equal(ctrl_a["Y_test"], untouched["Y_test"])
    for p in in_train_pairs:
        keep_idx, drop_idx = p["indices"]
        assert keep_idx in ctrl_a["Y_train"].index
        assert drop_idx not in ctrl_a["Y_train"].index
        assert ctrl_a["Y_train"].loc[keep_idx].tolist() == p["reconciled_vector"]

    # full_reconcile_dedup: 743 rows, 0 remaining contradictory pairs
    ctrl_b = controls["full_reconcile_dedup"]
    assert len(ctrl_b["X_full"]) == 743
    assert len(ctrl_b["Y_full"]) == 743
    assert len(ctrl_b["X_train"]) + len(ctrl_b["X_test"]) == 743
    assert find_contradictory_pairs(ctrl_b["X_full"], ctrl_b["Y_full"]) == []

    # full_drop_conflicts: 735 rows, 0 remaining contradictory pairs
    ctrl_c = controls["full_drop_conflicts"]
    assert len(ctrl_c["X_full"]) == 735
    assert len(ctrl_c["Y_full"]) == 735
    assert len(ctrl_c["X_train"]) + len(ctrl_c["X_test"]) == 735
    assert find_contradictory_pairs(ctrl_c["X_full"], ctrl_c["Y_full"]) == []
    dropped_set = {idx for pair in EXPECTED_CONFLICT_PAIRS for idx in pair}
    assert dropped_set.isdisjoint(set(ctrl_c["X_full"].index.tolist()))

    # Direct build_control_dataset call matches build_all_control_datasets
    direct_a = build_control_dataset("train_only_reconcile")
    pd.testing.assert_frame_equal(direct_a["X_train"], ctrl_a["X_train"])
    pd.testing.assert_frame_equal(direct_a["Y_train"], ctrl_a["Y_train"])

    # Strictly in-memory: raw CSVs on disk remain untouched
    assert _sha256_upper(DATA_MERGED_PATH) == EXPECTED_SHA256_MERGED
    assert _sha256_upper(DATA_GEN_PATH) == EXPECTED_SHA256_GEN

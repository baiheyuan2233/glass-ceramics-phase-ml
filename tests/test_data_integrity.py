"""Data integrity, regime breakdown, and split-disjointness tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    COMPOSITION_COLS,
    DATA_GEN_PATH,
    DATA_MERGED_PATH,
    DATA_RAW_DIR,
    DATASET_A_COUNT,
    DATASET_B_COUNT,
    HEAT_TREATMENT_COLS,
    RAW_FEATURE_COLS,
    TARGET_COLS,
    ZERO_VARIANCE_COLS,
)
from src.data_utils import (
    get_canonical_split,
    get_composition_groups,
    get_dataset_ab_indicator,
    load_generalization_dataset,
    load_merged_dataset,
)


def test_raw_files_exist_and_shapes() -> None:
    assert DATA_MERGED_PATH.is_file(), f"Missing {DATA_MERGED_PATH}"
    assert DATA_GEN_PATH.is_file(), f"Missing {DATA_GEN_PATH}"
    assert (DATA_RAW_DIR / "README_data.md").is_file()

    raw_c = pd.read_csv(DATA_MERGED_PATH, encoding="utf-8")
    assert raw_c.shape == (751, 46)
    assert int(raw_c.isna().sum().sum()) == 0
    assert len(raw_c.drop_duplicates()) == 751
    assert list(raw_c.columns) == RAW_FEATURE_COLS + TARGET_COLS

    raw_gen = pd.read_csv(DATA_GEN_PATH, encoding="utf-8", encoding_errors="replace")
    assert raw_gen.shape == (29, 47)
    assert int(raw_gen.isna().sum().sum()) == 0
    assert list(raw_gen.columns[:46]) == list(raw_c.columns)
    assert raw_gen.columns[46] == "reference"


def test_data_loaders_and_binary_targets() -> None:
    df_c, X_c, Y_c = load_merged_dataset()
    assert len(df_c) == 751
    assert X_c.shape == (751, 33)
    assert Y_c.shape == (751, 13)
    assert list(X_c.columns) == RAW_FEATURE_COLS
    assert list(Y_c.columns) == TARGET_COLS
    assert set(np.unique(Y_c.to_numpy())).issubset({0, 1})

    df_gen, X_gen, Y_gen = load_generalization_dataset()
    assert len(df_gen) == 29
    assert X_gen.shape == (29, 33)
    assert Y_gen.shape == (29, 13)
    assert list(X_gen.columns) == RAW_FEATURE_COLS
    assert list(Y_gen.columns) == TARGET_COLS
    assert set(np.unique(Y_gen.to_numpy())).issubset({0, 1})


def test_composition_sum_bounds_and_zero_variance_cols() -> None:
    _, X_c, _ = load_merged_dataset()
    _, X_gen, _ = load_generalization_dataset()

    comp_sum_c = X_c[COMPOSITION_COLS].sum(axis=1)
    assert float(comp_sum_c.min()) >= 99.9
    assert float(comp_sum_c.max()) <= 100.01

    comp_sum_gen = X_gen[COMPOSITION_COLS].sum(axis=1)
    assert float(comp_sum_gen.min()) >= 99.9
    assert float(comp_sum_gen.max()) <= 110.1
    # Verify known Gen-29 normalization anomalies remain raw in X_gen
    assert np.isclose(float(comp_sum_gen.iloc[4]), 100.11, atol=0.02)
    assert np.isclose(float(comp_sum_gen.iloc[17]), 110.00, atol=0.02)

    for col in ZERO_VARIANCE_COLS:
        assert float(X_c[col].abs().sum()) == 0.0
        assert float(X_gen[col].abs().sum()) == 0.0


def test_dataset_ab_counts_and_target_regimes() -> None:
    _, X_c, Y_c = load_merged_dataset()
    _, X_gen, Y_gen = load_generalization_dataset()

    ab = get_dataset_ab_indicator(len(X_c))
    assert int((ab == "A").sum()) == DATASET_A_COUNT == 449
    assert int((ab == "B").sum()) == DATASET_B_COUNT == 302

    X_a = X_c.iloc[:DATASET_A_COUNT]
    Y_a = Y_c.iloc[:DATASET_A_COUNT]
    X_b = X_c.iloc[DATASET_A_COUNT:]
    Y_b = Y_c.iloc[DATASET_A_COUNT:]

    # Dataset A: all rows have heat treatment; B-only phases absent
    assert bool((X_a["T_crystal"] > 0.0).all())
    for b_only in ("Mullite", "Tridymite", "Cristobalite", "Li4SiO4"):
        assert int(Y_a[b_only].sum()) == 0

    # Dataset B: all 4 HT cols are 0, only Al2O3/SiO2/Li2O are non-zero; A-only phases absent
    non_las_cols = [c for c in COMPOSITION_COLS if c not in ("Al2O3", "SiO2", "Li2O")]
    assert float(X_b[HEAT_TREATMENT_COLS].abs().sum().sum()) == 0.0
    assert float(X_b[non_las_cols].abs().sum().sum()) == 0.0
    for a_only in (
        "β-quartz s.s.",
        "Petalite",
        "Keatite",
        "LiAlSi3O8",
        "LiAlSi2O6",
        "KMK",
    ):
        assert int(Y_b[a_only].sum()) == 0

    # Verified positive counts in Dataset C
    expected_c_counts = {
        "β-spodumene": 219,
        "β-quartz s.s.": 191,
        "Li2Si2O5(LD)": 136,
        "Li2SiO3(LM)": 128,
        "Petalite": 66,
        "Mullite": 46,
        "Tridymite": 39,
        "Keatite": 27,
        "Cristobalite": 20,
        "Li4SiO4": 19,
        "LiAlSi3O8": 7,
        "LiAlSi2O6": 7,
        "KMK": 5,
    }
    for phase, cnt in expected_c_counts.items():
        assert int(Y_c[phase].sum()) == cnt

    # Verified active targets & HT=0 multi-component rows in Gen-29
    expected_gen_counts = {
        "β-quartz s.s.": 14,
        "Li2Si2O5(LD)": 11,
        "β-spodumene": 5,
        "Li2SiO3(LM)": 5,
    }
    for phase in TARGET_COLS:
        assert int(Y_gen[phase].sum()) == expected_gen_counts.get(phase, 0)

    ht_zero_idx = list(np.where((X_gen[HEAT_TREATMENT_COLS] == 0.0).all(axis=1))[0])
    assert ht_zero_idx == [14, 15, 16, 27, 28]
    assert bool((X_gen.iloc[ht_zero_idx][non_las_cols].sum(axis=1) > 10.0).all())


def test_canonical_split_and_gen29_disjointness() -> None:
    _, X_c, Y_c = load_merged_dataset()
    _, X_gen, _ = load_generalization_dataset()

    X_train, X_test, Y_train, Y_test = get_canonical_split(X_c, Y_c)
    assert len(X_train) == 600 and len(Y_train) == 600
    assert len(X_test) == 151 and len(Y_test) == 151

    # Row-index disjointness and complete coverage
    train_idx = set(X_train.index)
    test_idx = set(X_test.index)
    assert train_idx.isdisjoint(test_idx)
    assert train_idx | test_idx == set(range(751))
    assert list(X_train.index) == list(Y_train.index)
    assert list(X_test.index) == list(Y_test.index)

    # Full 46-column (X, Y) tuple disjointness between Train-600 and Test-151
    train_full = pd.concat([X_train, Y_train], axis=1)
    test_full = pd.concat([X_test, Y_test], axis=1)
    train_rows = {tuple(row) for row in train_full.to_numpy()}
    test_rows = {tuple(row) for row in test_full.to_numpy()}
    assert train_rows.isdisjoint(test_rows)

    # Zero base-composition overlap (X[:, :29].round(4)) between Gen-29 and Dataset C
    comp_c = {tuple(row) for row in X_c[COMPOSITION_COLS].round(4).to_numpy()}
    comp_gen = {tuple(row) for row in X_gen[COMPOSITION_COLS].round(4).to_numpy()}
    assert comp_c.isdisjoint(comp_gen)

    # Composition grouper produces non-trivial groups (< 751) without errors
    groups = get_composition_groups(X_c, decimals=2)
    assert groups.shape == (751,)
    assert 100 < len(np.unique(groups)) < 751

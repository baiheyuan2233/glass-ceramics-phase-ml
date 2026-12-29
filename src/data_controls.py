"""In-memory contradictory-label detection and diagnostic control dataset builders."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd

from src.config import RANDOM_SEED, RAW_FEATURE_COLS, TARGET_COLS, TEST_SIZE
from src.data_utils import get_canonical_split, load_merged_dataset

ControlMode = Literal[
    "untouched",
    "train_only_reconcile",
    "full_reconcile_dedup",
    "full_drop_conflicts",
]

CONTROL_MODES: tuple[ControlMode, ...] = (
    "untouched",
    "train_only_reconcile",
    "full_reconcile_dedup",
    "full_drop_conflicts",
)


def _as_raw_and_target(
    X: pd.DataFrame, Y: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    X_df = X[RAW_FEATURE_COLS].copy()
    Y_df = Y[TARGET_COLS].astype(int).copy()
    return X_df, Y_df


def find_contradictory_pairs(
    X: pd.DataFrame,
    Y: pd.DataFrame,
    decimals: int | None = 6,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED,
) -> list[dict[str, Any]]:
    """Detect all identical-feature rows with differing multi-label targets in memory.

    Matching is performed over the 33 raw feature columns (rounded to ``decimals``
    when provided, or exact when ``decimals=None``). On ``data_merged.csv``, both
    ``decimals=6`` and ``decimals=None`` yield the exact 8 pairs (16 rows).
    """
    X_df, Y_df = _as_raw_and_target(X, Y)
    X_key_df = X_df.round(decimals) if decimals is not None else X_df

    X_tr_canon, X_te_canon, _, _ = get_canonical_split(
        X_df, Y_df, test_size=test_size, random_state=random_state
    )
    train_idx_set = set(X_tr_canon.index.tolist())

    buckets: dict[tuple[float, ...], list[Any]] = {}
    for idx, row in X_key_df.iterrows():
        key = tuple(float(v) for v in row.to_numpy(dtype=float))
        buckets.setdefault(key, []).append(idx)

    pairs: list[dict[str, Any]] = []
    for idx_list in buckets.values():
        if len(idx_list) < 2:
            continue
        y_rows = Y_df.loc[idx_list].to_numpy(dtype=int)
        # Contradictory iff not all Y rows are identical
        if np.all(y_rows == y_rows[0:1]):
            continue

        reconciled_vec = np.max(y_rows, axis=0).astype(int)
        splits = ["Train" if idx in train_idx_set else "Test" for idx in idx_list]
        label_sets = [
            [TARGET_COLS[j] for j in range(len(TARGET_COLS)) if int(y_rows[r, j]) == 1]
            for r in range(len(idx_list))
        ]
        reconciled_labels = [
            TARGET_COLS[j] for j in range(len(TARGET_COLS)) if int(reconciled_vec[j]) == 1
        ]
        pairs.append(
            {
                "indices": [int(i) if isinstance(i, (int, np.integer)) else i for i in idx_list],
                "splits": splits,
                "wholly_in_train": all(s == "Train" for s in splits),
                "spans_train_test": ("Train" in splits and "Test" in splits),
                "label_sets": label_sets,
                "reconciled_labels": reconciled_labels,
                "reconciled_vector": reconciled_vec.tolist(),
            }
        )

    pairs.sort(key=lambda d: d["indices"][0])
    return pairs


def build_control_dataset(
    mode: ControlMode,
    X_c: pd.DataFrame | None = None,
    Y_c: pd.DataFrame | None = None,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED,
    decimals: int | None = 6,
) -> dict[str, Any]:
    """Build an in-memory diagnostic control split without touching raw files on disk."""
    if mode not in CONTROL_MODES:
        raise ValueError(f"Unknown control mode: {mode}. Expected one of {CONTROL_MODES}")

    if X_c is None or Y_c is None:
        _, X_raw, Y_raw = load_merged_dataset()
    else:
        X_raw, Y_raw = _as_raw_and_target(X_c, Y_c)

    n_full_before = len(X_raw)
    pairs = find_contradictory_pairs(
        X_raw,
        Y_raw,
        decimals=decimals,
        test_size=test_size,
        random_state=random_state,
    )

    X_tr_canon, X_te_canon, Y_tr_canon, Y_te_canon = get_canonical_split(
        X_raw, Y_raw, test_size=test_size, random_state=random_state
    )

    if mode == "untouched":
        X_full_out = X_raw.copy()
        Y_full_out = Y_raw.copy()
        X_train, X_test = X_tr_canon.copy(), X_te_canon.copy()
        Y_train, Y_test = Y_tr_canon.copy(), Y_te_canon.copy()
        reconciled_pairs: list[dict[str, Any]] = []
        dropped_indices: list[Any] = []
        untouched_test_preserved = True

    elif mode == "train_only_reconcile":
        X_train = X_tr_canon.copy()
        Y_train = Y_tr_canon.copy()
        X_test = X_te_canon.copy()
        Y_test = Y_te_canon.copy()

        reconciled_pairs = [p for p in pairs if p["wholly_in_train"]]
        dropped_indices = []
        for p in reconciled_pairs:
            keep_idx = p["indices"][0]
            drop_idxs = p["indices"][1:]
            Y_train.loc[keep_idx, TARGET_COLS] = p["reconciled_vector"]
            dropped_indices.extend(drop_idxs)

        if dropped_indices:
            X_train = X_train.drop(index=dropped_indices)
            Y_train = Y_train.drop(index=dropped_indices)

        # Build aligned in-memory full view (Train reconciled + untouched Test)
        X_full_out = X_raw.drop(index=dropped_indices).copy()
        Y_full_out = Y_raw.drop(index=dropped_indices).copy()
        for p in reconciled_pairs:
            Y_full_out.loc[p["indices"][0], TARGET_COLS] = p["reconciled_vector"]
        untouched_test_preserved = True

    elif mode == "full_reconcile_dedup":
        X_full_out = X_raw.copy()
        Y_full_out = Y_raw.copy()
        reconciled_pairs = list(pairs)
        dropped_indices = []
        for p in reconciled_pairs:
            keep_idx = p["indices"][0]
            drop_idxs = p["indices"][1:]
            Y_full_out.loc[keep_idx, TARGET_COLS] = p["reconciled_vector"]
            dropped_indices.extend(drop_idxs)

        if dropped_indices:
            X_full_out = X_full_out.drop(index=dropped_indices)
            Y_full_out = Y_full_out.drop(index=dropped_indices)

        X_train, X_test, Y_train, Y_test = get_canonical_split(
            X_full_out, Y_full_out, test_size=test_size, random_state=random_state
        )
        untouched_test_preserved = False

    else:  # full_drop_conflicts
        reconciled_pairs = []
        dropped_indices = [idx for p in pairs for idx in p["indices"]]
        X_full_out = X_raw.drop(index=dropped_indices).copy()
        Y_full_out = Y_raw.drop(index=dropped_indices).copy()
        X_train, X_test, Y_train, Y_test = get_canonical_split(
            X_full_out, Y_full_out, test_size=test_size, random_state=random_state
        )
        untouched_test_preserved = False

    metadata: dict[str, Any] = {
        "mode": mode,
        "n_full_before": int(n_full_before),
        "n_full_after": int(len(X_full_out)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_pairs_total": int(len(pairs)),
        "n_conflicting_rows_total": int(sum(len(p["indices"]) for p in pairs)),
        "n_pairs_reconciled": int(len(reconciled_pairs)),
        "n_rows_dropped": int(len(dropped_indices)),
        "dropped_indices": dropped_indices,
        "untouched_test_preserved": bool(untouched_test_preserved),
        "pairs": pairs,
        "reconciled_pairs": reconciled_pairs,
    }

    return {
        "mode": mode,
        "X_full": X_full_out,
        "Y_full": Y_full_out,
        "X_train": X_train,
        "X_test": X_test,
        "Y_train": Y_train,
        "Y_test": Y_test,
        "metadata": metadata,
    }


def build_all_control_datasets(
    X_c: pd.DataFrame | None = None,
    Y_c: pd.DataFrame | None = None,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED,
    decimals: int | None = 6,
) -> dict[ControlMode, dict[str, Any]]:
    """Build all 4 in-memory diagnostic control datasets."""
    if X_c is None or Y_c is None:
        _, X_raw, Y_raw = load_merged_dataset()
    else:
        X_raw, Y_raw = _as_raw_and_target(X_c, Y_c)

    return {
        mode: build_control_dataset(
            mode,
            X_c=X_raw,
            Y_c=Y_raw,
            test_size=test_size,
            random_state=random_state,
            decimals=decimals,
        )
        for mode in CONTROL_MODES
    }

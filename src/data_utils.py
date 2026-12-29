"""Data loading, canonical splitting, CV splitters, and SafeBinaryEstimator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import GroupKFold, train_test_split

from src.config import (
    COMPOSITION_COLS,
    DATA_GEN_PATH,
    DATA_MERGED_PATH,
    DATASET_A_COUNT,
    N_CV_FOLDS,
    RANDOM_SEED,
    RAW_FEATURE_COLS,
    TARGET_COLS,
    TEST_SIZE,
)


def load_merged_dataset(
    path: Path | str = DATA_MERGED_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load Dataset C (data_merged.csv), drop exact duplicates, return (df, X, Y)."""
    df = pd.read_csv(path, encoding="utf-8")
    df = df.drop_duplicates().reset_index(drop=True)
    X = df[RAW_FEATURE_COLS].copy()
    Y = df[TARGET_COLS].astype(int).copy()
    return df, X, Y


def load_generalization_dataset(
    path: Path | str = DATA_GEN_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load Gen-29 safely (handling GBK bytes in reference column), return (df, X, Y)."""
    df = pd.read_csv(path, encoding="utf-8", encoding_errors="replace")
    X = df[RAW_FEATURE_COLS].copy()
    Y = df[TARGET_COLS].astype(int).copy()
    return df, X, Y


def get_dataset_ab_indicator(n_rows: int = 751) -> np.ndarray:
    """Return array of 'A' (rows 0..448) and 'B' (rows 449..750) labels."""
    labels = np.full(n_rows, "B", dtype=object)
    labels[: min(DATASET_A_COUNT, n_rows)] = "A"
    return labels


def get_canonical_split(
    X: pd.DataFrame,
    Y: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Canonical 80:20 train/test split matching the paper's random_state=42 split."""
    return train_test_split(X, Y, test_size=test_size, random_state=random_state)


def get_multilabel_cv(
    n_splits: int = N_CV_FOLDS,
    random_state: int = RANDOM_SEED,
) -> MultilabelStratifiedKFold:
    """Return 5-fold MultilabelStratifiedKFold for internal CV."""
    return MultilabelStratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )


def get_composition_groups(X: pd.DataFrame, decimals: int = 2) -> np.ndarray:
    """Group samples by rounded oxide composition for GroupKFold extrapolation diagnostic."""
    rounded = X[COMPOSITION_COLS].round(decimals)
    tuples = [tuple(row) for row in rounded.to_numpy()]
    return _encode_tuple_groups(tuples)


def _encode_tuple_groups(tuples: list[tuple[Any, ...]]) -> np.ndarray:
    mapping: dict[tuple[Any, ...], int] = {}
    groups = np.empty(len(tuples), dtype=int)
    for i, t in enumerate(tuples):
        if t not in mapping:
            mapping[t] = len(mapping)
        groups[i] = mapping[t]
    return groups


def get_group_cv(n_splits: int = N_CV_FOLDS) -> GroupKFold:
    """Return GroupKFold splitter."""
    return GroupKFold(n_splits=n_splits)


class SafeBinaryEstimator(ClassifierMixin, BaseEstimator):
    """Binary classifier wrapper that guards against single-class CV folds.

    Always exposes ``classes_ = np.array([0, 1])`` and ``predict_proba`` of shape
    ``(n_samples, 2)`` even when a training fold contains only class 0 or only class 1.
    """

    def __init__(self, estimator: BaseEstimator) -> None:
        self.estimator = estimator

    def fit(self, X: Any, y: Any, **fit_params: Any) -> "SafeBinaryEstimator":
        y_arr = np.asarray(y).ravel().astype(int)
        unique_classes = np.unique(y_arr)
        self.classes_ = np.array([0, 1], dtype=int)

        if unique_classes.size < 2:
            self._is_constant = True
            self._constant_class = int(unique_classes[0]) if unique_classes.size == 1 else 0
            self.fitted_estimator_ = None
        else:
            self._is_constant = False
            self._constant_class = -1
            est = clone(self.estimator)
            est.fit(X, y_arr, **fit_params)
            self.fitted_estimator_ = est
        return self

    def predict(self, X: Any) -> np.ndarray:
        n_samples = len(X)
        if self._is_constant:
            return np.full(n_samples, self._constant_class, dtype=int)
        return np.asarray(self.fitted_estimator_.predict(X), dtype=int)

    def predict_proba(self, X: Any) -> np.ndarray:
        n_samples = len(X)
        proba = np.zeros((n_samples, 2), dtype=float)
        if self._is_constant:
            proba[:, self._constant_class] = 1.0
            return proba

        raw_proba = np.asarray(self.fitted_estimator_.predict_proba(X), dtype=float)
        est_classes = list(getattr(self.fitted_estimator_, "classes_", [0, 1]))

        if raw_proba.ndim == 1:
            raw_proba = np.column_stack([1.0 - raw_proba, raw_proba])

        if 1 in est_classes and 0 in est_classes and raw_proba.shape[1] >= 2:
            idx0 = est_classes.index(0)
            idx1 = est_classes.index(1)
            proba[:, 0] = raw_proba[:, idx0]
            proba[:, 1] = raw_proba[:, idx1]
        elif 1 in est_classes:
            idx1 = est_classes.index(1)
            proba[:, 1] = raw_proba[:, idx1]
            proba[:, 0] = 1.0 - proba[:, 1]
        else:
            idx0 = est_classes.index(0)
            proba[:, 0] = raw_proba[:, idx0]
            proba[:, 1] = 1.0 - proba[:, 0]
        return proba

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        return tags

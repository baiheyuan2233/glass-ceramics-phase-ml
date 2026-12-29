"""Unified multi-label evaluation metrics and JSON/CSV serialization helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    hamming_loss,
)

from src.config import TARGET_COLS


def extract_positive_probs(estimator: Any, X: Any) -> np.ndarray:
    """Safely extract (n_samples, n_targets) positive-class probability matrix."""
    raw = estimator.predict_proba(X)
    n_samples = len(X)

    if isinstance(raw, list):
        n_targets = len(raw)
        probs = np.zeros((n_samples, n_targets), dtype=float)
        classes_list = getattr(estimator, "classes_", None)
        sub_estimators = getattr(estimator, "estimators_", None)

        for j, arr in enumerate(raw):
            arr_np = np.asarray(arr, dtype=float)
            est_classes: list[int] | None = None
            if (
                classes_list is not None
                and isinstance(classes_list, (list, tuple))
                and len(classes_list) == n_targets
            ):
                est_classes = [int(c) for c in np.asarray(classes_list[j]).ravel()]
            elif (
                sub_estimators is not None
                and len(sub_estimators) == n_targets
                and hasattr(sub_estimators[j], "classes_")
            ):
                raw_cls = getattr(sub_estimators[j], "classes_")
                if np.asarray(raw_cls).ndim == 1:
                    est_classes = [int(c) for c in np.asarray(raw_cls).ravel()]

            if arr_np.ndim == 1:
                probs[:, j] = arr_np
            elif arr_np.shape[1] == 1:
                if est_classes and est_classes[0] == 1:
                    probs[:, j] = arr_np[:, 0]
                else:
                    probs[:, j] = 0.0
            else:
                if est_classes and 1 in est_classes:
                    pos_idx = est_classes.index(1)
                    probs[:, j] = arr_np[:, pos_idx]
                else:
                    probs[:, j] = arr_np[:, 1]
        return probs

    arr_np = np.asarray(raw, dtype=float)
    if arr_np.ndim == 2:
        return arr_np
    raise ValueError(f"Unexpected predict_proba shape: {arr_np.shape}")


def evaluate_multilabel(
    Y_true: pd.DataFrame | np.ndarray,
    Y_pred: pd.DataFrame | np.ndarray,
    Y_prob: np.ndarray | None = None,
    target_names: list[str] = TARGET_COLS,
) -> dict[str, Any]:
    """Compute the canonical unified multi-label metric dictionary."""
    y_true = np.asarray(Y_true, dtype=int)
    y_pred = np.asarray(Y_pred, dtype=int)
    n_samples, n_targets = y_true.shape

    per_class_f1_arr = f1_score(y_true, y_pred, average=None, zero_division=0)
    support_arr = y_true.sum(axis=0).astype(int)
    present_mask = support_arr > 0

    macro_f1_present = (
        float(np.mean(per_class_f1_arr[present_mask])) if np.any(present_mask) else 0.0
    )

    metrics: dict[str, Any] = {
        "n_samples": int(n_samples),
        "subset_accuracy": float(accuracy_score(y_true, y_pred)),
        "hamming_loss": float(hamming_loss(y_true, y_pred)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1_present": macro_f1_present,
        "samples_f1": float(f1_score(y_true, y_pred, average="samples", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "per_class_f1": {
            target_names[j]: float(per_class_f1_arr[j]) for j in range(n_targets)
        },
        "per_class_support": {
            target_names[j]: int(support_arr[j]) for j in range(n_targets)
        },
    }

    if Y_prob is not None:
        y_prob = np.asarray(Y_prob, dtype=float)
        micro_pr_auc = (
            float(average_precision_score(y_true.ravel(), y_prob.ravel()))
            if np.any(y_true)
            else 0.0
        )
        per_class_ap = np.zeros(n_targets, dtype=float)
        for j in range(n_targets):
            pos = int(support_arr[j])
            if pos == 0:
                per_class_ap[j] = 0.0
            elif pos == n_samples:
                per_class_ap[j] = 1.0
            else:
                per_class_ap[j] = float(average_precision_score(y_true[:, j], y_prob[:, j]))

        macro_pr_auc = float(np.mean(per_class_ap))
        macro_pr_auc_present = (
            float(np.mean(per_class_ap[present_mask])) if np.any(present_mask) else 0.0
        )
        metrics["micro_pr_auc"] = micro_pr_auc
        metrics["macro_pr_auc"] = macro_pr_auc
        metrics["macro_pr_auc_present"] = macro_pr_auc_present
        metrics["per_class_pr_auc"] = {
            target_names[j]: float(per_class_ap[j]) for j in range(n_targets)
        }
    else:
        metrics["micro_pr_auc"] = None
        metrics["macro_pr_auc"] = None
        metrics["macro_pr_auc_present"] = None
        metrics["per_class_pr_auc"] = None

    return metrics


def metrics_to_summary_row(
    model_name: str,
    split_name: str,
    metrics: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Flatten a metric dictionary into a single summary row for CSV export."""
    row: dict[str, Any] = {
        "model": model_name,
        "split": split_name,
        "n_samples": metrics["n_samples"],
        "subset_accuracy": metrics["subset_accuracy"],
        "hamming_loss": metrics["hamming_loss"],
        "micro_f1": metrics["micro_f1"],
        "macro_f1": metrics["macro_f1"],
        "macro_f1_present": metrics["macro_f1_present"],
        "samples_f1": metrics["samples_f1"],
        "weighted_f1": metrics["weighted_f1"],
        "micro_pr_auc": metrics["micro_pr_auc"],
        "macro_pr_auc": metrics["macro_pr_auc"],
        "macro_pr_auc_present": metrics["macro_pr_auc_present"],
    }
    if extra:
        row.update(extra)
    return row


def save_json(data: Any, path: Path | str) -> None:
    """Save JSON deterministically with UTF-8 encoding."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

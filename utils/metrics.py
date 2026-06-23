from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)


def regression_metrics(y_true: Any, y_pred: Any) -> dict[str, float]:
    """Return common regression metrics."""

    mse = mean_squared_error(y_true, y_pred)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def classification_metrics(
    y_true: Any,
    y_pred: Any,
    y_score: Any | None = None,
) -> dict[str, float]:
    """Return common binary classification metrics."""

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_score is not None:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_score))
    return metrics


def confusion_matrix_to_dict(y_true: Any, y_pred: Any) -> dict[str, int]:
    """Convert a binary confusion matrix to named counts."""

    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    true_negatives, false_positives, false_negatives, true_positives = matrix.ravel()
    return {
        "true_negatives": int(true_negatives),
        "false_positives": int(false_positives),
        "false_negatives": int(false_negatives),
        "true_positives": int(true_positives),
    }


def operational_cost(
    y_true: Any,
    y_pred: Any,
    *,
    false_positive_cost: float = 1_000.0,
    false_negative_cost: float = 10_000.0,
) -> float:
    """Estimate operational cost from false positives and false negatives."""

    if false_positive_cost < 0 or false_negative_cost < 0:
        raise ValueError("Error costs must be non-negative.")

    counts = confusion_matrix_to_dict(y_true, y_pred)
    return float(
        counts["false_positives"] * false_positive_cost
        + counts["false_negatives"] * false_negative_cost
    )

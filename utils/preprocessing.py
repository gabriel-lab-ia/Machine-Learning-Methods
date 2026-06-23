from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def ensure_2d_array(values: Any, name: str = "array") -> np.ndarray:
    """Convert values to a two-dimensional NumPy array."""

    array = np.asarray(values)
    if array.ndim == 1:
        return array.reshape(-1, 1)
    if array.ndim != 2:
        raise ValueError(f"{name} must be one- or two-dimensional.")
    return array


def validate_no_missing(values: Any, name: str = "array") -> None:
    """Validate that an array-like object has no missing values."""

    array = np.asarray(values)
    if np.isnan(array.astype(float)).any():
        raise ValueError(f"{name} contains missing values.")


def make_standard_scaler() -> StandardScaler:
    """Create a StandardScaler without fitting it."""

    return StandardScaler()


def split_train_test(
    features: Any,
    target: Any,
    *,
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: Any | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split features and target into train and test arrays."""

    x = ensure_2d_array(features, "features")
    y = np.asarray(target)

    if len(x) != len(y):
        raise ValueError("features and target must contain the same number of rows.")

    return train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

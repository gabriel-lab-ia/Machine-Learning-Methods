from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


@dataclass(frozen=True)
class RandomForestResult:
    """Small result object for random forest examples."""

    accuracy: float
    predictions: np.ndarray


def train_random_forest_classifier(
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    random_state: int = 42,
    n_estimators: int = 100,
    max_depth: int | None = None,
) -> RandomForestClassifier:
    """Train a RandomForestClassifier on provided arrays."""

    model = RandomForestClassifier(
        random_state=random_state,
        n_estimators=n_estimators,
        max_depth=max_depth,
    )
    model.fit(x_train, y_train)
    return model


def evaluate_random_forest_classifier(
    model: RandomForestClassifier,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> RandomForestResult:
    """Evaluate a fitted random forest classifier."""

    predictions = model.predict(x_test)
    return RandomForestResult(
        accuracy=float(accuracy_score(y_test, predictions)),
        predictions=predictions,
    )

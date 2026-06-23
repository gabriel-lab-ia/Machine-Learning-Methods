from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier


@dataclass(frozen=True)
class DecisionTreeResult:
    """Small result object for decision tree examples."""

    accuracy: float
    predictions: np.ndarray


def train_decision_tree_classifier(
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    random_state: int = 42,
    max_depth: int | None = None,
) -> DecisionTreeClassifier:
    """Train a DecisionTreeClassifier on provided arrays."""

    model = DecisionTreeClassifier(
        random_state=random_state,
        max_depth=max_depth,
    )
    model.fit(x_train, y_train)
    return model


def evaluate_decision_tree_classifier(
    model: DecisionTreeClassifier,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> DecisionTreeResult:
    """Evaluate a fitted decision tree classifier."""

    predictions = model.predict(x_test)
    return DecisionTreeResult(
        accuracy=float(accuracy_score(y_test, predictions)),
        predictions=predictions,
    )

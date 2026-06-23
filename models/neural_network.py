from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class NeuralNetworkResult:
    """Small result object for neural network examples."""

    accuracy: float
    predictions: np.ndarray


def train_mlp_classifier(
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    random_state: int = 42,
    hidden_layer_sizes: tuple[int, ...] = (16,),
    max_iter: int = 500,
) -> Pipeline:
    """Train a small scaled MLP classifier on provided arrays."""

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                MLPClassifier(
                    hidden_layer_sizes=hidden_layer_sizes,
                    max_iter=max_iter,
                    random_state=random_state,
                ),
            ),
        ]
    )
    pipeline.fit(x_train, y_train)
    return pipeline


def evaluate_mlp_classifier(
    model: Pipeline,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> NeuralNetworkResult:
    """Evaluate a fitted MLP classifier pipeline."""

    predictions = model.predict(x_test)
    return NeuralNetworkResult(
        accuracy=float(accuracy_score(y_test, predictions)),
        predictions=predictions,
    )

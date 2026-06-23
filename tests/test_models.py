from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models.decision_tree import (
    evaluate_decision_tree_classifier,
    train_decision_tree_classifier,
)
from models.random_forest import (
    evaluate_random_forest_classifier,
    train_random_forest_classifier,
)
from utils.data_loader import load_csv, split_features_target, validate_required_columns
from utils.metrics import (
    classification_metrics,
    confusion_matrix_to_dict,
    operational_cost,
    regression_metrics,
)
from utils.preprocessing import ensure_2d_array, split_train_test, validate_no_missing


def test_split_features_target_returns_expected_columns() -> None:
    data = pd.DataFrame(
        {
            "temperature": [70.0, 72.5, 74.0],
            "pressure": [10.0, 10.5, 11.0],
            "failure": [0, 0, 1],
        }
    )

    features, target = split_features_target(data, "failure")

    assert list(features.columns) == ["temperature", "pressure"]
    assert target.tolist() == [0, 0, 1]


def test_validate_required_columns_raises_for_missing_column() -> None:
    data = pd.DataFrame({"feature": [1, 2, 3]})

    with pytest.raises(ValueError, match="target"):
        validate_required_columns(data, ["feature", "target"])


def test_load_csv_validates_and_reads_file(tmp_path: Path) -> None:
    csv_path = tmp_path / "sample.csv"
    csv_path.write_text("x,y\n1,0\n2,1\n", encoding="utf-8")

    data = load_csv(csv_path)

    assert data.shape == (2, 2)
    assert data["y"].tolist() == [0, 1]


def test_preprocessing_helpers_validate_shapes_and_missing_values() -> None:
    array = ensure_2d_array([1, 2, 3], "feature")

    assert array.shape == (3, 1)
    validate_no_missing(array)

    with pytest.raises(ValueError, match="missing"):
        validate_no_missing([1.0, np.nan])


def test_split_train_test_keeps_row_counts() -> None:
    x_train, x_test, y_train, y_test = split_train_test(
        [[0.0], [1.0], [2.0], [3.0]],
        [0, 0, 1, 1],
        test_size=0.5,
        random_state=7,
    )

    assert len(x_train) == len(y_train) == 2
    assert len(x_test) == len(y_test) == 2


def test_metrics_helpers_return_expected_values() -> None:
    reg = regression_metrics([1.0, 2.0, 3.0], [1.0, 2.5, 2.5])
    clf = classification_metrics([0, 1, 1, 0], [0, 1, 0, 0], [0.1, 0.8, 0.4, 0.2])
    counts = confusion_matrix_to_dict([0, 1, 1, 0], [0, 1, 0, 0])
    cost = operational_cost([0, 1, 1, 0], [0, 1, 0, 0])

    assert set(reg) == {"mae", "mse", "rmse", "r2"}
    assert 0.0 <= clf["roc_auc"] <= 1.0
    assert counts["false_negatives"] == 1
    assert cost == 10_000.0


def test_lightweight_tree_models_fit_small_dataset() -> None:
    x = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 1, 1])

    tree = train_decision_tree_classifier(x, y, max_depth=2)
    tree_result = evaluate_decision_tree_classifier(tree, x, y)

    forest = train_random_forest_classifier(x, y, n_estimators=5, max_depth=2)
    forest_result = evaluate_random_forest_classifier(forest, x, y)

    assert tree_result.accuracy == 1.0
    assert forest_result.accuracy == 1.0

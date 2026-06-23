from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd


def ensure_csv_exists(csv_path: str | Path) -> Path:
    """Validate that a CSV path exists and points to a file."""

    path = Path(csv_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")
    if not path.is_file():
        raise ValueError(f"CSV path is not a file: {path}")
    if path.suffix.lower() != ".csv":
        raise ValueError(f"Expected a .csv file, received: {path}")
    return path


def load_csv(csv_path: str | Path, **read_csv_kwargs: object) -> pd.DataFrame:
    """Load a CSV file after validating its path."""

    path = ensure_csv_exists(csv_path)
    return pd.read_csv(path, **read_csv_kwargs)


def validate_required_columns(
    data: pd.DataFrame,
    required_columns: Iterable[str],
) -> None:
    """Raise a clear error if required columns are missing."""

    required = set(required_columns)
    missing = sorted(required.difference(data.columns))
    if missing:
        missing_columns = ", ".join(missing)
        raise ValueError(f"Missing required columns: {missing_columns}")


def split_features_target(
    data: pd.DataFrame,
    target_column: str,
    feature_columns: Iterable[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate a DataFrame into feature columns and target series."""

    validate_required_columns(data, [target_column])

    if feature_columns is None:
        selected_features = [column for column in data.columns if column != target_column]
    else:
        selected_features = list(feature_columns)
        validate_required_columns(data, selected_features)

    if not selected_features:
        raise ValueError("At least one feature column is required.")

    return data[selected_features].copy(), data[target_column].copy()

"""Feature engineering helpers for predictive maintenance."""
from __future__ import annotations

from typing import Iterable, List

import numpy as np
import pandas as pd

from .config import FeatureEngineeringConfig


def _sorted_numeric_columns(frame: pd.DataFrame) -> List[str]:
    return sorted(frame.select_dtypes(include=[np.number]).columns.tolist())


def _groupby_object(frame: pd.DataFrame, id_column: str | None) -> Iterable[pd.Series]:
    if id_column and id_column in frame:
        grouped = frame.groupby(id_column, sort=False)
        for _, group in grouped:
            yield group
    else:
        yield frame


def add_rolling_statistics(
    frame: pd.DataFrame,
    config: FeatureEngineeringConfig,
    numeric_columns: List[str],
) -> pd.DataFrame:
    result = frame.copy()
    if not numeric_columns:
        return result

    for window in config.rolling_windows:
        if window <= 1:
            continue
        suffix = f"rolling_mean_{window}"
        for column in numeric_columns:
            col_name = f"{column}_{suffix}"
            if config.id_column and config.id_column in frame:
                result[col_name] = (
                    frame.groupby(config.id_column)[column]
                    .transform(lambda series: series.rolling(window, min_periods=1).mean())
                )
            else:
                result[col_name] = frame[column].rolling(window, min_periods=1).mean()
    return result


def add_differences(
    frame: pd.DataFrame,
    config: FeatureEngineeringConfig,
    numeric_columns: List[str],
) -> pd.DataFrame:
    if not config.include_differences or not numeric_columns:
        return frame

    result = frame.copy()
    for column in numeric_columns:
        diff_col = f"{column}_diff"
        if config.id_column and config.id_column in frame:
            result[diff_col] = frame.groupby(config.id_column)[column].diff()
        else:
            result[diff_col] = frame[column].diff()
    return result


def engineer_features(frame: pd.DataFrame, config: FeatureEngineeringConfig) -> pd.DataFrame:
    """Apply configured feature engineering transformations."""

    numeric_columns = _sorted_numeric_columns(frame)
    with_rolling = add_rolling_statistics(frame, config, numeric_columns)
    engineered = add_differences(with_rolling, config, numeric_columns)
    return engineered


__all__ = ["engineer_features"]

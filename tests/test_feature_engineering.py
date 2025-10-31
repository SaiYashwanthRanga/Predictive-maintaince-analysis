from __future__ import annotations

import numpy as np
import pandas as pd

from maintenance.config import FeatureEngineeringConfig
from maintenance.feature_engineering import engineer_features


def test_engineer_features_creates_rolling_and_diff_columns() -> None:
    frame = pd.DataFrame(
        {
            "flight_id": ["A", "A", "A", "B", "B"],
            "timestamp": pd.date_range("2023-01-01", periods=5, freq="min"),
            "engine_rpm": [2000, 2100, 1900, 1950, 2050],
        }
    )
    config = FeatureEngineeringConfig(id_column="flight_id", include_differences=True, rolling_windows=[2])

    engineered = engineer_features(frame, config)
    assert "engine_rpm_rolling_mean_2" in engineered.columns
    assert "engine_rpm_diff" in engineered.columns
    assert not engineered["engine_rpm_diff"].isna().all()

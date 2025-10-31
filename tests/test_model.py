from __future__ import annotations

import numpy as np
import pandas as pd

from maintenance.config import ModelTrainingConfig
from maintenance.model import train_models


def test_train_models_returns_metrics() -> None:
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "sensor_a": rng.normal(size=200),
            "sensor_b": rng.normal(size=200),
            "fault_label": rng.integers(0, 2, size=200),
        }
    )
    frame["operational_status"] = np.where(
        frame["fault_label"] == 1,
        "fault",
        np.where(frame["sensor_a"] > 0, "warning", "operational"),
    )

    artifacts = train_models(
        frame,
        feature_columns=["sensor_a", "sensor_b"],
        config=ModelTrainingConfig(test_size=0.3, random_state=1),
    )

    assert "fault" in artifacts.metrics
    assert "operational_status" in artifacts.metrics
    assert artifacts.metrics["fault"]["accuracy"] >= 0

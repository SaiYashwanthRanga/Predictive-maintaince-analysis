from __future__ import annotations

import pandas as pd

from maintenance.config import FaultLabelConfig, OperationalStatusConfig, OperationalStatusRule
from maintenance.labeling import build_fault_labels, build_operational_status


def test_fault_label_conditions_priority() -> None:
    frame = pd.DataFrame(
        {
            "maintenance_action": ["Fault detected", "Routine inspection"],
            "fault_code": [None, "FC1"],
        }
    )
    config = FaultLabelConfig(
        positive_conditions=["maintenance_action.str.contains('fault', case=False, na=False)"],
        negative_conditions=["maintenance_action.str.contains('inspection', case=False, na=False)"],
    )

    labeled = build_fault_labels(frame, config)
    assert labeled[config.column_name].tolist() == [1, 0]


def test_operational_status_rules_applied_in_order() -> None:
    frame = pd.DataFrame(
        {
            "fault_label": [1, 0, 0],
            "engine_health_score": [0.5, 0.6, 0.9],
        }
    )
    config = OperationalStatusConfig(
        rules=[
            OperationalStatusRule(name="fault", condition="fault_label == 1"),
            OperationalStatusRule(
                name="warning",
                condition="(fault_label == 0) & (engine_health_score < 0.7)",
            ),
        ],
        fallback="operational",
    )

    labeled = build_operational_status(frame, config)
    assert labeled[config.column_name].tolist() == ["fault", "warning", "operational"]

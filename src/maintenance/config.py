"""Configuration utilities for the predictive maintenance pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence

import yaml


@dataclass
class FaultLabelConfig:
    """Configuration for deriving the binary fault label."""

    column_name: str = "fault_label"
    positive_value: int = 1
    negative_value: int = 0
    positive_conditions: Sequence[str] = field(default_factory=list)
    negative_conditions: Sequence[str] = field(default_factory=list)


@dataclass
class OperationalStatusRule:
    """Mapping between a boolean mask condition and a status label."""

    name: str
    condition: str


@dataclass
class OperationalStatusConfig:
    """Configuration for deriving the operational status label."""

    column_name: str = "operational_status"
    rules: Sequence[OperationalStatusRule] = field(default_factory=list)
    fallback: str = "operational"


@dataclass
class FeatureEngineeringConfig:
    """Configuration of feature engineering options."""

    id_column: Optional[str] = None
    time_column: Optional[str] = None
    rolling_windows: Sequence[int] = field(default_factory=lambda: [5, 10])
    include_differences: bool = True


@dataclass
class ModelTrainingConfig:
    """Configuration values for model training."""

    test_size: float = 0.2
    random_state: int = 42
    n_estimators: int = 200
    max_depth: Optional[int] = None
    target_fault_column: str = "fault_label"
    target_status_column: str = "operational_status"


@dataclass
class DatasetConfig:
    """Configuration for loading the dataset."""

    path: Path
    parse_dates: Sequence[str] = field(default_factory=list)


@dataclass
class PipelineConfig:
    """Aggregated configuration for the entire pipeline."""

    dataset: DatasetConfig
    feature_engineering: FeatureEngineeringConfig = field(
        default_factory=FeatureEngineeringConfig
    )
    labeling_fault: FaultLabelConfig = field(default_factory=FaultLabelConfig)
    labeling_operational_status: OperationalStatusConfig = field(
        default_factory=OperationalStatusConfig
    )
    model_training: ModelTrainingConfig = field(default_factory=ModelTrainingConfig)


def _parse_operational_rules(data: Sequence[dict]) -> List[OperationalStatusRule]:
    rules: List[OperationalStatusRule] = []
    for raw_rule in data:
        rules.append(
            OperationalStatusRule(name=raw_rule["name"], condition=raw_rule["condition"])
        )
    return rules


def load_config(path: Path) -> PipelineConfig:
    """Load a pipeline configuration from YAML."""

    with path.open("r", encoding="utf-8") as file:
        raw_config = yaml.safe_load(file)

    dataset_cfg = DatasetConfig(path=Path(raw_config["dataset"]["path"]))
    if "parse_dates" in raw_config["dataset"]:
        dataset_cfg.parse_dates = raw_config["dataset"]["parse_dates"]

    feature_cfg = FeatureEngineeringConfig(
        **raw_config.get("feature_engineering", {})
    )

    fault_cfg = FaultLabelConfig(**raw_config.get("labeling", {}).get("fault", {}))

    op_status_raw = raw_config.get("labeling", {}).get("operational_status", {})
    status_rules = _parse_operational_rules(op_status_raw.get("rules", []))
    status_cfg = OperationalStatusConfig(
        column_name=op_status_raw.get("column_name", "operational_status"),
        rules=status_rules,
        fallback=op_status_raw.get("fallback", "operational"),
    )

    model_cfg = ModelTrainingConfig(**raw_config.get("model_training", {}))

    return PipelineConfig(
        dataset=dataset_cfg,
        feature_engineering=feature_cfg,
        labeling_fault=fault_cfg,
        labeling_operational_status=status_cfg,
        model_training=model_cfg,
    )


DEFAULT_CONFIG_PATH = Path("config/default_config.yaml")
"""Default location for the configuration file."""

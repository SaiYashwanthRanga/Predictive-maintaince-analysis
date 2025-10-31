"""End-to-end predictive maintenance training pipeline."""
from __future__ import annotations

from pathlib import Path
from typing import List

import pandas as pd

from .config import DEFAULT_CONFIG_PATH, PipelineConfig, load_config
from .data_loader import load_dataset
from .feature_engineering import engineer_features
from .labeling import build_fault_labels, build_operational_status
from .model import TrainingArtifacts, save_artifacts, train_models


def _select_feature_columns(frame: pd.DataFrame, config: PipelineConfig) -> List[str]:
    excluded = {
        config.model_training.target_fault_column,
        config.model_training.target_status_column,
    }
    return [column for column in frame.columns if column not in excluded]


def run_pipeline(config_path: Path | None = None, output_dir: Path | None = None) -> TrainingArtifacts:
    """Execute the full predictive maintenance workflow."""

    config = load_config(config_path or DEFAULT_CONFIG_PATH)

    raw_frame = load_dataset(config.dataset)
    labeled_frame = build_fault_labels(raw_frame, config.labeling_fault)
    labeled_frame = build_operational_status(labeled_frame, config.labeling_operational_status)

    engineered_frame = engineer_features(labeled_frame, config.feature_engineering)
    feature_columns = _select_feature_columns(engineered_frame, config)

    artifacts = train_models(engineered_frame, feature_columns, config.model_training)

    if output_dir is not None:
        save_artifacts(artifacts, output_dir)

    return artifacts


__all__ = ["run_pipeline"]

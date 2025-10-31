"""Model training utilities for predictive maintenance."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import ModelTrainingConfig


@dataclass
class TrainingArtifacts:
    fault_model: Pipeline
    status_model: Pipeline
    status_encoder_classes: np.ndarray
    feature_columns: List[str]
    metrics: Dict[str, Dict[str, float]]


def _build_preprocessor(feature_frame: pd.DataFrame) -> ColumnTransformer:
    numeric_features = feature_frame.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = feature_frame.select_dtypes(exclude=[np.number]).columns.tolist()

    transformers: List[Tuple[str, Pipeline, Iterable[str]]] = []
    if numeric_features:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            )
        )
    if categorical_features:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OneHotEncoder(handle_unknown="ignore", sparse=False),
                        ),
                    ]
                ),
                categorical_features,
            )
        )

    return ColumnTransformer(transformers=transformers)


def _build_classifier(config: ModelTrainingConfig) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=config.n_estimators,
        max_depth=config.max_depth,
        random_state=config.random_state,
        class_weight="balanced",
        n_jobs=-1,
    )


def train_models(
    frame: pd.DataFrame, feature_columns: List[str], config: ModelTrainingConfig
) -> TrainingArtifacts:
    """Train the predictive maintenance models."""

    feature_frame = frame[feature_columns]
    preprocessor = _build_preprocessor(feature_frame)

    X_train, X_test, y_fault_train, y_fault_test = train_test_split(
        feature_frame,
        frame[config.target_fault_column],
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=frame[config.target_fault_column],
    )

    fault_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", _build_classifier(config)),
        ]
    )
    fault_pipeline.fit(X_train, y_fault_train)
    fault_pred = fault_pipeline.predict(X_test)
    fault_report = classification_report(
        y_fault_test,
        fault_pred,
        output_dict=True,
        zero_division=0,
    )

    # Train the operational status model
    status_labels = frame[config.target_status_column]
    status_categories, status_encoded = np.unique(status_labels, return_inverse=True)

    X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(
        feature_frame,
        status_encoded,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=status_encoded,
    )

    status_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", _build_classifier(config)),
        ]
    )
    status_pipeline.fit(X_train_s, y_train_s)
    status_pred = status_pipeline.predict(X_test_s)
    status_report = classification_report(
        y_test_s,
        status_pred,
        output_dict=True,
        zero_division=0,
    )

    metrics = {
        "fault": {
            "accuracy": float(fault_report["accuracy"]),
            "f1_macro": float(fault_report["macro avg"]["f1-score"]),
        },
        "operational_status": {
            "accuracy": float(status_report["accuracy"]),
            "f1_macro": float(status_report["macro avg"]["f1-score"]),
        },
    }

    return TrainingArtifacts(
        fault_model=fault_pipeline,
        status_model=status_pipeline,
        status_encoder_classes=status_categories,
        feature_columns=feature_columns,
        metrics=metrics,
    )


def save_artifacts(artifacts: TrainingArtifacts, output_dir: Path) -> None:
    """Persist trained models and metadata to disk."""

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifacts.fault_model, output_dir / "fault_classifier.joblib")
    joblib.dump(artifacts.status_model, output_dir / "status_classifier.joblib")
    joblib.dump(artifacts.status_encoder_classes, output_dir / "status_classes.npy")
    joblib.dump(artifacts.feature_columns, output_dir / "feature_columns.joblib")
    joblib.dump(artifacts.metrics, output_dir / "metrics.joblib")


__all__ = ["train_models", "save_artifacts", "TrainingArtifacts"]

"""Label engineering utilities."""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from .config import FaultLabelConfig, OperationalStatusConfig


def _evaluate_condition(frame: pd.DataFrame, condition: str) -> pd.Series:
    """Evaluate a pandas expression in a restricted namespace.

    The expression is evaluated via :func:`eval` so that complex boolean logic
    (e.g. string contains, null checks) can be expressed declaratively in the
    configuration file. Only the dataframe columns, :mod:`numpy` and
    :mod:`pandas` namespaces are exposed to the expression.
    """

    local_scope = {column: frame[column] for column in frame.columns}
    local_scope.update({"np": np, "pd": pd})
    return eval(condition, {"__builtins__": {}}, local_scope)


def _combine_conditions(frame: pd.DataFrame, conditions: Iterable[str]) -> pd.Series:
    mask = pd.Series(False, index=frame.index)
    for condition in conditions:
        if not condition:
            continue
        mask = mask | _evaluate_condition(frame, condition)
    return mask


def build_fault_labels(frame: pd.DataFrame, config: FaultLabelConfig) -> pd.DataFrame:
    """Create a binary fault label based on configured conditions."""

    positive_mask = _combine_conditions(frame, config.positive_conditions)
    negative_mask = _combine_conditions(frame, config.negative_conditions)

    labels = np.where(positive_mask, config.positive_value, config.negative_value)
    labels = np.where(negative_mask, config.negative_value, labels)

    frame = frame.copy()
    frame[config.column_name] = labels
    return frame


def build_operational_status(
    frame: pd.DataFrame, config: OperationalStatusConfig
) -> pd.DataFrame:
    """Create a categorical operational status column from configured rules."""

    status_values = pd.Series(config.fallback, index=frame.index, dtype="object")

    for rule in config.rules:
        mask = _evaluate_condition(frame, rule.condition)
        status_values = status_values.mask(mask, other=rule.name)

    frame = frame.copy()
    frame[config.column_name] = status_values
    return frame


__all__ = [
    "build_fault_labels",
    "build_operational_status",
]

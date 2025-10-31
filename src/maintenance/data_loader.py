"""Dataset loading utilities."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from .config import DatasetConfig


SUPPORTED_EXTENSIONS = {".csv", ".parquet"}


def _resolve_paths(path: Path) -> Iterable[Path]:
    if path.is_dir():
        for child in path.iterdir():
            if child.suffix.lower() in SUPPORTED_EXTENSIONS:
                yield child
    else:
        yield path


def load_dataset(config: DatasetConfig) -> pd.DataFrame:
    """Load the dataset specified by the configuration."""

    paths = list(_resolve_paths(config.path))
    if not paths:
        raise FileNotFoundError(
            f"No data files found at {config.path}. Supported extensions: {SUPPORTED_EXTENSIONS}."
        )

    frames = []
    for path in sorted(paths):
        if path.suffix.lower() == ".csv":
            frames.append(pd.read_csv(path, parse_dates=config.parse_dates or None))
        elif path.suffix.lower() == ".parquet":
            frames.append(pd.read_parquet(path))
        else:
            raise ValueError(f"Unsupported file extension: {path.suffix}")

    if not frames:
        raise ValueError("No frames were loaded from the dataset configuration.")

    return pd.concat(frames, ignore_index=True)


__all__ = ["load_dataset"]

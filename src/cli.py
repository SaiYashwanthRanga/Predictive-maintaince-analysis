"""Command line interface for the predictive maintenance project."""
from __future__ import annotations

import argparse
from pathlib import Path

from maintenance.pipeline import run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train predictive maintenance models")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to the YAML configuration file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("models"),
        help="Directory where trained models and metrics will be stored.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifacts = run_pipeline(args.config, args.output_dir)
    print("Training completed. Metrics:")
    for name, values in artifacts.metrics.items():
        print(f"  {name}: accuracy={values['accuracy']:.3f}, f1_macro={values['f1_macro']:.3f}")


if __name__ == "__main__":
    main()

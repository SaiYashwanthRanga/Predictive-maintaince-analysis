# Predictive Maintenance Analysis

This repository provides an end-to-end workflow for building predictive maintenance models on the [NGAFID aviation maintenance dataset](https://www.kaggle.com/datasets/hooong/aviation-maintenance-dataset-from-the-ngafid). The pipeline ingests raw flight sensor data, engineers temporal features, labels fault conditions and operational statuses, and trains machine learning models to anticipate maintenance events.

## Project structure

```
.
├── config/                  # YAML configuration for the pipeline
├── data/                    # Place raw dataset files here (ignored by git)
├── src/
│   ├── cli.py               # Command-line entry point
│   └── maintenance/
│       ├── config.py        # Configuration dataclasses
│       ├── data_loader.py   # Dataset ingestion helpers
│       ├── feature_engineering.py
│       ├── labeling.py      # Fault & operational status labeling
│       ├── model.py         # Training utilities
│       └── pipeline.py      # Orchestrates the workflow
└── tests/                   # Pytest-based unit tests
```

## Getting started

1. **Download the dataset:**
   Retrieve the dataset from Kaggle and extract the CSV (or Parquet) files into `data/`. Update `config/default_config.yaml` if your file names or column structure differ from the example configuration.

2. **Create a virtual environment and install dependencies:**

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Train the models:**

   ```bash
   python -m src.cli --config config/default_config.yaml --output-dir models
   ```

   The command prints model metrics and saves the trained estimators plus metadata to the `models/` directory.

4. **Customize labeling and features:**
   - Edit `config/default_config.yaml` to adjust how faults and operational statuses are derived.
   - Update rolling window sizes or difference features to better reflect the aircraft and sensor characteristics.

## Tests

Unit tests cover the labeling and feature engineering helpers. Run them with:

```bash
pytest
```

## Notes

- The pipeline automatically handles mixed numeric/categorical inputs and produces both binary fault predictions and multi-class operational status predictions.
- Because Kaggle access requires manual authentication, dataset downloads are intentionally kept out of scope for this repository.

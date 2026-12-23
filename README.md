# applied-ml-pipeline

End-to-end house price prediction pipeline (Ames Housing dataset) built with
[ZenML](https://zenml.io) for orchestration and [MLflow](https://mlflow.org) for experiment
tracking and model deployment.

The project is built incrementally, one section at a time: data ingestion, EDA, missing values,
feature engineering, outlier detection, model building, evaluation, and deployment.

## Requirements

- Python 3.12 (see `.python-version`)
- [uv](https://docs.astral.sh/uv/)

## Setup

```bash
uv sync
uv run pre-commit install
```

## Commands

```bash
uv run applied-ml-pipeline        # run the CLI
uv run pytest                     # run tests
uv run ruff check . && uv run ruff format --check .
uv run pre-commit run --all-files
```

## Workflow

Every change follows `Issue → Branch → Commits → PR → CI → Squash-merge`.
Branches are named `<type>/<issue#>-<short-kebab-name>`.

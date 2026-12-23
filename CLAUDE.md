# CLAUDE.md

## Project overview

House price prediction pipeline on the Ames Housing dataset. ZenML orchestrates the steps,
MLflow tracks experiments and serves the model.

Architecture (target):
- `src/applied_ml_pipeline/` holds the core logic (ingestion, missing values, feature engineering,
  outlier detection, splitting, model building, evaluation), built with Strategy, Template Method
  and Factory patterns.
- ZenML `steps` wrap that logic; `pipelines` compose the steps (training and deployment).
- Run scripts start the training pipeline, deployment, and a sample prediction.

## How this project is built (important)

This is a learning project that follows a video course section by section.
- The finished reference code lives in `source/`. It is git-ignored and read-only: never edit it,
  never commit it.
- **Do not write new code on your own.** Only port a section from `source/` when asked, and
  only that section. Keep the port close to the original, adapted to the code standards below.
- Each section is one task: issue, branch, PR, CI, squash-merge.

## Repository structure

```
src/applied_ml_pipeline/   package code
tests/                     pytest tests
.github/workflows/ci.yml   CI (lint, tests, CLI smoke run)
source/                    reference course code (ignored)
```

## Commands

```bash
uv sync                               # install dependencies
uv run applied-ml-pipeline            # run the CLI
uv run pytest                         # tests
uv run ruff check . && uv run ruff format --check .
uv run pre-commit run --all-files
```

## Workflow

`Issue → Branch → Small commits → PR (Closes #n) → CI → Squash-merge → Delete branch → Pull master`

- Default branch: `master`. Branch name: `<type>/<issue#>-<short-kebab-name>`.
- Issues: explanation, label, checklist, acceptance criteria.
- Commits: Conventional Commits (`feat:`, `fix:`, `chore:`, `docs:`, `refactor:`, `test:`,
  `ci:`, `build:`), subject (+ optional body) only, no trailers, each commit leaves the repo
  working.
- PRs: conventional title; body with Summary, Changes, How to test, `Closes #<n>`.
- One task at a time.

### Approved task groups

None yet.

## Code standards

- Small, single-purpose functions with type hints on parameters and return values.
- Minimal comments: a one-line docstring only when it adds something the name does not say;
  no docstrings that restate the name, no comments inside functions unless the logic is tricky.
- Design patterns only when they solve a real problem.
- `logging` in library code; `print` only for CLI output.
- Configuration over hard-coding (paths, parameters, URLs from config or env vars).
- Ruff for lint and format, line length 100.

## Error handling

- Catch specific exceptions at boundaries (files, parsing, network, config) and retry, wrap, or
  log with context.
- Raise domain exceptions from a project base exception, chained with `raise ... from err`.
- Let unexpected errors reach the entry point. Never swallow errors.

## Testing

- Every new piece of logic gets tests; mock external services (MLflow server, ZenML stack).
- Use small in-memory DataFrames as fixtures, not the real dataset.

## Dependencies and CI

- Check the dependency supports the project's Python version before adding it; never change the
  Python version silently.
- Add with `uv add` / `uv add --dev`; commit `uv.lock`.
- Pin GitHub Actions to a full commit SHA with a version comment.

## Security

- Secrets only in `.env` (ignored); keep `.env.example` current.
- Never commit data dumps, `mlruns/`, or model binaries.

## No attribution

Never mention AI tools or assistants in commits, PRs, issues, code, comments, or docs.

## Decision log

- Default branch is `master`.
- uv for env and dependencies, ruff for lint and format, pytest for tests.
- Python 3.12: newest version supported by ZenML, MLflow and scikit-learn together.
- pandas pinned below 3 so the course code keeps its behavior (pandas 3 changes text dtypes).
- Third-party deprecation warnings are filtered in pytest by exact message and source module only.

## Open decisions

None.

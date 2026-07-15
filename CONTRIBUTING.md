# Contributing to trackflow

Thanks for your interest in contributing!

## Development Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
```

## Running Tests

```bash
pytest
```

## Code Style

- Type hints are required on all public functions/methods.
- Run `ruff check .` and `black .` before committing.
- Run `mypy trackflow` to check types.

## Adding a Plugin

Framework, metric, artifact, and callback plugins are added by implementing the
corresponding abstract base class in `trackflow/plugins/base.py` and registering
via entry points in `pyproject.toml` under `[project.entry-points."trackflow.plugins"]`.

## Commit Convention

Use conventional commits: `feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `chore:`.

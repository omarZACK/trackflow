# trackflow

Framework-agnostic MLflow experiment tracking with zero boilerplate.

## Features

- Single `ExperimentTracker` facade over MLflow: params, metrics, models, artifacts, plots
- Auto-detects model framework (sklearn, PyTorch, XGBoost, TensorFlow/Keras, Transformers) for `log_model()`
- Auto-instrumentation via `tracker.watch(model)` for supported frameworks
- Accepts params from dicts, dataclasses, Pydantic models, OmegaConf/Hydra configs, or argparse namespaces
- Automatic hardware, environment, and Git metadata capture per run
- Callback system for run/epoch/step lifecycle hooks
- Third-party plugin system via `setuptools` entry points -- extend without forking

## Quick start

```python
from trackflow import ExperimentTracker

tracker = ExperimentTracker(
    experiment_name="Car Price Prediction",
    tracking_uri="sqlite:///mlflow.db",
)

with tracker.start_run(run_name="baseline"):
    tracker.log_params({"lr": 0.01, "batch_size": 32})
    tracker.log_metric("rmse", 2.31)
    tracker.log_model(model)
```

## Project layout

```
trackflow/
    core/          # ExperimentTracker, RunContext, config, registry, exceptions
    models/        # Model auto-detection + MLflow flavor logging (sklearn, torch, etc.)
    frameworks/    # Framework auto-instrumentation adapters for tracker.watch()
    params/        # Parameter extraction (dict, dataclass, pydantic, omegaconf, argparse)
    callbacks/     # Lifecycle callback base + dispatcher + built-ins
    artifacts/     # File/plot artifact logging + content-hash versioning
    metrics/       # Metric logging helpers (prefixed batches, classification reports)
    plugins/       # Third-party plugin discovery via entry points
    hardware/      # CPU/GPU detection and snapshotting
    environment/   # Python env + Git metadata capture
    mlflow_backend/ # Thin MLflow client wrapper
tests/
    unit/          # Unit tests, mirrored by domain
    integration/   # Integration tests against a real MLflow backend
```

## Development

```bash
pip install -e ".[dev]"
pytest tests/unit -v
```

## Extending trackflow

Add support for a new framework, param source, or artifact type by subclassing the relevant
`Abstract*` base class and registering an instance into `GlobalRegistry`, or by shipping a
separate pip package that declares a `trackflow.plugins` entry point -- see
`trackflow/plugins/loader.py` for details.
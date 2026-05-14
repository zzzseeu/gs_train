# gs-train Data Interface Decoupling Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a backward-compatible data reader dispatch layer so `gs-train` can evolve from package-side data construction toward project-generated training-ready inputs.

**Architecture:** Keep existing `gs_train.data` dataclasses and legacy loaders stable. Add `gs_train.readers` as the new dispatch boundary, route `runners.py` and `tune.py` through it, then add tests proving old configs still work and new `data.format` dispatch works.

**Tech Stack:** Python 3.10+, pandas, numpy, pytest, existing `gs_train` package modules.

---

## File Structure

- Create `gs_train/readers.py`: reader dispatch functions and data config validation.
- Modify `gs_train/runners.py`: call `read_data_bundle(config["data"])` for training and tuning.
- Modify `gs_train/tune.py`: add config-based grid search entry point while preserving the existing path-based function.
- Create `tests/test_readers.py`: unit tests for dispatch and legacy compatibility.
- Create or modify `tests/test_runners_reader_dispatch.py`: integration-style test that `run_from_config` uses the dispatcher without breaking legacy config.

## Task 1: Add Reader Dispatcher

**Files:**
- Create: `gs_train/readers.py`
- Test: `tests/test_readers.py`

- [ ] **Step 1: Write failing tests for reader dispatch**

Create `tests/test_readers.py`:

```python
from pathlib import Path

import pandas as pd

from gs_train.readers import infer_data_format, read_data_bundle


def write_csv(path: Path, rows: list[dict]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def test_infer_data_format_defaults_to_legacy_feature_label() -> None:
    config = {
        "train_features": "train.csv",
        "test_features": "test.csv",
        "labels": "labels.csv",
    }

    assert infer_data_format(config) == "legacy_feature_label"


def test_read_data_bundle_legacy_feature_label(tmp_path: Path) -> None:
    train_features = tmp_path / "train_features.csv"
    test_features = tmp_path / "test_features.csv"
    labels = tmp_path / "labels.csv"

    write_csv(train_features, [{"sample": "s1", "f1": 1.0}, {"sample": "s2", "f1": 2.0}])
    write_csv(test_features, [{"sample": "s3", "f1": 3.0}])
    write_csv(
        labels,
        [
            {"sample": "s1", "value": 10.0},
            {"sample": "s2", "value": 20.0},
            {"sample": "s3", "value": 30.0},
        ],
    )

    bundle = read_data_bundle(
        {
            "format": "legacy_feature_label",
            "train_features": train_features,
            "test_features": test_features,
            "labels": labels,
        }
    )

    assert bundle.train.samples.tolist() == ["s1", "s2"]
    assert bundle.test.samples.tolist() == ["s3"]
    assert bundle.train.feature_names == ["f1"]
    assert bundle.test.feature_names == ["f1"]


def test_read_data_bundle_rejects_unknown_format() -> None:
    try:
        read_data_bundle({"format": "unknown"})
    except ValueError as exc:
        assert "Unsupported data format" in str(exc)
    else:
        raise AssertionError("Expected unsupported format to raise ValueError")
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
pytest tests/test_readers.py -q
```

Expected:

```text
ModuleNotFoundError: No module named 'gs_train.readers'
```

- [ ] **Step 3: Implement `gs_train/readers.py`**

Create `gs_train/readers.py`:

```python
from __future__ import annotations

from pathlib import Path
from typing import Any

from gs_train.data import DataBundle, MultitaskGXEDataBundle, load_data_bundle

LEGACY_FEATURE_LABEL = "legacy_feature_label"
SUPPORTED_DATA_FORMATS = {LEGACY_FEATURE_LABEL}


def infer_data_format(data_config: dict[str, Any]) -> str:
    explicit = data_config.get("format")
    if explicit:
        return str(explicit)

    legacy_keys = {"train_features", "test_features", "labels"}
    if legacy_keys.issubset(data_config):
        return LEGACY_FEATURE_LABEL

    raise ValueError(
        "Unable to infer data format. Set data.format explicitly. "
        f"Supported formats: {sorted(SUPPORTED_DATA_FORMATS)}"
    )


def _require_keys(data_config: dict[str, Any], keys: set[str], data_format: str) -> None:
    missing = sorted(key for key in keys if key not in data_config)
    if missing:
        raise ValueError(f"Missing required data keys for {data_format}: {missing}")


def read_data_bundle(data_config: dict[str, Any]) -> DataBundle | MultitaskGXEDataBundle:
    data_format = infer_data_format(data_config)
    if data_format == LEGACY_FEATURE_LABEL:
        _require_keys(data_config, {"train_features", "test_features", "labels"}, data_format)
        return load_data_bundle(
            train_feature_path=Path(data_config["train_features"]),
            test_feature_path=Path(data_config["test_features"]),
            label_path=Path(data_config["labels"]),
        )

    raise ValueError(
        f"Unsupported data format: {data_format}. "
        f"Supported formats: {sorted(SUPPORTED_DATA_FORMATS)}"
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
pytest tests/test_readers.py -q
```

Expected:

```text
3 passed
```

## Task 2: Route Runner Through Reader Dispatcher

**Files:**
- Modify: `gs_train/runners.py`
- Test: `tests/test_runners_reader_dispatch.py`

- [ ] **Step 1: Write failing runner dispatch test**

Create `tests/test_runners_reader_dispatch.py`:

```python
from pathlib import Path

import pandas as pd

from gs_train.runners import run_from_config


def write_csv(path: Path, rows: list[dict]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def test_run_from_config_accepts_legacy_data_without_format(tmp_path: Path) -> None:
    train_features = tmp_path / "train_features.csv"
    test_features = tmp_path / "test_features.csv"
    labels = tmp_path / "labels.csv"
    output_dir = tmp_path / "run"

    write_csv(train_features, [{"sample": "s1", "f1": 1.0}, {"sample": "s2", "f1": 2.0}])
    write_csv(test_features, [{"sample": "s3", "f1": 3.0}, {"sample": "s4", "f1": 4.0}])
    write_csv(
        labels,
        [
            {"sample": "s1", "value": 1.0},
            {"sample": "s2", "value": 2.0},
            {"sample": "s3", "value": 3.0},
            {"sample": "s4", "value": 4.0},
        ],
    )

    summary = run_from_config(
        {
            "task": {"type": "ml", "model": "rrblup"},
            "data": {
                "train_features": str(train_features),
                "test_features": str(test_features),
                "labels": str(labels),
            },
            "model": {"params": {}},
            "runtime": {"seed": 1},
            "output": {"dir": str(output_dir)},
            "tuning": {"enabled": False},
        }
    )

    assert summary["model"] == "rrblup"
    assert summary["train_size"] == 2
    assert summary["test_size"] == 2
```

- [ ] **Step 2: Run the runner test**

Run:

```bash
pytest tests/test_runners_reader_dispatch.py -q
```

Expected before implementation may fail because dependency `pyrrblup` is missing in the base environment. If so, run it in the intended model environment or replace this test with a monkeypatch-based reader dispatch test before committing.

- [ ] **Step 3: Modify `gs_train/runners.py`**

Replace the final single-task data load:

```python
from gs_train.data import load_data_bundle

data = load_data_bundle(
    train_feature_path=data_paths["train_features"],
    test_feature_path=data_paths["test_features"],
    label_path=data_paths["labels"],
)
```

with:

```python
from gs_train.readers import read_data_bundle

data = read_data_bundle(data_paths)
```

For tuning, keep old behavior in this task unless Task 3 is implemented immediately after.

- [ ] **Step 4: Run reader and runner tests**

Run:

```bash
pytest tests/test_readers.py tests/test_runners_reader_dispatch.py -q
```

Expected:

```text
tests/test_readers.py passes
tests/test_runners_reader_dispatch.py passes in an environment with rrblup dependency, or is adapted to monkeypatch trainer_factory_by_task
```

## Task 3: Add Config-Based Tuning Data Load

**Files:**
- Modify: `gs_train/tune.py`
- Modify: `gs_train/runners.py`
- Test: `tests/test_readers.py`

- [ ] **Step 1: Add a dispatch-level test using explicit format**

Append to `tests/test_readers.py`:

```python
def test_read_data_bundle_legacy_infers_without_format(tmp_path: Path) -> None:
    train_features = tmp_path / "train_features.csv"
    test_features = tmp_path / "test_features.csv"
    labels = tmp_path / "labels.csv"

    write_csv(train_features, [{"sample": "s1", "f1": 1.0}])
    write_csv(test_features, [{"sample": "s2", "f1": 2.0}])
    write_csv(labels, [{"sample": "s1", "value": 1.0}, {"sample": "s2", "value": 2.0}])

    bundle = read_data_bundle(
        {
            "train_features": train_features,
            "test_features": test_features,
            "labels": labels,
        }
    )

    assert bundle.train.samples.tolist() == ["s1"]
    assert bundle.test.samples.tolist() == ["s2"]
```

- [ ] **Step 2: Implement `run_grid_search_from_config`**

In `gs_train/tune.py`, add:

```python
def run_grid_search_from_config(
    model_name: str,
    data_config: dict,
    output_dir: str | Path,
    param_grid: dict,
    trainer_factory,
    random_state: int,
    ray_num_cpus: int | None = None,
    ray_num_gpus: int | None = None,
    resources_per_trial: dict | None = None,
    max_concurrent_trials: int | None = None,
) -> dict:
    from gs_train.readers import read_data_bundle

    data = read_data_bundle(data_config)
    return _run_grid_search_with_data(
        model_name=model_name,
        data=data,
        output_dir=output_dir,
        param_grid=param_grid,
        trainer_factory=trainer_factory,
        random_state=random_state,
        ray_num_cpus=ray_num_cpus,
        ray_num_gpus=ray_num_gpus,
        resources_per_trial=resources_per_trial,
        max_concurrent_trials=max_concurrent_trials,
    )
```

Then extract the body of current `run_grid_search(...)` after data loading into:

```python
def _run_grid_search_with_data(...):
    ...
```

Keep existing `run_grid_search(...)` by having it load legacy paths and call `_run_grid_search_with_data(...)`.

- [ ] **Step 3: Update `gs_train/runners.py` tuning path**

Replace:

```python
from gs_train.tune import run_grid_search

summary = run_grid_search(
    model_name=model_name,
    train_feature_path=data_paths["train_features"],
    test_feature_path=data_paths["test_features"],
    label_path=data_paths["labels"],
    ...
)
```

with:

```python
from gs_train.tune import run_grid_search_from_config

summary = run_grid_search_from_config(
    model_name=model_name,
    data_config=data_paths,
    ...
)
```

- [ ] **Step 4: Run non-Ray tests**

Run:

```bash
pytest tests/test_readers.py -q
```

Expected:

```text
4 passed
```

Ray-dependent tuning behavior should be verified in an environment where `ray[tune]` is installed.

## Task 4: Update Continuity And Validate Syntax

**Files:**
- Modify: `CONTINUITY.md`
- Possibly modify: `PROJECT_CONTEXT.md`
- Possibly modify: `AGENTS.md`

- [ ] **Step 1: Run syntax checks**

Run:

```bash
python -m py_compile gs_train/readers.py gs_train/runners.py gs_train/tune.py
```

Expected:

```text
no output, exit code 0
```

- [ ] **Step 2: Run available tests**

Run:

```bash
pytest tests/test_readers.py -q
```

Expected:

```text
all reader tests pass
```

- [ ] **Step 3: Update `CONTINUITY.md`**

Add:

```markdown
- Added data interface decoupling design and implementation plan.
- Implemented first compatibility reader dispatcher if code tasks were executed.
- Legacy `data.train_features + data.test_features + data.labels` remains supported.
```

- [ ] **Step 4: Commit if this repository is under git**

Run:

```bash
git status --short
git add CONTINUITY.md PROJECT_CONTEXT.md AGENTS.md docs/superpowers/specs/2026-05-14-gs-train-data-interface-decoupling-design.md docs/superpowers/plans/2026-05-14-gs-train-data-interface-decoupling.md gs_train/readers.py gs_train/runners.py gs_train/tune.py tests/test_readers.py tests/test_runners_reader_dispatch.py
git commit -m "feat: add gs-train data reader dispatch"
```

Expected:

```text
commit succeeds if git repository metadata exists
```

If the directory is not a git repository, skip commit and report that no commit was created.

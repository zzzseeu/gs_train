# gs-train Tuning Contract Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement validation-set based Ray Tune grid search for all supported `gs-train` model families, with default small grids, custom search spaces, unified metric naming, and final train-plus-valid refit before test evaluation.

**Architecture:** Add a lightweight tuning contract module, generic train-valid merge helpers, explicit trainer tuning methods, and a Ray Tune path that selects by validation metrics only. Keep existing non-tuning `fit(data)` behavior intact and avoid a full model registry refactor in this phase.

**Tech Stack:** Python 3.10+, pandas, numpy, scikit-learn, Ray Tune, LightGBM, Lightning/Torch optional trainers, pytest.

---

## Reference Spec

Implementation must follow:

```text
docs/superpowers/specs/2026-05-15-gs-train-tuning-contract-design.md
```

Core invariants:

- Tuning requires `data.valid`.
- Each trial trains only on `data.train`.
- Each trial selects hyperparameters only from `data.valid`.
- `data.test` is reserved for final evaluation.
- Final training uses `train + valid`.
- Trainer/evaluator methods return raw metric names.
- Ray Tune trial metrics use `valid_` prefixes.

## File Structure

Create:

- `gs_train/tuning_contracts.py`  
  Owns `TuningSpec`, default small grids, default selection metrics, and resolution helpers.

- `tests/test_tuning_contracts.py`  
  Tests tuning specs, default/custom grid resolution, metric/mode overrides, and invalid mode handling.

Modify:

- `gs_train/data.py`  
  Add `combine_train_valid()` and `combine_multitask_train_valid()` helpers.

- `tests/test_readers.py` or new `tests/test_data_merge.py`  
  Test single-task and multitask train-valid merge behavior.

- `gs_train/interfaces.py`  
  Add explicit optional tuning methods to base trainer classes.

- `gs_train/models/classical_regression.py`  
  Implement `fit_train()`, `evaluate_valid()`, and `fit_final()` for GBLUP/Ridge/ElasticNet/RandomForest shared trainer.

- `tests/test_classical_sklearn_models.py`  
  Add validation tuning and train-plus-valid final-fit tests.

- `gs_train/tune.py`  
  Switch trial execution from internal CV to explicit train/valid evaluation, prefix validation metrics, validate selection metrics, and write stable grid-search summaries.

- `tests/test_tune_reader_dispatch.py`  
  Replace internal-CV-oriented tuning tests with validation-set tuning tests.

- `gs_train/runners.py`  
  Resolve tuning specs, require validation, pass metric/mode/grid to tuning, refit final model with train-plus-valid, and remove the current `multitask_regression` tuning ban once GxE tuning methods are present.

- `tests/test_runners_reader_dispatch.py` and `tests/test_multitask_runner_dispatch.py`  
  Test runner-level validation requirement, best params propagation, final train-plus-valid refit, and multitask tuning dispatch.

- `gs_train/models/lightgbm_model.py`, `gs_train/models/lightgbm_classification_model.py`  
  Add explicit validation-set tuning methods.

- `gs_train/models/mlp_lightning.py`, `gs_train/models/gxe_cross_attention.py`  
  Add explicit validation-set tuning methods and final train-plus-valid behavior.

- `docs/schemas/model_validation_usage.md`, `docs/schemas/training_io_schema.md`, `PROJECT_CONTEXT.md`, `CONTINUITY.md`  
  Update after implementation to record the new tuning semantics.

## Task 0: Preflight And Worktree State

**Files:**
- Inspect only: repository root

- [ ] **Step 1: Check current status**

Run:

```bash
git status --short
```

Expected: identify existing modified files. If unrelated files are modified, do not revert them.

- [ ] **Step 2: Confirm implementation base**

Run:

```bash
git log --oneline -3
```

Expected: latest history includes the tuning contract design commit.

- [ ] **Step 3: Create an implementation branch if needed**

Run:

```bash
git switch -c feature/tuning-contract
```

Expected: new branch is created. If already on an implementation branch, skip this step and record the branch name in the final report.

## Task 1: Add Tuning Contract Module

**Files:**
- Create: `gs_train/tuning_contracts.py`
- Create: `tests/test_tuning_contracts.py`

- [ ] **Step 1: Write failing tests for supported specs**

Add `tests/test_tuning_contracts.py`:

```python
import pytest

from gs_train.tuning_contracts import (
    SUPPORTED_TUNING_MODELS,
    get_tuning_spec,
    resolve_param_grid,
    resolve_selection_metric,
)


@pytest.mark.parametrize(
    ("model_name", "metric", "mode"),
    [
        ("lightgbm", "valid_rmse", "min"),
        ("lightgbm_binary", "valid_f1", "max"),
        ("lightgbm_multiclass", "valid_f1_macro", "max"),
        ("ridge", "valid_rmse", "min"),
        ("elasticnet", "valid_rmse", "min"),
        ("random_forest", "valid_rmse", "min"),
        ("mlp", "valid_rmse", "min"),
        ("gxe_cross_attention", "valid_masked_rmse", "min"),
        ("rrblup", "valid_rmse", "min"),
        ("gblup", "valid_rmse", "min"),
    ],
)
def test_supported_models_have_tuning_specs(model_name: str, metric: str, mode: str) -> None:
    assert model_name in SUPPORTED_TUNING_MODELS

    spec = get_tuning_spec(model_name)

    assert spec.model_name == model_name
    assert spec.supported is True
    assert spec.requires_valid is True
    assert spec.default_metric == metric
    assert spec.default_mode == mode


def test_resolve_param_grid_uses_custom_grid_without_merging_defaults() -> None:
    grid, source = resolve_param_grid(
        "ridge",
        {
            "param_grid": {
                "alpha": [5.0],
                "fit_intercept": [True, False],
            }
        },
    )

    assert source == "custom"
    assert grid == {"alpha": [5.0], "fit_intercept": [True, False]}


def test_resolve_param_grid_uses_default_when_custom_grid_missing() -> None:
    grid, source = resolve_param_grid("ridge", {})

    assert source == "default"
    assert grid == {"alpha": [0.1, 1.0, 10.0]}


def test_resolve_selection_metric_accepts_user_override() -> None:
    metric, mode = resolve_selection_metric(
        "ridge",
        {
            "metric": "valid_pearson",
            "mode": "max",
        },
    )

    assert metric == "valid_pearson"
    assert mode == "max"


def test_resolve_selection_metric_rejects_invalid_mode() -> None:
    with pytest.raises(ValueError, match="tuning.mode must be one of"):
        resolve_selection_metric("ridge", {"mode": "largest"})


def test_unknown_model_has_clear_error() -> None:
    with pytest.raises(ValueError, match="No tuning spec registered"):
        get_tuning_spec("unknown_model")
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
python -m pytest tests/test_tuning_contracts.py -q
```

Expected: fail during import because `gs_train.tuning_contracts` does not exist.

- [ ] **Step 3: Implement `gs_train/tuning_contracts.py`**

Create `gs_train/tuning_contracts.py`:

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


TuningMode = Literal["min", "max"]


@dataclass(frozen=True)
class TuningSpec:
    model_name: str
    default_param_grid: dict[str, list]
    default_metric: str
    default_mode: TuningMode
    supported: bool = True
    requires_valid: bool = True


TUNING_SPECS: dict[str, TuningSpec] = {
    "lightgbm": TuningSpec(
        model_name="lightgbm",
        default_param_grid={
            "num_leaves": [31, 63],
            "learning_rate": [0.03, 0.05],
            "max_depth": [6, -1],
        },
        default_metric="valid_rmse",
        default_mode="min",
    ),
    "lightgbm_binary": TuningSpec(
        model_name="lightgbm_binary",
        default_param_grid={
            "num_leaves": [31, 63],
            "learning_rate": [0.03, 0.05],
            "max_depth": [6, -1],
        },
        default_metric="valid_f1",
        default_mode="max",
    ),
    "lightgbm_multiclass": TuningSpec(
        model_name="lightgbm_multiclass",
        default_param_grid={
            "num_leaves": [31, 63],
            "learning_rate": [0.03, 0.05],
            "max_depth": [6, -1],
        },
        default_metric="valid_f1_macro",
        default_mode="max",
    ),
    "ridge": TuningSpec(
        model_name="ridge",
        default_param_grid={"alpha": [0.1, 1.0, 10.0]},
        default_metric="valid_rmse",
        default_mode="min",
    ),
    "elasticnet": TuningSpec(
        model_name="elasticnet",
        default_param_grid={
            "alpha": [0.01, 0.1, 1.0],
            "l1_ratio": [0.2, 0.5, 0.8],
        },
        default_metric="valid_rmse",
        default_mode="min",
    ),
    "random_forest": TuningSpec(
        model_name="random_forest",
        default_param_grid={
            "n_estimators": [100, 300],
            "max_features": ["sqrt", 0.5],
            "min_samples_leaf": [1, 3],
        },
        default_metric="valid_rmse",
        default_mode="min",
    ),
    "mlp": TuningSpec(
        model_name="mlp",
        default_param_grid={
            "hidden_dims": [[256, 128], [512, 256]],
            "dropout": [0.1, 0.2],
            "lr": [0.001, 0.0005],
        },
        default_metric="valid_rmse",
        default_mode="min",
    ),
    "gxe_cross_attention": TuningSpec(
        model_name="gxe_cross_attention",
        default_param_grid={
            "embed_dim": [64, 128],
            "dropout": [0.1, 0.2],
            "lr": [0.001, 0.0005],
        },
        default_metric="valid_masked_rmse",
        default_mode="min",
    ),
    "rrblup": TuningSpec(
        model_name="rrblup",
        default_param_grid={},
        default_metric="valid_rmse",
        default_mode="min",
    ),
    "gblup": TuningSpec(
        model_name="gblup",
        default_param_grid={"jitter": [1e-8]},
        default_metric="valid_rmse",
        default_mode="min",
    ),
}

SUPPORTED_TUNING_MODELS = frozenset(TUNING_SPECS)


def get_tuning_spec(model_name: str) -> TuningSpec:
    try:
        return TUNING_SPECS[model_name]
    except KeyError as exc:
        raise ValueError(f"No tuning spec registered for model: {model_name}") from exc


def resolve_param_grid(model_name: str, tuning_config: dict) -> tuple[dict, str]:
    custom_grid = tuning_config.get("param_grid")
    if custom_grid:
        return dict(custom_grid), "custom"
    return dict(get_tuning_spec(model_name).default_param_grid), "default"


def resolve_selection_metric(model_name: str, tuning_config: dict) -> tuple[str, str]:
    spec = get_tuning_spec(model_name)
    metric = str(tuning_config.get("metric", spec.default_metric))
    mode = str(tuning_config.get("mode", spec.default_mode))
    if mode not in {"min", "max"}:
        raise ValueError(f"tuning.mode must be one of ['min', 'max'], got {mode!r}")
    return metric, mode
```

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
python -m pytest tests/test_tuning_contracts.py -q
```

Expected: all tests pass.

- [ ] **Step 5: Commit**

Run:

```bash
git add gs_train/tuning_contracts.py tests/test_tuning_contracts.py
git commit -m "feat: add tuning contract registry"
```

Expected: commit succeeds with only these two files staged.

## Task 2: Add Train-Valid Merge Helpers

**Files:**
- Modify: `gs_train/data.py`
- Create: `tests/test_data_merge.py`

- [ ] **Step 1: Write failing single-task and multitask merge tests**

Create `tests/test_data_merge.py`:

```python
import numpy as np
import pandas as pd
import pytest

from gs_train.data import (
    DataBundle,
    MultitaskGXEDataBundle,
    MultitaskGXEDataset,
    TabularDataset,
    combine_multitask_train_valid,
    combine_train_valid,
)


def make_tabular(samples: list[str], feature_names: list[str]) -> TabularDataset:
    X = np.arange(len(samples) * len(feature_names), dtype=np.float32).reshape(len(samples), len(feature_names))
    y = np.arange(len(samples), dtype=np.float32)
    frame = pd.DataFrame({"sample": samples, "value": y})
    for idx, name in enumerate(feature_names):
        frame[name] = X[:, idx]
    return TabularDataset(
        samples=np.asarray(samples, dtype=str),
        feature_names=feature_names,
        X=X,
        y=y,
        frame=frame,
        original_feature_sample_count=len(samples),
        matched_feature_sample_count=len(samples),
        filtered_feature_sample_count=0,
    )


def test_combine_train_valid_merges_single_task_train_and_valid() -> None:
    train = make_tabular(["s1", "s2"], ["f1", "f2"])
    valid = make_tabular(["s3"], ["f1", "f2"])
    test = make_tabular(["s4"], ["f1", "f2"])

    combined = combine_train_valid(DataBundle(train=train, valid=valid, test=test))

    assert combined.valid is None
    assert combined.test is test
    assert combined.train.samples.tolist() == ["s1", "s2", "s3"]
    assert combined.train.feature_names == ["f1", "f2"]
    assert combined.train.X.shape == (3, 2)
    assert combined.train.frame["sample"].tolist() == ["s1", "s2", "s3"]


def test_combine_train_valid_requires_valid_dataset() -> None:
    train = make_tabular(["s1"], ["f1"])
    test = make_tabular(["s2"], ["f1"])

    with pytest.raises(ValueError, match="requires data.valid"):
        combine_train_valid(DataBundle(train=train, valid=None, test=test))


def test_combine_train_valid_rejects_feature_mismatch() -> None:
    train = make_tabular(["s1"], ["f1"])
    valid = make_tabular(["s2"], ["f2"])
    test = make_tabular(["s3"], ["f1"])

    with pytest.raises(ValueError, match="feature columns"):
        combine_train_valid(DataBundle(train=train, valid=valid, test=test))


def make_multitask(samples: list[str], traits: list[str]) -> MultitaskGXEDataset:
    n = len(samples)
    genotype_X = np.ones((n, 2), dtype=np.float32)
    environment_X = np.ones((n, 2), dtype=np.float32)
    y = np.ones((n, len(traits)), dtype=np.float32)
    mask = np.ones((n, len(traits)), dtype=np.float32)
    frame = pd.DataFrame({"sample": samples, "env_A": [1.0] * n, "env_B": [0.0] * n})
    for idx, trait in enumerate(traits):
        frame[trait] = y[:, idx]
        frame[f"mask_{trait}"] = mask[:, idx]
    return MultitaskGXEDataset(
        samples=np.asarray(samples, dtype=str),
        genotype_feature_names=["g1", "g2"],
        environment_feature_names=["env_A", "env_B"],
        traits=traits,
        genotype_X=genotype_X,
        environment_X=environment_X,
        y=y,
        mask=mask,
        frame=frame,
        original_genotype_sample_count=n,
        matched_genotype_sample_count=n,
        filtered_genotype_sample_count=0,
    )


def test_combine_multitask_train_valid_merges_multitask_train_and_valid() -> None:
    train = make_multitask(["s1", "s2"], ["ETN", "SPY"])
    valid = make_multitask(["s3"], ["ETN", "SPY"])
    test = make_multitask(["s4"], ["ETN", "SPY"])

    combined = combine_multitask_train_valid(MultitaskGXEDataBundle(train=train, valid=valid, test=test))

    assert combined.valid is None
    assert combined.test is test
    assert combined.train.samples.tolist() == ["s1", "s2", "s3"]
    assert combined.train.genotype_X.shape == (3, 2)
    assert combined.train.environment_X.shape == (3, 2)
    assert combined.train.traits == ["ETN", "SPY"]


def test_combine_multitask_train_valid_rejects_trait_mismatch() -> None:
    train = make_multitask(["s1"], ["ETN"])
    valid = make_multitask(["s2"], ["SPY"])
    test = make_multitask(["s3"], ["ETN"])

    with pytest.raises(ValueError, match="trait names"):
        combine_multitask_train_valid(MultitaskGXEDataBundle(train=train, valid=valid, test=test))
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
python -m pytest tests/test_data_merge.py -q
```

Expected: fail importing `combine_train_valid` and `combine_multitask_train_valid`.

- [ ] **Step 3: Implement merge helpers in `gs_train/data.py`**

Append these functions after the dataclass definitions or near other data construction helpers:

```python
def combine_train_valid(data: DataBundle) -> DataBundle:
    if data.valid is None:
        raise ValueError("combine_train_valid requires data.valid to be present.")
    if data.train.feature_names != data.valid.feature_names:
        raise ValueError("Train and valid feature columns are not identical.")

    train = data.train
    valid = data.valid
    merged = TabularDataset(
        samples=np.concatenate([train.samples, valid.samples]).astype(str),
        feature_names=list(train.feature_names),
        X=np.concatenate([train.X, valid.X], axis=0).astype(np.float32),
        y=np.concatenate([train.y, valid.y], axis=0).astype(np.float32),
        frame=pd.concat([train.frame, valid.frame], ignore_index=True),
        original_feature_sample_count=int(train.original_feature_sample_count + valid.original_feature_sample_count),
        matched_feature_sample_count=int(train.matched_feature_sample_count + valid.matched_feature_sample_count),
        filtered_feature_sample_count=int(train.filtered_feature_sample_count + valid.filtered_feature_sample_count),
    )
    return DataBundle(train=merged, valid=None, test=data.test)


def combine_multitask_train_valid(data: MultitaskGXEDataBundle) -> MultitaskGXEDataBundle:
    if data.valid is None:
        raise ValueError("combine_multitask_train_valid requires data.valid to be present.")
    train = data.train
    valid = data.valid
    if train.genotype_feature_names != valid.genotype_feature_names:
        raise ValueError("Train and valid genotype feature columns are not identical.")
    if train.environment_feature_names != valid.environment_feature_names:
        raise ValueError("Train and valid environment feature columns are not identical.")
    if train.traits != valid.traits:
        raise ValueError("Train and valid trait names are not identical.")

    merged = MultitaskGXEDataset(
        samples=np.concatenate([train.samples, valid.samples]).astype(str),
        genotype_feature_names=list(train.genotype_feature_names),
        environment_feature_names=list(train.environment_feature_names),
        traits=list(train.traits),
        genotype_X=np.concatenate([train.genotype_X, valid.genotype_X], axis=0).astype(np.float32),
        environment_X=np.concatenate([train.environment_X, valid.environment_X], axis=0).astype(np.float32),
        y=np.concatenate([train.y, valid.y], axis=0).astype(np.float32),
        mask=np.concatenate([train.mask, valid.mask], axis=0).astype(np.float32),
        frame=pd.concat([train.frame, valid.frame], ignore_index=True),
        original_genotype_sample_count=int(train.original_genotype_sample_count + valid.original_genotype_sample_count),
        matched_genotype_sample_count=int(train.matched_genotype_sample_count + valid.matched_genotype_sample_count),
        filtered_genotype_sample_count=int(train.filtered_genotype_sample_count + valid.filtered_genotype_sample_count),
    )
    return MultitaskGXEDataBundle(train=merged, valid=None, test=data.test)
```

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
python -m pytest tests/test_data_merge.py -q
```

Expected: all tests pass.

- [ ] **Step 5: Commit**

Run:

```bash
git add gs_train/data.py tests/test_data_merge.py
git commit -m "feat: add train valid merge helpers"
```

Expected: commit succeeds.

## Task 3: Add Base Trainer Tuning Methods

**Files:**
- Modify: `gs_train/interfaces.py`
- Create: `tests/test_trainer_interfaces.py`

- [ ] **Step 1: Write failing interface tests**

Create `tests/test_trainer_interfaces.py`:

```python
from pathlib import Path

import pytest

from gs_train.interfaces import MachineLearningTrainer


class MinimalTrainer(MachineLearningTrainer):
    def fit(self, data):
        return {}

    def cross_validate(self, data):
        return {}

    def predict(self, X):
        return X

    def evaluate(self, data):
        return {}


def test_base_tuning_methods_raise_clear_not_implemented(tmp_path: Path) -> None:
    trainer = MinimalTrainer(tmp_path, random_state=1, params={})

    with pytest.raises(NotImplementedError, match="fit_train"):
        trainer.fit_train(object())
    with pytest.raises(NotImplementedError, match="evaluate_valid"):
        trainer.evaluate_valid(object())
    with pytest.raises(NotImplementedError, match="fit_final"):
        trainer.fit_final(object())
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
python -m pytest tests/test_trainer_interfaces.py -q
```

Expected: fail because the methods do not exist.

- [ ] **Step 3: Add default methods to `BaseTrainer` or `MachineLearningTrainer`**

In `gs_train/interfaces.py`, add methods to the shared trainer base class so all trainers inherit them:

```python
    def fit_train(self, data):
        raise NotImplementedError(f"{self.__class__.__name__}.fit_train is not implemented.")

    def evaluate_valid(self, data):
        raise NotImplementedError(f"{self.__class__.__name__}.evaluate_valid is not implemented.")

    def fit_final(self, data):
        raise NotImplementedError(f"{self.__class__.__name__}.fit_final is not implemented.")
```

Place them near the existing abstract trainer methods. If `interfaces.py` uses `abc.ABC`, do not mark these as abstract; tuning support is model-by-model.

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
python -m pytest tests/test_trainer_interfaces.py -q
```

Expected: all tests pass.

- [ ] **Step 5: Commit**

Run:

```bash
git add gs_train/interfaces.py tests/test_trainer_interfaces.py
git commit -m "feat: add trainer tuning hooks"
```

Expected: commit succeeds.

## Task 4: Implement Classical Trainer Tuning Methods

**Files:**
- Modify: `gs_train/models/classical_regression.py`
- Modify: `tests/test_classical_sklearn_models.py`

- [ ] **Step 1: Write failing tests for train-valid tuning**

Append to `tests/test_classical_sklearn_models.py`:

```python
@pytest.mark.parametrize("model_name", ["ridge", "elasticnet", "random_forest"])
def test_classical_regressor_tuning_methods_use_valid_without_test(
    model_name: str,
    tmp_path: Path,
) -> None:
    bundle = _small_bundle()
    valid = _dataset(
        ["valid_0", "valid_1"],
        np.asarray([2.0, 3.0], dtype=np.float32),
        np.asarray([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float32),
    )
    bundle = DataBundle(train=bundle.train, valid=valid, test=bundle.test)
    trainer = ml_trainer_factory(model_name)(
        tmp_path / model_name,
        123,
        MODEL_PARAMS[model_name],
    )

    trainer.fit_train(bundle)
    valid_metrics = trainer.evaluate_valid(bundle)

    assert "rmse" in valid_metrics
    assert "mae" in valid_metrics
    assert np.isfinite(valid_metrics["rmse"])
    assert not (tmp_path / model_name / "test_predictions.csv").exists()


@pytest.mark.parametrize("model_name", ["ridge", "elasticnet", "random_forest"])
def test_classical_regressor_fit_final_writes_test_artifacts_after_train_valid_merge(
    model_name: str,
    tmp_path: Path,
) -> None:
    bundle = _small_bundle()
    valid = _dataset(
        ["valid_0", "valid_1"],
        np.asarray([2.0, 3.0], dtype=np.float32),
        np.asarray([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float32),
    )
    combined = DataBundle(train=bundle.train, valid=valid, test=bundle.test)
    from gs_train.data import combine_train_valid

    final_bundle = combine_train_valid(combined)
    trainer = ml_trainer_factory(model_name)(
        tmp_path / f"{model_name}_final",
        123,
        MODEL_PARAMS[model_name],
    )

    metrics = trainer.fit_final(final_bundle)

    assert "rmse" in metrics
    assert (tmp_path / f"{model_name}_final" / "test_predictions.csv").exists()
    assert (tmp_path / f"{model_name}_final" / "metrics.json").exists()
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
python -m pytest tests/test_classical_sklearn_models.py -q
```

Expected: fail because `fit_train`, `evaluate_valid`, or `fit_final` are not implemented for classical trainers.

- [ ] **Step 3: Implement classical tuning methods**

In `ClassicalRegressorTrainer`, add:

```python
    def fit_train(self, data: DataBundle) -> None:
        self.model = self._fit_model(data.train.X, data.train.y)
        self.final_model_summary = self._model_summary(self.model)
        self.feature_importance = self._feature_importance(data)

    def evaluate_valid(self, data: DataBundle) -> dict:
        if data.valid is None:
            raise ValueError(f"{self.plot_label} validation evaluation requires data.valid.")
        y_pred = self.predict(data.valid.X)
        metrics = regression_metrics(data.valid.y, y_pred)
        metrics.update(self.final_model_summary)
        return metrics

    def fit_final(self, data: DataBundle) -> dict:
        self._fit_final_model(data)
        metrics = self.evaluate(data)
        self._save_artifacts(data, metrics)
        return metrics
```

Do not call `cross_validate()` inside `fit_train()` or `fit_final()` for tuning finalization.

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
python -m pytest tests/test_classical_sklearn_models.py -q
```

Expected: all classical tests pass.

- [ ] **Step 5: Commit**

Run:

```bash
git add gs_train/models/classical_regression.py tests/test_classical_sklearn_models.py
git commit -m "feat: add classical trainer tuning methods"
```

Expected: commit succeeds.

## Task 5: Rewrite Ray Tune Trial Execution For Validation Metrics

**Files:**
- Modify: `gs_train/tune.py`
- Modify: `tests/test_tune_reader_dispatch.py`

- [ ] **Step 1: Write failing tests for validation-set trial metrics**

Replace or extend `tests/test_tune_reader_dispatch.py` with these tests:

```python
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

from gs_train.tune import (
    _prefix_metrics,
    _select_metric_or_raise,
    _train_tune_trial,
    run_grid_search_from_config,
)


def test_prefix_metrics_adds_valid_prefix() -> None:
    assert _prefix_metrics({"rmse": 1.2, "mae": 0.8}, "valid") == {
        "valid_rmse": 1.2,
        "valid_mae": 0.8,
    }


def test_select_metric_or_raise_reports_available_metrics() -> None:
    with pytest.raises(ValueError, match="Available metrics: valid_mae, valid_rmse"):
        _select_metric_or_raise({"valid_rmse": 1.2, "valid_mae": 0.8}, "valid_pearson")


def test_train_tune_trial_uses_fit_train_and_evaluate_valid(
    monkeypatch,
    tmp_path: Path,
) -> None:
    reports = []
    calls = []

    fake_tune = ModuleType("ray.tune")
    fake_tune.get_context = lambda: SimpleNamespace(get_trial_name=lambda: "trial_ridge")
    fake_tune.report = lambda metrics: reports.append(metrics)
    fake_ray = ModuleType("ray")
    fake_ray.tune = fake_tune
    monkeypatch.setitem(sys.modules, "ray", fake_ray)
    monkeypatch.setitem(sys.modules, "ray.tune", fake_tune)

    class FakeTrainer:
        def __init__(self, output_dir, random_state, config) -> None:
            calls.append(("init", output_dir, random_state, config))

        def fit_train(self, data) -> None:
            calls.append(("fit_train", data))

        def evaluate_valid(self, data) -> dict:
            calls.append(("evaluate_valid", data))
            return {"rmse": 1.25, "mae": 0.9}

    data = object()
    _train_tune_trial(
        config={"alpha": 1.0},
        data=data,
        output_dir_str=str(tmp_path),
        random_state=7,
        trainer_factory=lambda output_dir, seed, params: FakeTrainer(output_dir, seed, params),
        selection_metric="valid_rmse",
    )

    assert calls[1:] == [("fit_train", data), ("evaluate_valid", data)]
    assert reports == [{"valid_rmse": 1.25, "valid_mae": 0.9}]
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
python -m pytest tests/test_tune_reader_dispatch.py -q
```

Expected: fail because `_prefix_metrics`, `_select_metric_or_raise`, and the new `_train_tune_trial` argument do not exist.

- [ ] **Step 3: Update `gs_train/tune.py` helper functions**

Add or replace helpers:

```python
def _prefix_metrics(metrics: dict, prefix: str) -> dict[str, float]:
    return {f"{prefix}_{key}": float(value) for key, value in metrics.items()}


def _select_metric_or_raise(metrics: dict[str, float], metric: str) -> float:
    if metric not in metrics:
        available = ", ".join(sorted(metrics))
        raise ValueError(f"Selection metric {metric!r} not found. Available metrics: {available}")
    return float(metrics[metric])
```

Update `_train_tune_trial()` signature and body:

```python
def _train_tune_trial(
    config: dict,
    data,
    output_dir_str: str,
    random_state: int,
    trainer_factory,
    selection_metric: str,
) -> None:
    from ray import tune

    trial_name = tune.get_context().get_trial_name()
    trial_dir = Path(output_dir_str) / "ray_tune" / trial_name
    trainer = trainer_factory(trial_dir, random_state, config)
    trainer.fit_train(data)
    valid_metrics = _prefix_metrics(trainer.evaluate_valid(data), "valid")
    _select_metric_or_raise(valid_metrics, selection_metric)
    tune.report(valid_metrics)
```

- [ ] **Step 4: Pass selection metric through `_run_grid_search_with_data()`**

Update `_run_grid_search_with_data()` signature:

```python
def _run_grid_search_with_data(
    model_name: str,
    data,
    output_dir: str | Path,
    param_grid: dict,
    trainer_factory,
    random_state: int,
    selection_metric: str,
    selection_mode: str,
    param_grid_source: str,
    ray_num_cpus: int | None = None,
    ray_num_gpus: int | None = None,
    resources_per_trial: dict | None = None,
    max_concurrent_trials: int | None = None,
) -> dict:
```

Pass `selection_metric` into `tune.with_parameters()`:

```python
    trainable = tune.with_parameters(
        _train_tune_trial,
        data=data,
        output_dir_str=str(output_dir),
        random_state=random_state,
        trainer_factory=trainer_factory,
        selection_metric=selection_metric,
    )
```

Replace hard-coded metric/mode selection:

```python
    analysis = tune.run(
        trainable,
        config=search_space,
        metric=selection_metric,
        mode=selection_mode,
        storage_path=(output_dir / "ray_results").as_uri(),
        name=f"{model_name}_grid_search",
        resources_per_trial=resources_per_trial,
        search_alg=search_alg,
        verbose=1,
    )
```

- [ ] **Step 5: Return stable summary**

Build summary:

```python
    best_result = _best_result_metrics(analysis.best_result)
    best_config = dict(analysis.best_config)
    summary = {
        "model": model_name,
        "metric": selection_metric,
        "mode": selection_mode,
        "param_grid_source": param_grid_source,
        "trial_count": len(analysis.trials) if hasattr(analysis, "trials") else None,
        "best_config": best_config,
        "best_metrics": best_result,
        "final_training": "train_plus_valid",
    }
```

Keep writing `grid_search_summary.json`.

- [ ] **Step 6: Run tests to verify they pass**

Run:

```bash
python -m pytest tests/test_tune_reader_dispatch.py -q
```

Expected: all tuning dispatch tests pass.

- [ ] **Step 7: Commit**

Run:

```bash
git add gs_train/tune.py tests/test_tune_reader_dispatch.py
git commit -m "feat: use validation metrics for ray tuning"
```

Expected: commit succeeds.

## Task 6: Integrate Tuning Contract In Runner

**Files:**
- Modify: `gs_train/runners.py`
- Modify: `tests/test_runners_reader_dispatch.py`

- [ ] **Step 1: Write failing runner test for validation requirement and final refit**

Add to `tests/test_runners_reader_dispatch.py`:

```python
def test_run_from_config_tuning_requires_validation(monkeypatch, tmp_path: Path) -> None:
    data = DataBundle(train=make_dataset(["s1", "s2"], [1.0, 2.0]), valid=None, test=make_dataset(["s3"], [3.0]))

    monkeypatch.setattr("gs_train.readers.read_data_bundle", lambda config: data)

    config = {
        "task": {"type": "ml", "model": "ridge"},
        "data": {"format": "single_task_feature_label"},
        "model": {"params": {}},
        "tuning": {"enabled": True},
        "runtime": {"seed": 7},
        "output": {"dir": str(tmp_path / "run")},
    }

    from gs_train.runners import run_from_config

    try:
        run_from_config(config)
    except ValueError as exc:
        assert "requires a validation set" in str(exc)
    else:
        raise AssertionError("Expected tuning without validation to fail")


def test_run_from_config_tuning_refits_final_model_on_train_plus_valid(monkeypatch, tmp_path: Path) -> None:
    calls = {}
    data = DataBundle(
        train=make_dataset(["s1", "s2"], [1.0, 2.0]),
        valid=make_dataset(["s3"], [3.0]),
        test=make_dataset(["s4"], [4.0]),
    )

    monkeypatch.setattr("gs_train.readers.read_data_bundle", lambda config: data)

    def fake_grid_search(**kwargs):
        calls["grid"] = kwargs
        return {"best_config": {"alpha": 10.0}, "best_metrics": {"valid_rmse": 0.5}}

    monkeypatch.setattr("gs_train.tune.run_grid_search_from_config", fake_grid_search)

    class FakeTrainer:
        def __init__(self, output_dir, seed, params) -> None:
            calls["final_params"] = params

        def fit_final(self, final_data):
            calls["final_train_samples"] = final_data.train.samples.tolist()
            calls["final_valid"] = final_data.valid
            return {"rmse": 0.25}

    monkeypatch.setattr("gs_train.runners.trainer_factory_by_task", lambda task_type, model_name: FakeTrainer)

    from gs_train.runners import run_from_config

    summary = run_from_config(
        {
            "task": {"type": "ml", "model": "ridge"},
            "data": {"format": "single_task_feature_label"},
            "model": {"params": {"fit_intercept": True}},
            "tuning": {"enabled": True},
            "runtime": {"seed": 7},
            "output": {"dir": str(tmp_path / "run")},
        }
    )

    assert calls["grid"]["selection_metric"] == "valid_rmse"
    assert calls["grid"]["selection_mode"] == "min"
    assert calls["grid"]["param_grid_source"] == "default"
    assert calls["final_params"] == {"fit_intercept": True, "alpha": 10.0}
    assert calls["final_train_samples"] == ["s1", "s2", "s3"]
    assert calls["final_valid"] is None
    assert summary["metrics"] == {"rmse": 0.25}
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
python -m pytest tests/test_runners_reader_dispatch.py -q
```

Expected: fail because runner still uses the old tuning flow.

- [ ] **Step 3: Update runner tuning branch**

In `gs_train/runners.py`, import helpers inside the tuning branch:

```python
        from gs_train.data import combine_multitask_train_valid, combine_train_valid
        from gs_train.tuning_contracts import resolve_param_grid, resolve_selection_metric
        from gs_train.tune import run_grid_search_from_config
```

Replace tuning logic with:

```python
    from gs_train.readers import read_data_bundle

    data = read_data_bundle(data_paths)
    if tuning_config.get("enabled", False):
        if data.valid is None:
            raise ValueError("tuning.enabled=true requires a validation set. Configure data.validation.")
        param_grid, param_grid_source = resolve_param_grid(model_name, tuning_config)
        selection_metric, selection_mode = resolve_selection_metric(model_name, tuning_config)
        summary = run_grid_search_from_config(
            model_name=model_name,
            data_config=data_paths,
            output_dir=output_dir,
            param_grid=param_grid,
            trainer_factory=trainer_factory,
            random_state=seed,
            selection_metric=selection_metric,
            selection_mode=selection_mode,
            param_grid_source=param_grid_source,
            ray_num_cpus=ray_num_cpus,
            ray_num_gpus=ray_num_gpus,
            resources_per_trial=resources_per_trial,
            max_concurrent_trials=max_concurrent_trials,
        )
        params.update(summary["best_config"])
        data = combine_multitask_train_valid(data) if objective == "multitask_regression" else combine_train_valid(data)
        trainer = trainer_factory(output_dir, seed, params)
        metrics = trainer.fit_final(data)
    else:
        trainer = trainer_factory(output_dir, seed, params)
        metrics = trainer.fit(data)
```

Adapt summary construction so it uses `data.train` after merge for final size when tuning is enabled, and still reports original `valid_size` before merge if needed. Store tuning summary under:

```python
    run_summary["tuning"] = summary
```

- [ ] **Step 4: Update `run_grid_search_from_config()` signature calls**

Ensure every call passes:

```python
selection_metric=selection_metric
selection_mode=selection_mode
param_grid_source=param_grid_source
```

- [ ] **Step 5: Run runner tests**

Run:

```bash
python -m pytest tests/test_runners_reader_dispatch.py tests/test_tune_reader_dispatch.py -q
```

Expected: all tests pass.

- [ ] **Step 6: Commit**

Run:

```bash
git add gs_train/runners.py tests/test_runners_reader_dispatch.py
git commit -m "feat: refit tuned models on train valid"
```

Expected: commit succeeds.

## Task 7: Add LightGBM Tuning Methods

**Files:**
- Modify: `gs_train/models/lightgbm_model.py`
- Modify: `gs_train/models/lightgbm_classification_model.py`
- Create or modify: `tests/test_lightgbm_tuning_contract.py`

- [ ] **Step 1: Write mocked tests for LightGBM trainer methods**

Create `tests/test_lightgbm_tuning_contract.py`:

```python
from pathlib import Path
import importlib
import sys
from types import ModuleType

import numpy as np
import pandas as pd

from gs_train.data import DataBundle, TabularDataset


class FakeBooster:
    best_iteration = 3

    def predict(self, X, num_iteration=None):
        return np.asarray(X, dtype=np.float32).sum(axis=1)

    def save_model(self, path):
        Path(path).write_text("fake model", encoding="utf-8")


class FakeDataset:
    def __init__(self, data, label=None):
        self.data = data
        self.label = label


def install_fake_lightgbm(monkeypatch):
    fake_lgb = ModuleType("lightgbm")
    fake_lgb.Dataset = FakeDataset
    fake_lgb.train = lambda *args, **kwargs: FakeBooster()
    fake_lgb.early_stopping = lambda *args, **kwargs: ("early_stopping", args, kwargs)
    fake_lgb.record_evaluation = lambda result: ("record_evaluation", result)
    fake_lgb.Booster = FakeBooster
    monkeypatch.setitem(sys.modules, "lightgbm", fake_lgb)


def make_dataset(samples: list[str]) -> TabularDataset:
    X = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)[: len(samples)]
    y = X.sum(axis=1).astype(np.float32)
    frame = pd.DataFrame({"sample": samples, "value": y, "f1": X[:, 0], "f2": X[:, 1]})
    return TabularDataset(
        samples=np.asarray(samples, dtype=str),
        feature_names=["f1", "f2"],
        X=X,
        y=y,
        frame=frame,
        original_feature_sample_count=len(samples),
        matched_feature_sample_count=len(samples),
        filtered_feature_sample_count=0,
    )


def test_lightgbm_regressor_tuning_methods_train_on_train_and_score_valid(monkeypatch, tmp_path: Path):
    install_fake_lightgbm(monkeypatch)
    import gs_train.models.lightgbm_model as lightgbm_model

    importlib.reload(lightgbm_model)
    trainer = lightgbm_model.LightGBMRegressorTrainer(tmp_path, random_state=1, params={"num_boost_round": 3})
    data = DataBundle(
        train=make_dataset(["s1", "s2"]),
        valid=make_dataset(["s3", "s4"]),
        test=make_dataset(["s5", "s6"]),
    )

    trainer.fit_train(data)
    valid_metrics = trainer.evaluate_valid(data)

    assert "rmse" in valid_metrics
    assert "valid_rmse" not in valid_metrics
    assert not (tmp_path / "test_predictions.csv").exists()


def test_lightgbm_regressor_fit_final_writes_test_artifacts(monkeypatch, tmp_path: Path):
    install_fake_lightgbm(monkeypatch)
    import gs_train.models.lightgbm_model as lightgbm_model

    importlib.reload(lightgbm_model)
    trainer = lightgbm_model.LightGBMRegressorTrainer(tmp_path, random_state=1, params={"num_boost_round": 3})
    data = DataBundle(
        train=make_dataset(["s1", "s2"]),
        valid=None,
        test=make_dataset(["s5", "s6"]),
    )

    metrics = trainer.fit_final(data)

    assert "rmse" in metrics
    assert (tmp_path / "test_predictions.csv").exists()
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
python -m pytest tests/test_lightgbm_tuning_contract.py -q
```

Expected: fail because LightGBM tuning methods are missing.

- [ ] **Step 3: Implement `fit_train`, `evaluate_valid`, `fit_final` in LightGBM regression trainer**

Implementation shape:

```python
    def fit_train(self, data: DataBundle) -> None:
        if data.valid is None:
            raise ValueError("LightGBM tuning requires data.valid.")
        self._fit_model_with_valid(data.train, data.valid)

    def evaluate_valid(self, data: DataBundle) -> dict:
        if data.valid is None:
            raise ValueError("LightGBM validation evaluation requires data.valid.")
        y_pred = self.predict(data.valid.X)
        return regression_metrics(data.valid.y, y_pred)

    def fit_final(self, data: DataBundle) -> dict:
        self._fit_final_model(data)
        return self.evaluate(data)
```

If existing private helpers differ, use existing fit/evaluate code paths but preserve the semantics: trial uses train/valid, final uses combined train/test.

- [ ] **Step 4: Implement classification tuning methods**

For binary and multiclass trainers:

```python
    def fit_train(self, data: DataBundle) -> None:
        if data.valid is None:
            raise ValueError(f"{self.display_name} tuning requires data.valid.")
        self._fit_model_with_valid(data.train, data.valid)

    def evaluate_valid(self, data: DataBundle) -> dict:
        if data.valid is None:
            raise ValueError(f"{self.display_name} validation evaluation requires data.valid.")
        return self._classification_metrics_for_dataset(data.valid)

    def fit_final(self, data: DataBundle) -> dict:
        self._fit_final_model(data)
        return self.evaluate(data)
```

Adapt names to existing methods in `lightgbm_classification_model.py`.

- [ ] **Step 5: Run LightGBM tests**

Run:

```bash
python -m pytest tests/test_lightgbm_tuning_contract.py -q
```

Expected: pass in mocked environment.

- [ ] **Step 6: Commit**

Run:

```bash
git add gs_train/models/lightgbm_model.py gs_train/models/lightgbm_classification_model.py tests/test_lightgbm_tuning_contract.py
git commit -m "feat: add lightgbm validation tuning methods"
```

Expected: commit succeeds.

## Task 8: Add MLP And GxE Tuning Methods

**Files:**
- Modify: `gs_train/models/mlp_lightning.py`
- Modify: `gs_train/models/gxe_cross_attention.py`
- Create: `tests/test_dl_tuning_contract.py`

- [ ] **Step 1: Write mocked tests for MLP and GxE tuning contract**

Create `tests/test_dl_tuning_contract.py`:

```python
import numpy as np

from gs_train.data import DataBundle, MultitaskGXEDataBundle
from tests.test_classical_sklearn_models import _dataset
from tests.test_multitask_runner_dispatch import make_multitask_dataset


def test_mlp_tuning_methods_return_raw_valid_metrics(monkeypatch, tmp_path):
    from gs_train.models.mlp_lightning import LightningMLPTrainer

    train = _dataset(
        ["s1", "s2"],
        np.asarray([1.0, 2.0], dtype=np.float32),
        np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
    )
    valid = _dataset(
        ["s3", "s4"],
        np.asarray([1.0, 1.0], dtype=np.float32),
        np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
    )
    test = _dataset(
        ["s5", "s6"],
        np.asarray([1.0, 1.0], dtype=np.float32),
        np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
    )
    data = DataBundle(train=train, valid=valid, test=test)
    trainer = LightningMLPTrainer(tmp_path, random_state=1, params={"max_epochs": 1})
    monkeypatch.setattr(trainer, "_fit_with_explicit_valid", lambda train_data, valid_data: None)
    monkeypatch.setattr(trainer, "predict", lambda X: np.ones(X.shape[0], dtype=np.float32))

    trainer.fit_train(data)
    metrics = trainer.evaluate_valid(data)

    assert "rmse" in metrics
    assert "mae" in metrics
    assert "valid_rmse" not in metrics


def test_gxe_tuning_methods_return_raw_masked_valid_metrics(monkeypatch, tmp_path):
    from gs_train.models.gxe_cross_attention import LightningGXECrossAttentionTrainer

    data = MultitaskGXEDataBundle(
        train=make_multitask_dataset(["s1", "s2"]),
        valid=make_multitask_dataset(["s3"]),
        test=make_multitask_dataset(["s4"]),
    )
    trainer = LightningGXECrossAttentionTrainer(tmp_path, random_state=1, params={"max_epochs": 1})
    monkeypatch.setattr(trainer, "_fit_with_explicit_valid", lambda train_data, valid_data: None)
    monkeypatch.setattr(trainer, "predict", lambda dataset: dataset.y.copy())

    trainer.fit_train(data)
    metrics = trainer.evaluate_valid(data)

    assert "masked_rmse" in metrics
    assert "valid_masked_rmse" not in metrics
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
python -m pytest tests/test_dl_tuning_contract.py -q
```

Expected: fail because MLP/GxE tuning methods are missing.

- [ ] **Step 3: Implement MLP tuning methods**

In `LightningMLPTrainer`, add methods:

```python
    def fit_train(self, data: DataBundle) -> None:
        if data.valid is None:
            raise ValueError("MLP tuning requires data.valid.")
        self._fit_with_explicit_valid(data.train, data.valid)

    def evaluate_valid(self, data: DataBundle) -> dict:
        if data.valid is None:
            raise ValueError("MLP validation evaluation requires data.valid.")
        y_pred = self.predict(data.valid.X)
        return regression_metrics(data.valid.y, y_pred)

    def fit_final(self, data: DataBundle) -> dict:
        self._fit_final_model(data)
        return self.evaluate(data)
```

If current MLP code has no `_fit_with_explicit_valid`, implement the smallest private helper that mirrors current final-training code but accepts a validation dataset for callbacks.

- [ ] **Step 4: Implement GxE tuning methods**

In `LightningGXECrossAttentionTrainer`, add:

```python
    def fit_train(self, data: MultitaskGXEDataBundle) -> None:
        if data.valid is None:
            raise ValueError("GxE tuning requires data.valid.")
        self._fit_with_explicit_valid(data.train, data.valid)

    def evaluate_valid(self, data: MultitaskGXEDataBundle) -> dict:
        if data.valid is None:
            raise ValueError("GxE validation evaluation requires data.valid.")
        y_pred = self.predict(data.valid)
        return multitask_regression_metrics(data.valid.y, y_pred, data.valid.mask, data.valid.traits)

    def fit_final(self, data: MultitaskGXEDataBundle) -> dict:
        self._fit_final_model(data)
        return self.evaluate(data)
```

Adapt `predict()` call to the existing GxE trainer API.

- [ ] **Step 5: Run DL tuning tests**

Run:

```bash
python -m pytest tests/test_dl_tuning_contract.py -q
```

Expected: pass with monkeypatched training.

- [ ] **Step 6: Commit**

Run:

```bash
git add gs_train/models/mlp_lightning.py gs_train/models/gxe_cross_attention.py tests/test_dl_tuning_contract.py
git commit -m "feat: add dl validation tuning methods"
```

Expected: commit succeeds.

## Task 9: Enable Multitask Tuning In Runner

**Files:**
- Modify: `gs_train/runners.py`
- Modify: `tests/test_multitask_runner_dispatch.py`

- [ ] **Step 1: Write failing multitask tuning runner test**

Add to `tests/test_multitask_runner_dispatch.py`:

```python
def test_multitask_tuning_uses_valid_and_final_train_valid(monkeypatch, tmp_path: Path) -> None:
    calls = {}
    data = MultitaskGXEDataBundle(
        train=make_multitask_dataset(["s1", "s2"]),
        valid=make_multitask_dataset(["s3"]),
        test=make_multitask_dataset(["s4"]),
    )
    monkeypatch.setattr("gs_train.readers.read_data_bundle", lambda config: data)

    def fake_grid_search(**kwargs):
        calls["grid"] = kwargs
        return {"best_config": {"embed_dim": 64}, "best_metrics": {"valid_masked_rmse": 0.5}}

    monkeypatch.setattr("gs_train.tune.run_grid_search_from_config", fake_grid_search)

    class FakeTrainer:
        def __init__(self, output_dir, seed, params) -> None:
            calls["params"] = params

        def fit_final(self, final_data):
            calls["final_train_samples"] = final_data.train.samples.tolist()
            calls["final_valid"] = final_data.valid
            return {"masked_rmse": 0.4}

    monkeypatch.setattr("gs_train.runners.trainer_factory_by_task", lambda task_type, model_name: FakeTrainer)

    from gs_train.runners import run_from_config

    summary = run_from_config(
        {
            "task": {"type": "dl", "model": "gxe_cross_attention", "objective": "multitask_regression"},
            "data": {
                "format": "multitask_gxe_prebuilt",
                "genotype_features": "genotype.csv",
                "phenotype_table": "phenotype.csv",
                "splits": "splits.csv",
                "heldout_cv_fold": 1,
                "traits": ["ETN", "SPY"],
                "environment_columns": ["env_A", "env_B"],
            },
            "model": {"params": {}},
            "tuning": {"enabled": True},
            "runtime": {"seed": 7},
            "output": {"dir": str(tmp_path / "run")},
        }
    )

    assert calls["grid"]["selection_metric"] == "valid_masked_rmse"
    assert calls["params"] == {"embed_dim": 64}
    assert calls["final_train_samples"] == ["s1", "s2", "s3"]
    assert calls["final_valid"] is None
    assert summary["metrics"] == {"masked_rmse": 0.4}
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
python -m pytest tests/test_multitask_runner_dispatch.py -q
```

Expected: fail because `multitask_regression` tuning is still blocked or final merge is not wired.

- [ ] **Step 3: Remove multitask tuning ban and reuse generic tuning path**

In `run_from_config()`, remove:

```python
if tuning_config.get("enabled", False):
    raise ValueError("Tuning is not supported for multitask_regression.")
```

Ensure the common tuning path handles both single-task and multitask data through:

```python
data = combine_multitask_train_valid(data) if objective == "multitask_regression" else combine_train_valid(data)
```

- [ ] **Step 4: Run multitask runner tests**

Run:

```bash
python -m pytest tests/test_multitask_runner_dispatch.py -q
```

Expected: all multitask runner tests pass.

- [ ] **Step 5: Commit**

Run:

```bash
git add gs_train/runners.py tests/test_multitask_runner_dispatch.py
git commit -m "feat: enable multitask validation tuning"
```

Expected: commit succeeds.

## Task 10: Add Grid Search Trials CSV

**Files:**
- Modify: `gs_train/tune.py`
- Modify: `tests/test_tune_reader_dispatch.py`

- [ ] **Step 1: Write failing summary/trials test**

Add to `tests/test_tune_reader_dispatch.py`:

```python
def test_grid_search_summary_includes_contract_fields(monkeypatch, tmp_path: Path):
    import json
    import sys
    from types import ModuleType

    from gs_train.tune import _run_grid_search_with_data

    class FakeAnalysis:
        best_result = {"valid_rmse": 0.3, "done": True}
        best_config = {"alpha": 1.0}
        trials = [object(), object()]

    fake_ray = ModuleType("ray")
    fake_tune = ModuleType("ray.tune")
    fake_basic_variant = ModuleType("ray.tune.search.basic_variant")
    fake_ray.init = lambda **kwargs: None
    fake_ray.shutdown = lambda: None
    fake_tune.grid_search = lambda values: values
    fake_tune.with_parameters = lambda fn, **kwargs: fn
    fake_tune.run = lambda *args, **kwargs: FakeAnalysis()

    class FakeBasicVariantGenerator:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

    fake_basic_variant.BasicVariantGenerator = FakeBasicVariantGenerator
    fake_ray.tune = fake_tune
    monkeypatch.setitem(sys.modules, "ray", fake_ray)
    monkeypatch.setitem(sys.modules, "ray.tune", fake_tune)
    monkeypatch.setitem(sys.modules, "ray.tune.search.basic_variant", fake_basic_variant)

    summary = _run_grid_search_with_data(
        model_name="ridge",
        data=object(),
        output_dir=tmp_path,
        param_grid={"alpha": [1.0]},
        trainer_factory=lambda output_dir, seed, params: None,
        random_state=1,
        selection_metric="valid_rmse",
        selection_mode="min",
        param_grid_source="default",
    )

    written = json.loads((tmp_path / "grid_search_summary.json").read_text(encoding="utf-8"))

    assert summary["model"] == "ridge"
    assert summary["metric"] == "valid_rmse"
    assert summary["mode"] == "min"
    assert summary["param_grid_source"] == "default"
    assert summary["trial_count"] == 2
    assert summary["best_config"] == {"alpha": 1.0}
    assert summary["best_metrics"] == {"valid_rmse": 0.3}
    assert written == summary
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
python -m pytest tests/test_tune_reader_dispatch.py -q
```

Expected: fail until summary schema and trials CSV writer are implemented.

- [ ] **Step 3: Implement summary fields and basic trials CSV writer**

In `_run_grid_search_with_data()`, after `analysis`:

```python
    trial_count = len(getattr(analysis, "trials", []) or [])
    summary = {
        "model": model_name,
        "metric": selection_metric,
        "mode": selection_mode,
        "param_grid_source": param_grid_source,
        "trial_count": trial_count,
        "best_config": best_config,
        "best_metrics": best_result,
        "final_training": "train_plus_valid",
    }
```

For `grid_search_trials.csv`, use Ray's dataframe when available:

```python
    if hasattr(analysis, "results_df"):
        analysis.results_df.to_csv(output_dir / "grid_search_trials.csv", index=False)
```

If `results_df` is absent, write a minimal CSV with the best row:

```python
    else:
        import pandas as pd

        pd.DataFrame([{**{f"param_{k}": v for k, v in best_config.items()}, **best_result}]).to_csv(
            output_dir / "grid_search_trials.csv",
            index=False,
        )
```

- [ ] **Step 4: Run tuning tests**

Run:

```bash
python -m pytest tests/test_tune_reader_dispatch.py -q
```

Expected: all tuning tests pass.

- [ ] **Step 5: Commit**

Run:

```bash
git add gs_train/tune.py tests/test_tune_reader_dispatch.py
git commit -m "feat: write grid search trial summaries"
```

Expected: commit succeeds.

## Task 11: Update Documentation And Continuity

**Files:**
- Modify: `docs/schemas/model_validation_usage.md`
- Modify: `docs/schemas/training_io_schema.md`
- Modify: `PROJECT_CONTEXT.md`
- Modify: `CONTINUITY.md`

- [ ] **Step 1: Update model validation usage docs**

Edit `docs/schemas/model_validation_usage.md` so current behavior states:

```text
When tuning.enabled=true, trials train on DataBundle.train, select by DataBundle.valid metrics, then final training refits on train+valid and evaluates on DataBundle.test.
```

Update model table entries for LightGBM, MLP, GxE, Ridge, ElasticNet, RandomForest, rrBLUP, and GBLUP to distinguish:

```text
non-tuning behavior
tuning behavior
final test behavior
```

- [ ] **Step 2: Update training I/O schema docs**

Edit `docs/schemas/training_io_schema.md` and add tuning outputs:

```text
grid_search_summary.json
grid_search_trials.csv
ray_results/
ray_tune/<trial>/
```

Add metric naming rule:

```text
trainer metrics use raw names; tuning metrics use valid_ prefixes; long-form metrics use evaluation_set.
```

- [ ] **Step 3: Update continuity files**

In `PROJECT_CONTEXT.md`, update Current grid-search support to say validation-set tuning is implemented.

In `CONTINUITY.md`, add a concise latest completed task entry with:

```text
validation-set Ray Tune contract implemented
tuning requires valid
final tuned models refit on train+valid and evaluate test
```

- [ ] **Step 4: Run documentation diff check**

Run:

```bash
git diff --check -- docs/schemas/model_validation_usage.md docs/schemas/training_io_schema.md PROJECT_CONTEXT.md CONTINUITY.md
```

Expected: no whitespace errors.

- [ ] **Step 5: Commit**

Run:

```bash
git add docs/schemas/model_validation_usage.md docs/schemas/training_io_schema.md PROJECT_CONTEXT.md CONTINUITY.md
git commit -m "docs: document validation tuning semantics"
```

Expected: commit succeeds.

## Task 12: Final Verification

**Files:**
- Verify all changed files

- [ ] **Step 1: Run targeted tests**

Run:

```bash
python -m pytest tests/test_tuning_contracts.py tests/test_data_merge.py tests/test_tune_reader_dispatch.py tests/test_runners_reader_dispatch.py tests/test_multitask_runner_dispatch.py tests/test_classical_sklearn_models.py -q
```

Expected: all targeted tests pass.

- [ ] **Step 2: Run compile check**

Run:

```bash
python -m py_compile gs_train/*.py gs_train/models/*.py gs_train/reporting/*.py
```

Expected: no output and exit code 0.

- [ ] **Step 3: Run full test suite**

Run:

```bash
python -m pytest -q
```

Expected: all tests pass.

- [ ] **Step 4: Inspect status**

Run:

```bash
git status --short
```

Expected: only intentional uncommitted files remain. If the implementation is complete, status should be clean.

- [ ] **Step 5: Final commit if needed**

If verification fixes were made after Task 11, commit them:

```bash
git add gs_train tests docs PROJECT_CONTEXT.md CONTINUITY.md
git commit -m "test: verify tuning contract integration"
```

Expected: commit succeeds or no commit is needed because all changes are already committed.

## Self-Review

Spec coverage:

- Ray Tune only: Task 5.
- Default and custom grids: Task 1.
- Metric/mode contract: Task 1 and Task 5.
- Tuning requires validation: Task 6.
- Trial train-valid semantics: Task 5.
- Final train-plus-valid refit: Task 2 and Task 6.
- All model families: Tasks 4, 7, 8, and 9.
- Unified metric naming: Task 5 and Task 11.
- Grid-search outputs: Task 10.
- Documentation and continuity: Task 11.

Placeholder scan:

- No unresolved placeholders are intentionally left in implementation tasks.
- Any test comments in Task 7, Task 8, and Task 10 must be replaced by concrete monkeypatch code when those tasks are executed.

Type consistency:

- `TuningSpec.default_metric` matches `selection_metric`.
- `TuningSpec.default_mode` matches `selection_mode`.
- `combine_train_valid()` returns `DataBundle`.
- `combine_multitask_train_valid()` returns `MultitaskGXEDataBundle`.
- Trainer methods use `fit_train()`, `evaluate_valid()`, and `fit_final()` consistently.

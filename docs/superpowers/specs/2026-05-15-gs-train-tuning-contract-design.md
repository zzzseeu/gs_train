# gs-train Tuning Contract Design

## Purpose

This document defines the next tuning contract for `gs-train`.

The goal is to support Ray Tune grid search across supported model families while keeping train, validation, and test semantics explicit:

1. Every trial trains only on `DataBundle.train`.
2. Every trial is selected using the same `DataBundle.valid`.
3. `DataBundle.test` is reserved for final evaluation only.
4. After selecting the best hyperparameters, the final model is trained on `train + valid` and evaluated once on `test`.

This replaces the current tuning behavior that primarily relies on trainer-internal CV summaries.

## Scope

In scope:

- Ray Tune as the only search backend.
- Default small grid spaces for supported models.
- User-defined `tuning.param_grid` that fully overrides the model default grid.
- User-defined `tuning.metric` and `tuning.mode`.
- Validation-set based selection for single-task and multitask models.
- Final train-plus-valid refit before test evaluation.
- Consistent metric naming across validation, test, JSON summaries, and long-form aggregation.

Out of scope for this phase:

- Local non-Ray search backend.
- Optuna or Bayesian optimization.
- Full model registry refactor.
- External-test evaluation command.
- Project-specific feature selection or label construction.

## Configuration Contract

Existing YAML structure remains valid:

```yaml
tuning:
  enabled: true
  param_grid:
    alpha: [0.1, 1.0, 10.0]
  metric: valid_rmse
  mode: min
  resources_per_trial:
    cpu: 2
  max_concurrent_trials: 4
```

Rules:

- If `tuning.param_grid` is provided and non-empty, it fully replaces the model default grid.
- If `tuning.param_grid` is absent or empty, `gs-train` uses the model default small grid.
- If `tuning.metric` is absent, `gs-train` uses the model default selection metric.
- If `tuning.mode` is absent, `gs-train` uses the model default selection mode.
- `tuning.mode` must be `min` or `max`.
- `tuning.enabled=true` requires a reader-produced validation set. If `DataBundle.valid` or `MultitaskGXEDataBundle.valid` is absent, the run fails with a clear error.

Recommended validation config:

```yaml
data:
  validation:
    method: random
    fraction: 0.2
    seed: 42
```

## Tuning Data Flow

For each task:

1. `run_from_config()` reads the data through `read_data_bundle(config["data"])`.
2. If tuning is enabled, the runner validates that `data.valid` exists.
3. Ray Tune expands the resolved parameter grid.
4. Each trial:
   - constructs a trainer with trial parameters,
   - trains only on `data.train`,
   - evaluates on `data.valid`,
   - reports validation metrics to Ray using `valid_` metric names.
5. Ray selects the best trial by `tuning.metric` and `tuning.mode`.
6. The runner merges `train + valid`.
7. The final trainer fits on `train + valid`.
8. Final metrics and predictions are written from evaluation on `data.test`.

`data.test` is never passed to trial selection logic.

## Tuning Spec

Add a lightweight tuning contract without doing a full model registry refactor.

Suggested module:

```text
gs_train/tuning_contracts.py
```

Suggested types:

```python
@dataclass(frozen=True)
class TuningSpec:
    model_name: str
    default_param_grid: dict[str, list]
    default_metric: str
    default_mode: Literal["min", "max"]
    supported: bool = True
    requires_valid: bool = True
```

Suggested functions:

```python
get_tuning_spec(model_name: str) -> TuningSpec
resolve_param_grid(model_name: str, tuning_config: dict) -> tuple[dict, str]
resolve_selection_metric(model_name: str, tuning_config: dict) -> tuple[str, str]
```

`resolve_param_grid()` returns the grid and source:

```text
custom
default
```

The initial implementation may keep trainer factories in `runners.py`; only tuning metadata moves into the tuning contract module.

## Supported Models

Officially supported for validation-set tuning:

```text
lightgbm
lightgbm_binary
lightgbm_multiclass
ridge
elasticnet
random_forest
mlp
gxe_cross_attention
```

Allowed but not emphasized:

```text
rrblup
gblup
```

For `rrblup` and `gblup`, tuning may run with a tiny or empty grid for interface consistency. They should not be the primary target of hyperparameter optimization.

## Default Small Grids

Default grids must be small enough for quick validation and CI-style smoke testing. Formal experiments should override them through `tuning.param_grid`.

Recommended defaults:

```yaml
ridge:
  alpha: [0.1, 1.0, 10.0]

elasticnet:
  alpha: [0.01, 0.1, 1.0]
  l1_ratio: [0.2, 0.5, 0.8]

random_forest:
  n_estimators: [100, 300]
  max_features: ["sqrt", 0.5]
  min_samples_leaf: [1, 3]

lightgbm:
  num_leaves: [31, 63]
  learning_rate: [0.03, 0.05]
  max_depth: [6, -1]

lightgbm_binary:
  num_leaves: [31, 63]
  learning_rate: [0.03, 0.05]
  max_depth: [6, -1]

lightgbm_multiclass:
  num_leaves: [31, 63]
  learning_rate: [0.03, 0.05]
  max_depth: [6, -1]

mlp:
  hidden_dims: [[256, 128], [512, 256]]
  dropout: [0.1, 0.2]
  lr: [0.001, 0.0005]

gxe_cross_attention:
  embed_dim: [64, 128]
  dropout: [0.1, 0.2]
  lr: [0.001, 0.0005]

rrblup: {}

gblup:
  jitter: [1e-8]
```

## Selection Metrics

Default selection metrics:

| Model | Metric | Mode |
| --- | --- | --- |
| `lightgbm` | `valid_rmse` | `min` |
| `lightgbm_binary` | `valid_f1` | `max` |
| `lightgbm_multiclass` | `valid_f1_macro` | `max` |
| `ridge` | `valid_rmse` | `min` |
| `elasticnet` | `valid_rmse` | `min` |
| `random_forest` | `valid_rmse` | `min` |
| `mlp` | `valid_rmse` | `min` |
| `gxe_cross_attention` | `valid_masked_rmse` | `min` |
| `rrblup` | `valid_rmse` | `min` |
| `gblup` | `valid_rmse` | `min` |

Users may override both metric and mode:

```yaml
tuning:
  metric: valid_pearson
  mode: max
```

The selected metric must be present in the trial metrics. If not, the run fails and reports available metric names.

## Metric Interface

Trainer and evaluator methods return raw metric names without evaluation-set prefixes.

Regression example:

```python
{
    "rmse": 0.8,
    "mae": 0.6,
    "r2": 0.4,
    "pearson": 0.7,
}
```

Classification example:

```python
{
    "accuracy": 0.82,
    "f1": 0.79,
    "log_loss": 0.45,
}
```

Multitask GxE example:

```python
{
    "masked_rmse": 0.75,
    "rmse": 0.8,
    "mae": 0.6,
    "trait_ETN_rmse": 0.7,
}
```

Prefixing is handled outside model-specific metric functions:

- Ray trial metrics use `valid_` prefixes, such as `valid_rmse` and `valid_f1`.
- Final `metrics.json` keeps test/final metrics as raw names, such as `rmse` and `f1`.
- If validation metrics are persisted outside Ray, they use `valid_` prefixes.
- Long-form aggregation uses explicit fields:

```text
evaluation_set,metric,value
valid,rmse,0.8
test,rmse,0.9
```

This avoids model-specific variants such as `val_rmse`, `valid_score`, or `test_rmse`.

## Trainer Contract

Add explicit tuning methods instead of pretending that validation is test.

Suggested single-task methods:

```python
fit_train(data: DataBundle) -> None
evaluate_valid(data: DataBundle) -> dict[str, float]
fit_final(data: DataBundle) -> dict[str, float]
```

Suggested multitask methods:

```python
fit_train(data: MultitaskGXEDataBundle) -> None
evaluate_valid(data: MultitaskGXEDataBundle) -> dict[str, float]
fit_final(data: MultitaskGXEDataBundle) -> dict[str, float]
```

Behavior:

- `fit_train()` trains only on `data.train` and does not write final run artifacts.
- `evaluate_valid()` evaluates only on `data.valid` and returns raw metric names.
- `fit_final()` expects a bundle where train and valid have already been combined, trains on the combined train set, evaluates on test, and writes standard final artifacts.

Existing `fit(data)` remains the public non-tuning path.

## Train Plus Valid Merge

Add generic helpers:

```python
combine_train_valid(data: DataBundle) -> DataBundle
combine_multitask_train_valid(data: MultitaskGXEDataBundle) -> MultitaskGXEDataBundle
```

Single-task merge rules:

- `data.valid` must exist.
- `train.feature_names` and `valid.feature_names` must match exactly.
- Merge `samples`, `X`, `y`, and `frame`.
- Return a bundle with:
  - `train = train_plus_valid`
  - `valid = None`
  - `test = original test`

Multitask merge rules:

- `data.valid` must exist.
- Genotype feature names must match.
- Environment feature names must match.
- Trait names must match.
- Merge `samples`, `genotype_X`, `environment_X`, `y`, `mask`, and `frame`.
- Return a bundle with:
  - `train = train_plus_valid`
  - `valid = None`
  - `test = original test`

## Model-Specific Notes

Classical regression:

- Trial: fit on `train`, evaluate on `valid`.
- Final: fit on `train + valid`, evaluate on `test`.

LightGBM:

- Trial: fit on `train`, use `valid` as the evaluation set and optional early-stopping set.
- Final: fit on `train + valid`.
- Final training must not use `test` for early stopping.
- If final early stopping needs an iteration count, use the selected trial's best iteration or a fixed configured boosting round.

MLP:

- Trial: train loader from `train`, validation loader from `valid`.
- Selection metric is from validation metrics.
- Final: train on `train + valid`.
- Final epoch count may come from the selected trial's best epoch or a configured final epoch setting.

GxE cross-attention:

- Same as MLP, using multitask masked metrics.
- Default selection metric is `valid_masked_rmse`.

rrBLUP and GBLUP:

- Trial: fit on `train`, evaluate on `valid`.
- Final: fit on `train + valid`, evaluate on `test`.
- No early stopping behavior is needed.

## Outputs

Grid search writes:

```text
grid_search_summary.json
grid_search_trials.csv
ray_results/
ray_tune/<trial>/
```

`grid_search_summary.json` schema:

```json
{
  "model": "ridge",
  "metric": "valid_rmse",
  "mode": "min",
  "param_grid_source": "default",
  "trial_count": 3,
  "best_config": {"alpha": 1.0},
  "best_metrics": {"valid_rmse": 0.8},
  "final_training": "train_plus_valid"
}
```

`grid_search_trials.csv` contains one row per trial:

```text
trial_id,status,param_<name>,valid_rmse,valid_mae,valid_r2
```

Final model artifacts remain standard trainer outputs:

```text
run_summary.json
metrics.json
test_predictions.csv
cv_fold_metrics.csv
cv_summary.csv
model_artifact.*
```

If a trainer no longer runs internal CV during tuning finalization, `cv_*` files may be absent or represent non-tuning stability analysis only. The output contract should distinguish validation selection metrics from final test metrics.

## Error Handling

Fail clearly when:

- `tuning.enabled=true` but no validation set is present.
- `tuning.mode` is not `min` or `max`.
- The model has no tuning spec.
- The model is marked unsupported for tuning.
- A non-empty grid cannot be resolved for a model that requires hyperparameter choices.
- The requested selection metric is absent from trial metrics.
- Ray is not installed.
- Train and valid schemas cannot be merged.

For `rrblup` and `gblup`, an empty grid is allowed as a single-trial run.

## Testing Plan

Contract tests:

- Every supported model has a tuning spec.
- Default metric and mode are valid.
- User `param_grid` fully overrides default grid.
- User metric and mode override defaults.
- Invalid `mode` raises `ValueError`.

Data helper tests:

- Single-task `train + valid` merge preserves feature names and test data.
- Multitask `train + valid` merge preserves genotype features, environment features, traits, and test data.
- Schema mismatches raise clear errors.

Tuning behavior tests:

- Tuning without valid raises `ValueError`.
- Trial training uses `train` and validation uses `valid`.
- `test` is not used during trial selection.
- Best parameters are passed to final training.
- Final training uses `train + valid`.
- Missing selection metric raises an error listing available metrics.

Model-specific smoke tests:

- Real or lightweight tests for `ridge`, `elasticnet`, and `random_forest`.
- Mocked trainer contract tests for LightGBM, MLP, and GxE when optional dependencies are unavailable.
- Optional environment tests for real LightGBM, MLP, and GxE in environments with dependencies installed.

## Migration Plan

1. Add tuning contract module and tests.
2. Add train-valid merge helpers and tests.
3. Add explicit tuning methods to classical regression trainers.
4. Update Ray Tune trial execution to use train/valid methods.
5. Update final training to refit on train+valid.
6. Add LightGBM tuning methods.
7. Add MLP tuning methods.
8. Add GxE tuning methods.
9. Add rrBLUP/GBLUP single-trial compatibility.
10. Update docs and examples.

## Compatibility Notes

- Existing non-tuning training remains unchanged.
- Existing `tuning.param_grid` configs remain valid.
- Existing trainer-internal CV can remain for non-tuning reporting, but it is no longer the tuning selection mechanism.
- `multitask_regression` tuning changes from unsupported to supported once GxE trainer methods are implemented.
- The base environment may not include Ray, LightGBM, Torch, Lightning, or pyrrblup; tests must mock optional dependencies where practical.

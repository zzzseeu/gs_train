# BioTrainKit Training I/O Schema

## Purpose

This document defines stable input and output schemas for `biotrainkit`.

Project repositories construct training-ready data. `biotrainkit` validates those files, builds data bundles, trains models, and writes standardized run outputs.

Model-specific validation behavior is documented in:

```text
docs/schemas/model_validation_usage.md
```

## Single-Task Label Table

Required columns:

```text
sample,value
```

Optional context columns:

```text
location_*
env_*
trait
location
year
```

Rules:

- `sample` is cast to string.
- `value` must be numeric.
- Optional context columns are preserved in `TabularDataset.frame`.
- Numeric context columns may become model features after feature/label merge.

## Feature Table

Required columns:

```text
sample,<feature_1>,<feature_2>,...
```

Rules:

- `sample` is cast to string.
- Feature columns must be numeric or coercible to numeric.
- Duplicate sample IDs are rejected.
- Missing feature values are filled with `0.0` after numeric coercion.

## Split Assignment Table

Recommended columns:

```text
sample,split_group,cv_fold
```

Allowed `split_group` values:

```text
internal_cv
external_test
```

Rules:

- `cv_fold` is the sample's outer CV fold assignment.
- `heldout_cv_fold` in YAML or manifest selects the current internal evaluation/test fold.
- `external_test` samples are excluded from internal train/valid/evaluation selection.
- Recommended validation is random sampling from non-heldout internal CV samples.

Recommended YAML:

```yaml
data:
  format: single_task_feature_label
  features: path/to/features.csv
  labels: path/to/labels.csv
  splits: path/to/sample_splits.csv
  heldout_cv_fold: 1
  validation:
    method: random
    fraction: 0.2
    seed: 42
```

Resulting split semantics:

```text
test = split_group == "internal_cv" and cv_fold == heldout_cv_fold
train_valid_pool = split_group == "internal_cv" and cv_fold != heldout_cv_fold
valid = random fraction of train_valid_pool
train = train_valid_pool - valid
```

## DataBundle Contract

Single-task readers return:

```python
DataBundle(
    train=TabularDataset,
    valid=TabularDataset | None,
    test=TabularDataset,
)
```

Each `TabularDataset` contains:

```text
samples
feature_names
X
y
frame
original_feature_sample_count
matched_feature_sample_count
filtered_feature_sample_count
```

Rules:

- `train`, `valid`, and `test` must have identical feature columns.
- `valid` is optional.
- Runner summaries must record `valid_size` and `data_filtering.valid` when `valid` exists.

## Multitask GxE Prebuilt Input

`biotrainkit` supports prebuilt multi-task GxE tables through:

```yaml
task:
  type: dl
  model: gxe_cross_attention
  objective: multitask_regression

data:
  format: multitask_gxe_prebuilt
  genotype_features: path/to/genotype.csv
  phenotype_table: path/to/multitask_phenotype.csv
  splits: path/to/sample_splits.csv
  heldout_cv_fold: 1
  validation:
    method: random
    fraction: 0.2
    seed: 42
  traits: ["ETN", "SPY"]
  environment_columns: ["loc_A", "loc_B"]
  mask_prefix: "mask_"
```

Genotype feature table:

```text
sample,<numeric genotype feature columns>
```

Phenotype/context table:

```text
sample,environment_signature,<environment columns>,<trait columns>,mask_<trait columns>
```

Example:

```text
sample,environment_signature,loc_A,loc_B,ETN,SPY,mask_ETN,mask_SPY
s1,A,1,0,97.2,0.0,1,0
s1,B,0,1,91.5,83.0,1,1
```

Rules:

- Project or experiment scripts construct the multi-task phenotype table before calling `biotrainkit`.
- `biotrainkit` does not pivot per-trait phenotype files or infer project-specific environment encodings.
- `sample` is cast to string.
- Genotype feature columns and environment columns must be numeric or coercible to numeric.
- Genotype feature tables must have unique sample IDs.
- Phenotype tables may contain repeated sample IDs when one genotype sample has multiple environment rows.
- Trait values and mask values are numeric; missing values are filled with `0.0` after numeric coercion.
- Rows with all trait masks equal to zero are removed.
- If `environment_signature` is absent, the reader creates it from the configured `environment_columns`.
- `splits`, `heldout_cv_fold`, and `validation` use the same split semantics as single-task readers.
- The reader returns `MultitaskGXEDataBundle(train, valid, test)`.

## Task Manifest

`task_manifest` is optional. It is intended for batch/HPC task execution and experiment indexing, not for single-run debugging.

Recommended minimal fields:

```text
task_id,trait,label_method,feature_set,model,heldout_cv_fold,label_path,genotype_path,output_dir,random_seed
```

Additional project/HPC fields may include:

```text
phase,comparison_name,n_features,queue,cpus,memory_gb_limit,gpu_count,resource_reason,status
```

Rules:

- A manifest row should map to one independent training task.
- A manifest runner should merge a default YAML config with row-level overrides.
- Manifest aggregation must not retrain models.
- For single-task configs, manifest `genotype_path` or `features` maps to `data.features`, and `label_path` maps to `data.labels`.
- For `multitask_gxe_prebuilt`, manifest `genotype_path` or `features` maps to `data.genotype_features`, and `phenotype_table`, `phenotype_path`, or `multitask_table` maps to `data.phenotype_table`.

CLI batch execution:

```bash
biotrainkit --config configs/base.yaml --manifest task_manifest.csv --output-dir runs/batch
```

Optional task selection:

```bash
biotrainkit --config configs/base.yaml --manifest task_manifest.csv --task-id task_001 --task-id task_002
```

Manifest batch outputs:

```text
manifest_run_summary.json
manifest_run_summary.csv
```

## Run Summary Schema

Every training run writes:

```text
run_summary.json
```

Single-task summary fields:

```json
{
  "task_type": "ml",
  "model": "lightgbm",
  "params": {},
  "metrics": {},
  "train_size": 100,
  "valid_size": 20,
  "test_size": 40,
  "feature_dim": 1000,
  "data_filtering": {
    "train": {},
    "valid": {},
    "test": {}
  }
}
```

Required fields:

```text
task_type
model
params
metrics
train_size
test_size
feature_dim
data_filtering.train
data_filtering.test
```

Conditional fields:

```text
valid_size
data_filtering.valid
tuning
```

The `metrics` object must match the contents of `metrics.json`.

When tuning is enabled, `run_summary.json` includes:

```json
{
  "tuning": {
    "model": "ridge",
    "metric": "valid_rmse",
    "mode": "min",
    "param_grid_source": "default",
    "trial_count": 3,
    "best_config": {},
    "best_metrics": {},
    "final_training": "train_plus_valid"
  }
}
```

## Metrics JSON Schema

Every trainer should write:

```text
metrics.json
```

Format:

```json
{
  "rmse": 0.0,
  "mae": 0.0,
  "r2": 0.0,
  "pearson": 0.0,
  "cv_mean_rmse": 0.0,
  "cv_std_rmse": 0.0
}
```

Rules:

- Top-level keys are metric names.
- Values are numbers or `null`.
- Missing or undefined metrics should be serialized as `null`, not `NaN` or `Infinity`.
- Test/final evaluation metrics use the raw metric name.
- Internal CV summaries use `cv_mean_<metric>` and `cv_std_<metric>`.
- Trainer metrics use raw names; tuning metrics reported to Ray Tune use `valid_` prefixes; long-form aggregated metrics should use `evaluation_set` to distinguish `valid`, `test_fold`, `external_test`, and `cv_summary`.
- Model hyperparameters learned during fitting may be included only when they are stable and numeric.

Recommended single-task regression metrics:

```text
r2
rmse
mse
mae
pearson
sharpe_observed
sharpe_predicted
sharpe_residual
```

Recommended classification metrics:

```text
accuracy
log_loss
precision
recall
f1
precision_macro
recall_macro
f1_macro
precision_weighted
recall_weighted
f1_weighted
roc_auc
roc_auc_ovr
```

Recommended model-selection metrics:

```text
best_iteration
best_epoch
lambda
sigma_u2
sigma_e2
final_max_epochs
```

Recommended multitask regression metrics:

```text
<trait>_count
<trait>_rmse
<trait>_mae
<trait>_r2
<trait>_pearson
macro_rmse
macro_mae
macro_r2
macro_pearson
masked_rmse
```

## Tuning Output Schema

When `tuning.enabled=true`, the run directory also contains:

```text
grid_search_summary.json
grid_search_trials.csv
ray_results/
ray_tune/<trial>/
```

`grid_search_summary.json` records the tuning contract:

```json
{
  "model": "ridge",
  "metric": "valid_rmse",
  "mode": "min",
  "param_grid_source": "default",
  "trial_count": 3,
  "best_config": {},
  "best_metrics": {
    "valid_rmse": 0.0
  },
  "final_training": "train_plus_valid"
}
```

Rules:

- Tuning requires a reader-produced validation set.
- Trial trainers fit only `DataBundle.train`.
- Trial selection uses only `DataBundle.valid` metrics.
- Trial validation metrics are prefixed with `valid_`.
- Undefined or non-finite trial metrics are omitted from Ray Tune reports.
- The final tuned model is refit on `train+valid` and evaluated only on `DataBundle.test`.
- `grid_search_trials.csv` contains Ray's trial result dataframe when available; otherwise it contains a minimal best-trial row with `param_<name>` and `valid_<metric>` columns.

## CV Fold Metrics Schema

Cross-validation trainers should write:

```text
cv_fold_metrics.csv
```

Required columns:

```text
fold,train_size,val_size,<metric columns...>
```

Regression example:

```text
fold,r2,rmse,mse,mae,pearson,best_iteration,train_size,val_size
1,0.12,1.23,1.51,0.94,0.41,220,1560,397
```

Rules:

- One row per internal CV fold.
- `fold` is the internal validation fold index used during trainer CV.
- Metric columns should use the same names as `metrics.json`.
- Fold-level learned quantities such as `best_iteration`, `lambda`, or `best_epoch` may be included.

## CV Summary Schema

Cross-validation trainers should write:

```text
cv_summary.csv
```

Required columns:

```text
metric,mean,std
```

Example:

```text
metric,mean,std
rmse,1.23,0.12
pearson,0.41,0.05
best_iteration,220,31
```

Rules:

- `metric` values must match metric columns in `cv_fold_metrics.csv`.
- `mean` and `std` are computed across internal CV folds.
- Use population standard deviation (`ddof=0`) unless a trainer explicitly documents otherwise.

## Prediction Schema

Every trainer should write:

```text
test_predictions.csv
```

Single-task regression required columns:

```text
sample,observed,predicted
```

Allowed optional columns:

```text
location
location_*
env_*
trait
year
```

Classification required columns:

```text
sample,observed,predicted,probability_<class>
```

CV prediction file:

```text
cv_fold_predictions.csv
```

Required columns:

```text
fold,sample,observed,predicted
```

Multitask prediction columns:

```text
sample,<env columns>,observed_<trait>,predicted_<trait>,mask_<trait>
```

Rules:

- `observed` must always mean the ground-truth label.
- `predicted` must always mean the model output on the same row.
- Probability columns must be named `probability_<class_label>`.
- CV predictions must include `fold`.

## Aggregated Metrics Long Schema

Batch and project-level aggregation should write long-form metrics:

```text
metrics_long.csv
```

Recommended columns:

```text
phase,comparison_name,evaluation_set,trait,location,label_method,feature_set,model,heldout_cv_fold,metric,value
```

Allowed optional columns:

```text
task_id,run_dir,seed,n_train,n_valid,n_test,n_features,status
```

Rules:

- One row per metric.
- `evaluation_set` should distinguish `test_fold`, `valid`, `external_test`, and `cv_summary` when available.
- `heldout_cv_fold` is the outer CV fold held out for evaluation.
- `metric` names should match `metrics.json` after removing only aggregation-specific prefixes when needed.
- Aggregators must preserve failed tasks separately instead of silently dropping them.

## Stable Artifact Names

Recommended run directory outputs:

```text
run_summary.json
metrics.json
test_predictions.csv
cv_fold_metrics.csv
cv_summary.csv
cv_fold_predictions.csv
metrics_overview.png
test_predictions.png
model_manifest.json
model_artifact.*
grid_search_summary.json
grid_search_trials.csv
ray_results/
ray_tune/<trial>/
```

Formal project reports may additionally export PDF figures and project-level aggregated CSV files.

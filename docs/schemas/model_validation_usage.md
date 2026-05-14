# Model Validation Usage

## Purpose

This document defines how `train`, `valid`, internal CV folds, and `test` should be interpreted by each model family in `gs-train`.

## Split Concepts

External test:

```text
split_group == "external_test"
```

External test samples are fixed project-level holdout samples. They must not be used for training, validation, feature selection, model selection, hyperparameter tuning, or internal CV evaluation.

Internal evaluation/test fold:

```text
test = internal_cv samples with cv_fold == heldout_cv_fold
```

This is the fold used to report final fold-level model performance for a task.

Training/validation pool:

```text
train_valid_pool = internal_cv samples with cv_fold != heldout_cv_fold
```

Recommended validation:

```text
valid = random fraction of train_valid_pool
train = train_valid_pool - valid
```

Trainer-internal CV:

```text
cross_validate(data.train)
```

This is model-level CV performed only on `DataBundle.train`. It estimates stability and selects model-specific training quantities such as best iteration, best epoch, or ridge penalty.

## Current Code Behavior

Current single-task trainers receive the full `DataBundle`, including optional `DataBundle.valid`, but most trainer implementations still use `data.train` for internal CV and final fitting.

Current behavior by model:

| Model | Current validation behavior | Current test behavior |
| --- | --- | --- |
| `lightgbm` | Uses trainer-internal GroupKFold on `data.train` for early stopping and `best_iteration`; does not yet consume `DataBundle.valid` for final fitting. | Evaluates once on `data.test`. |
| `lightgbm_binary` | Same as LightGBM classification: internal GroupKFold on `data.train` for early stopping and `best_iteration`; does not yet consume `DataBundle.valid`. | Evaluates once on `data.test`. |
| `lightgbm_multiclass` | Same as LightGBM classification: internal GroupKFold on `data.train` for early stopping and `best_iteration`; does not yet consume `DataBundle.valid`. | Evaluates once on `data.test`. |
| `mlp` | Uses trainer-internal GroupKFold on `data.train`; internal validation folds drive early stopping and `best_epoch`; final training currently uses `data.train` for `final_max_epochs` without `DataBundle.valid`. | Evaluates once on `data.test`. |
| `gxe_cross_attention` | `multitask_gxe_prebuilt` reader can supply `MultitaskGXEDataBundle.valid`, but the trainer still uses internal GroupKFold on `data.train`; internal validation folds drive early stopping and `best_epoch`; final training currently uses `data.train` for `final_max_epochs`. | Evaluates once on `data.test`. |
| `rrblup` | Uses trainer-internal GroupKFold on `data.train` for stability metrics and ridge/variance summaries; does not need early stopping. | Evaluates once on `data.test`. |

Planned or project-level model families:

| Model family | Intended validation behavior |
| --- | --- |
| `gblup` | Same split semantics as rrBLUP; validation supports model comparison and stability reporting. |
| `ridge` | Use `valid` or internal CV for alpha selection; final fold performance is still only `test`. |
| `elasticnet` | Use `valid` or internal CV for alpha/l1-ratio selection; final fold performance is still only `test`. |

## Target Behavior

Target behavior after trainer refactoring:

1. `DataBundle.train` is the only split used for model fitting.
2. `DataBundle.valid`, when present, is used for model selection, early stopping, calibration, or monitoring.
3. `DataBundle.test` is reserved for final fold-level evaluation and is never used to choose parameters.
4. Trainer-internal CV remains allowed, but it must be explicitly reported as internal CV and not confused with the outer heldout fold.
5. External test remains outside `gs-train` internal CV unless a dedicated external-test evaluation command is implemented.

Model-specific target:

| Model | Target use of `valid` |
| --- | --- |
| `lightgbm` | Use `valid` as final early-stopping set when available; otherwise use internal CV best iteration. |
| `lightgbm_binary` | Same as `lightgbm`, with classification metrics and probabilities. |
| `lightgbm_multiclass` | Same as `lightgbm`, with multiclass metrics and probabilities. |
| `mlp` | Use `valid` as final validation loader for early stopping/checkpointing when available; otherwise use internal CV best epoch. |
| `gxe_cross_attention` | Use `valid` as final validation loader for early stopping/checkpointing when available; otherwise use internal CV best epoch. |
| `rrblup` | Use `valid` for optional model comparison/reporting; final rrBLUP fit does not need early stopping. |
| `gblup` | Use `valid` for optional model comparison/reporting; final GBLUP fit does not need early stopping. |
| `ridge` | Use `valid` for alpha selection when a validation set is provided. |
| `elasticnet` | Use `valid` for alpha and l1-ratio selection when a validation set is provided. |

## Reporting Rules

Run summaries should distinguish:

```text
train_size
valid_size
test_size
```

Metric files should distinguish:

```text
test/final metrics: rmse, mae, r2, pearson, accuracy, f1, ...
internal CV summary: cv_mean_<metric>, cv_std_<metric>
validation metrics: valid_<metric>
external test metrics: external_<metric>
```

Until trainer refactoring is complete, `DataBundle.valid` may be present in `run_summary.json` even if a specific trainer does not consume it.

# Model Validation Usage

## Purpose

This document defines how `train`, `valid`, internal CV folds, and `test` should be interpreted by each model family in `biotrainkit`.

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

Non-tuning runs keep the historical trainer behavior: trainers may run internal CV on `DataBundle.train`, fit a final model, and evaluate once on `DataBundle.test`. `DataBundle.valid` is recorded in summaries when present, but it is not used for selecting hyperparameters unless tuning is enabled.

When `tuning.enabled=true`, trials train on `DataBundle.train`, select by `DataBundle.valid` metrics, then final training refits on `train+valid` and evaluates on `DataBundle.test`.

Current behavior by model:

| Model | Non-tuning behavior | Tuning behavior | Final test behavior |
| --- | --- | --- | --- |
| `lightgbm` | Internal GroupKFold on `data.train` estimates `best_iteration`; final model fits `data.train`. | Each trial fits `data.train` and uses `data.valid` for LightGBM early stopping and raw validation `rmse`. | Tuned final fit receives merged `train+valid` and evaluates once on `data.test`. |
| `lightgbm_binary` | Internal GroupKFold on `data.train` estimates `best_iteration`; final model fits `data.train`. | Each trial fits `data.train` and uses `data.valid` for early stopping and raw validation `f1`. | Tuned final fit receives merged `train+valid` and evaluates once on `data.test`. |
| `lightgbm_multiclass` | Internal GroupKFold on `data.train` estimates `best_iteration`; final model fits `data.train`. | Each trial fits `data.train` and uses `data.valid` for early stopping and raw validation `f1_macro`. | Tuned final fit receives merged `train+valid` and evaluates once on `data.test`. |
| `mlp` | Internal GroupKFold on `data.train` drives early stopping and `best_epoch`; final model fits `data.train`. | Each trial fits `data.train` with explicit `data.valid` monitoring and returns raw validation regression metrics. | Tuned final fit receives merged `train+valid` and evaluates once on `data.test`. |
| `gxe_cross_attention` | Internal GroupKFold on `data.train` drives early stopping and `best_epoch`; final model fits `data.train`. | Each trial fits `data.train` with explicit `data.valid` monitoring and returns raw multitask metrics including `masked_rmse`. | Tuned final fit receives merged `train+valid` and evaluates once on `data.test`. |
| `rrblup` | Internal GroupKFold on `data.train` reports stability and variance summaries; final model fits `data.train`. | Each trial fits `data.train` and evaluates raw validation regression metrics; validation is for comparison, not early stopping. | Tuned final fit receives merged `train+valid` and evaluates once on `data.test`. |
| `gblup` | Internal GroupKFold on `data.train` reports stability and variance summaries; final model fits `data.train`. | Each trial fits `data.train` and evaluates raw validation regression metrics; validation is for comparison, not early stopping. | Tuned final fit receives merged `train+valid` and evaluates once on `data.test`. |
| `ridge` | Internal GroupKFold on `data.train` reports stability metrics; final model fits `data.train`. | Each trial fits `data.train` and evaluates raw validation regression metrics. | Tuned final fit receives merged `train+valid` and evaluates once on `data.test`. |
| `elasticnet` | Internal GroupKFold on `data.train` reports stability metrics; final model fits `data.train`. | Each trial fits `data.train` and evaluates raw validation regression metrics. | Tuned final fit receives merged `train+valid` and evaluates once on `data.test`. |
| `random_forest` | Internal GroupKFold on `data.train` reports stability metrics; final model fits `data.train`. | Each trial fits `data.train` and evaluates raw validation regression metrics. | Tuned final fit receives merged `train+valid` and evaluates once on `data.test`. |

## Target Behavior

Stable split behavior:

1. `DataBundle.train` is the only split used for model fitting.
2. `DataBundle.valid`, when present, is used for tuning model selection, early stopping, calibration, or monitoring.
3. `DataBundle.test` is reserved for final fold-level evaluation and is never used to choose parameters.
4. Trainer-internal CV remains allowed, but it must be explicitly reported as internal CV and not confused with the outer heldout fold.
5. External test remains outside `biotrainkit` internal CV unless a dedicated external-test evaluation command is implemented.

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
| `ridge` | Use `valid` for alpha selection when tuning is enabled. |
| `elasticnet` | Use `valid` for alpha and l1-ratio selection when tuning is enabled. |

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

Trainer/evaluator methods return raw metric names. The Ray Tune layer prefixes validation metrics as `valid_<metric>` for reporting and selection.

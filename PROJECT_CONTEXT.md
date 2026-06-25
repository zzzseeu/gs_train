# PROJECT_CONTEXT

## Project Goal

`gs-train` is a reusable genomic selection training package.

Its long-term role is to train and evaluate GS models from prepared tabular or manifest-based inputs, not to own raw project data construction. The package should be usable across rice and future GS projects where phenotype correction, genotype matrix construction, SNP selection, sample splitting, and task generation are handled by the project or experiment repository.

## Scope Boundary

`gs-train` owns:

- unified training CLI
- YAML config parsing and overrides
- stable data reader contracts
- data containers for model training
- schema validation for training-ready inputs
- sample/feature/label alignment checks
- model trainers
- metrics
- prediction export
- report generation
- optional hyperparameter tuning

Project or experiment repositories own:

- raw phenotype parsing
- phenotype QC
- BLUE/BLUP or other correction workflows
- VCF parsing and dosage extraction
- SNP feature-set construction
- trait/location/year/replicate-specific rules
- sample split design
- label selection policy
- HPC task manifest generation
- project-specific summaries and figures

## Data Contract Principles

Training-ready single-task label table:

```text
sample,value,<optional context/location/env feature columns>
```

Training-ready genotype or generic feature table:

```text
sample,<feature_1>,<feature_2>,...
```

Preferred single-task supervised table:

```text
sample,value,<feature_1>,<feature_2>,...
```

For location-aware rice GS, location one-hot columns may be in the label/context table and SNP features in the genotype table. `gs-train` may merge them by `sample`, but it should not decide how locations are encoded.

Training-ready multitask GxE inputs are constructed outside the package and read with `data.format=multitask_gxe_prebuilt`:

```text
sample,environment_signature,<env_* columns>,<trait columns>,<mask_trait columns>
```

plus:

```text
sample,<genotype feature columns>
```

The current multi-task reader uses the same `sample,split_group,cv_fold` split table and the same `heldout_cv_fold` / `validation` semantics as single-task readers.

Recommended sample split assignment table:

```text
sample,split_group,cv_fold
```

Rules:

- `cv_fold` means the outer CV fold assigned to the sample.
- `heldout_cv_fold` in a run config or task manifest means the current fold held out for CV evaluation.
- `split_group=external_test` samples are fixed external test samples and must not enter internal CV train/valid/evaluation selection.
- Recommended validation is selected randomly from non-heldout internal CV samples using `validation.method=random`, `validation.fraction`, and `validation.seed`.
- `validation.method=cv_fold` is available only as an explicit advanced strategy; it is not the default recommendation because it can reduce train size too much.
- `task_manifest` is optional. It is for batch/HPC execution and experiment indexing, not required for single-run YAML debugging.
- Reader outputs may include an optional `DataBundle.valid`. Runner summaries should record `valid_size` and `data_filtering.valid` when it is present.

Stable output schemas are documented in:

```text
docs/schemas/training_io_schema.md
docs/schemas/model_validation_usage.md
```

Core run outputs:

```text
run_summary.json
metrics.json
test_predictions.csv
cv_fold_metrics.csv
cv_summary.csv
cv_fold_predictions.csv
metrics_long.csv
```

Manifest batch runner outputs:

```text
manifest_run_summary.json
manifest_run_summary.csv
```

## Environment Variable Design

No package-specific environment variable is currently required.

If future workflows need environment variables, prefer explicit names:

```text
GS_TRAIN_CONFIG
GS_TRAIN_OUTPUT_DIR
GS_TRAIN_DATA_ROOT
GS_TRAIN_NUM_THREADS
```

YAML config values should take precedence over environment variables. CLI overrides should take precedence over YAML.

## Directory Structure

Package repository:

```text
gs_train/
  pyproject.toml
  gs_train/
    cli.py
    data.py
    interfaces.py
    runners.py
    tune.py
    metrics.py
    plotting.py
    models/
    reporting/
    templates/
```

Recommended future structure:

```text
gs_train/
  schemas.py
  readers.py
  data.py
  runners.py
  models/
  reporting/
```

Reference project structure:

```text
rice2k_shujun/
  scripts/gs_experiments/
  scripts/project_utils/
  results/gs_experiments/<experiment_version>/
    configs/
    jobs/
    logs/
    00_inputs/
    01_splits/
    02_feature_sets/
    03_agront_scoring/
    04_genotype_dataset/
    05_label_selection/
    06_baseline_models/
```

## Naming Conventions

- Package name: `gs-train`
- Python import package: `gs_train`
- CLI command: `gs-train`
- Model names currently used in config:

```text
lightgbm
lightgbm_binary
lightgbm_multiclass
rrblup
gblup
ridge
elasticnet
random_forest
mlp
gxe_cross_attention
```

Classical single-task regression trainers share the package trainer interface:

```text
fit(data) -> metrics
cross_validate(data)
predict(X)
evaluate(data)
```

They write the standard artifacts:

```text
model.joblib
metrics.json
test_predictions.csv
cv_fold_metrics.csv
cv_summary.csv
cv_fold_predictions.csv
feature_importance.csv
model_manifest.json
```

`gblup` requires Python import `pyrrblup` and fixedly uses `pyrrblup.mixed_solve(y, K=...)` on a genomic relationship matrix. The reference environment for GBLUP training is `dl_train`, which has `pyrrblup` installed. Ridge, ElasticNet, and RandomForest use scikit-learn.

Current grid-search support:

- Ray Tune grid search uses an explicit validation-set contract.
- `tuning.enabled=true` requires `DataBundle.valid` or `MultitaskGXEDataBundle.valid`.
- Each trial trains on `train`, reports `valid_<metric>` metrics from `valid`, and never uses `test`.
- The best configuration is refit on `train+valid` and evaluated once on `test`.
- Empty or absent `tuning.param_grid` uses the model default small grid; non-empty custom grids fully override defaults.
- Supported tuning models: `lightgbm`, `lightgbm_binary`, `lightgbm_multiclass`, `rrblup`, `gblup`, `ridge`, `elasticnet`, `random_forest`, `mlp`, `gxe_cross_attention`.
- Tuning outputs include `grid_search_summary.json`, `grid_search_trials.csv`, `ray_results/`, and per-trial `ray_tune/<trial>/` directories.

- Stable task fields:

```text
task.type
task.model
task.objective
data.*
model.params
tuning.*
runtime.*
output.dir
reporting.*
```

## Experiment Design Principles

- Raw data processing belongs in project repositories.
- Training-ready files should be immutable inputs to `gs-train` runs.
- Every training run should record input paths, model name, parameters, random seed, sample counts, feature counts, and metrics.
- Training summaries should distinguish train, validation, internal CV evaluation/test fold, and fixed external test when those sets exist.
- Metric names should remain stable across models; CV summary metrics should use `cv_mean_<metric>` and `cv_std_<metric>` in `metrics.json`.
- Missing or undefined metric values should be serialized as JSON `null`, not `NaN` or `Infinity`.
- Project-level aggregation should use long-form metrics with an explicit `evaluation_set`.
- Unknown-genotype external test sets must remain isolated from training, validation, feature selection, label selection, and tuning.
- Task manifests should support independent HPC training jobs and a separate aggregation step.
- Manifest execution should merge base YAML defaults with manifest row overrides. Single-run YAML must remain valid without a manifest.
- Validation behavior should distinguish explicit `DataBundle.valid`, trainer-internal CV folds, heldout outer test folds, and fixed external test samples.
- Model outputs should be comparable across trait, label method, feature set, model, fold, and evaluation set.

## Development TODO

Priority 1:

- Add a shared artifact/metrics writer so all trainers serialize metrics, manifests, predictions, CV tables, and non-finite values consistently.
- Keep non-tuning trainer validation behavior documented while future refactors decide whether regular `fit()` should also consume `DataBundle.valid`.
- Replace growing model factory branches with a lazy model registry that owns model names, default grids, and trainer constructors.

Priority 2:

- Add `metrics_long.csv` aggregation for manifest batch outputs.
- Make manifest execution resumable with task-level status, skip-completed behavior, failed-only reruns, elapsed time, and machine-readable failure reasons.
- Deprecate or move old package-level multitask data construction helpers that are not generic readers.

Priority 3:

- Improve large-matrix performance defaults: parquet-first examples, `float32` feature matrices, memory estimates, RandomForest HPC presets, and documented GBLUP relationship-matrix memory limits.
- Add example YAML configs for LightGBM, GBLUP, Ridge, and manifest batch execution.
- Expand tests around reader schema failures, manifest resume/failure behavior, JSON null serialization, and the future model registry.

## Reference Project Context

Current rice reference project:

```text
/share/org/YZWL/yzbsl_zhangchao/xinzhou/project/rice2k_shujun
```

Current GS experiment:

```text
results/gs_experiments/v01_blue_blup_snp_model_ablation
```

Reference label design:

```text
continuous y_BLUE
continuous y_BLUP
```

Reference feature design:

```text
genotype SNP features + location one-hot features
```

Reference model families:

```text
rrBLUP
GBLUP
Ridge
ElasticNet
LightGBM
RandomForest
MLP
GxE cross-attention / Transformer-like models
```

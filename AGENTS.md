# AGENTS

## General Behavior

- Maintain `CONTINUITY.md`, `PROJECT_CONTEXT.md`, and `AGENTS.md` after important stages, decisions, long analyses, or context-heavy conversations.
- Keep continuity files concise and structured.
- Remove stale, duplicated, or one-off debugging details when updating continuity files.
- Preserve verified decisions, failed approaches, stable paths, data schemas, model assumptions, and environment constraints.

## Architecture Rules

- Keep `gs-train` focused on training, evaluation, reporting, and reading stable training-ready inputs.
- Do not add raw project data construction logic to `gs-train` unless it is a generic reader or validator.
- Project-specific construction belongs in project repositories such as `rice2k_shujun/scripts/gs_experiments/`.
- Keep backward compatibility where practical; deprecate older interfaces before removing them.
- Prefer explicit schema contracts over implicit column-name behavior.
- Prefer a reader registry or explicit `data.format` over branching on ad hoc config fields.

## Data Interface Rules

- Stable single-task label schema:

```text
sample,value,<optional context columns>
```

- Stable feature schema:

```text
sample,<numeric feature columns>
```

- Stable supervised schema:

```text
sample,value,<numeric feature columns>
```

- Stable prebuilt multitask GxE phenotype schema:

```text
sample,environment_signature,<environment columns>,<trait columns>,mask_<trait columns>
```

- Stable prebuilt multitask GxE genotype schema:

```text
sample,<numeric genotype feature columns>
```

- Stable task manifest fields should include:

```text
task_id,trait,label_method,feature_set,model,fold,label_path,genotype_path,output_dir,random_seed
```

- Preferred internal CV split assignment schema:

```text
sample,split_group,cv_fold
```

- Do not conflate sample fold assignment with task view. `cv_fold` is the sample's outer CV fold; `heldout_cv_fold` is the current task's evaluation fold.
- Preferred validation strategy is random validation from the non-heldout internal CV pool:

```text
validation.method=random
validation.fraction=<0<fraction<1>
validation.seed=<integer>
```

- `validation.method=cv_fold` is an advanced explicit strategy, not the default recommendation.
- `task_manifest` is optional and should only be required for batch/HPC task execution.
- Manifest batch execution must merge a base YAML config with row-level overrides and must not make manifest required for single-run debugging.
- Manifest batch summaries should be written as `manifest_run_summary.json` and `manifest_run_summary.csv`.

- Data readers must:
  - cast `sample` to string
  - reject duplicate sample IDs in feature tables unless the schema explicitly allows repeated rows
  - allow repeated sample IDs in prebuilt multitask phenotype tables for multiple environment rows
  - validate numeric features
  - fail clearly on missing required columns
  - record matched and filtered sample counts
  - preserve context columns needed for prediction export
- Runner summaries must include validation-set counts and filtering statistics when a reader returns `DataBundle.valid`.

## Python Rules

- Use dataclasses or typed containers for data passed into trainers.
- Keep model trainers independent from file parsing details.
- Avoid project-specific assumptions in package code, such as rice location names, trait names, VCF paths, or phenotype correction rules.
- Use pandas and numpy for tabular readers.
- Use scikit-learn-compatible metrics where possible.
- Keep random seeds explicit in configs and summaries.
- Use `pathlib.Path` for paths.
- Use concise comments only where the code is not self-explanatory.

## Model Rules

- Supported model families include:
  - LightGBM regression/classification
  - rrBLUP/GBLUP
  - Ridge / ElasticNet / RandomForest
  - MLP
  - GxE cross-attention / Transformer-like models
- Keep model-specific dependencies optional where possible.
- Import heavy optional dependencies inside model-specific modules or functions.
- Trainer outputs should include:
  - predictions
  - metrics
  - model artifact where applicable
  - cross-validation metrics where applicable
  - config/parameter summary
- Metrics output rules:
  - `metrics.json` uses stable top-level metric names.
  - test/final metrics use raw metric names such as `rmse`, `mae`, `r2`, `pearson`, `accuracy`, or `f1`.
  - CV summaries in `metrics.json` use `cv_mean_<metric>` and `cv_std_<metric>`.
  - undefined metric values must be serialized as JSON `null`, not `NaN` or `Infinity`.
  - `cv_fold_metrics.csv` uses one row per internal CV fold.
  - `cv_summary.csv` uses `metric,mean,std`.
  - prediction files use `observed` and `predicted` consistently.
- Validation usage rules:
  - `DataBundle.test` is reserved for final fold-level evaluation.
  - trainer-internal CV metrics must be reported as internal CV, not as outer heldout-fold test metrics.
  - `DataBundle.valid` may be present before all trainers consume it; summaries must still report its size.
  - LightGBM/MLP/GxE target behavior is to use `valid` for final early stopping when available.
  - rrBLUP/GBLUP target behavior is to use `valid` only for optional comparison/reporting, not early stopping.
  - Ridge/ElasticNet/RandomForest target behavior is to use train/internal CV for model selection and reserve `DataBundle.test` for final evaluation.

## Shell And HPC Rules

- Shell scripts should be thin orchestrators.
- For HPC jobs, prefer project-level scripts to generate task manifests and submit independent task jobs.
- Use:

```text
csub < path/to/job_script.sh
```

so `#CSUB` directives are parsed.

- In job scripts, prefer:

```text
/share/apps/anaconda3/bin/conda run -n <env> <command>
```

instead of relying on `source ~/.bashrc` and `conda activate`.

- Do not bundle all trait/model/fold/feature combinations into one serial job.
- Aggregation steps should only read completed task outputs and should not retrain models.

## Logging Rules

- Training jobs should write stable line-based logs.
- Logs should include:
  - task id
  - trait
  - label method
  - feature set
  - model
  - fold
  - input paths
  - output path
  - elapsed time
  - final status
- Avoid terminal-control progress bars in HPC `.o/.e` logs.

## Checkpoint And Rerun Rules

- Each task should be independently rerunnable from declared inputs.
- Existing completed task outputs should not be overwritten silently unless the config explicitly requests overwrite.
- Task-level outputs should be isolated by task id or by stable comparison keys.
- Failed tasks should record failure reason in a machine-readable status table.

## Output Naming Rules

- Prefer stable filenames:

```text
run_summary.json
metrics_long.csv
predictions.csv
cv_fold_metrics.csv
cv_fold_predictions.csv
model_artifact.*
training_report.html
training_report.pdf
```

- For project-level GS metric aggregation, prefer long-form metrics:

```text
phase,comparison_name,evaluation_set,trait,location,label_method,feature_set,model,fold,metric,value
```

## Figure Rules

- For package examples, PNG is acceptable for quick local diagnostics.
- For formal project outputs, prefer PDF and maintain `figure_manifest.csv`.
- Figures should use English text only.
- Avoid overlapping legends, labels, and panels.
- Use colorblind-accessible categorical palettes.
- For formal scientific PDFs, embed TrueType/CID fonts and avoid Type 3 fonts.

## Compatibility Notes

- Current base environment may not have model dependencies installed.
- `pyproject.toml` lists `rrblup` and `gblup` extras with install package `pyrrBLUP`; Python import name is `pyrrblup`.
- `gblup` trainer fixedly requires Python import `pyrrblup` and uses `pyrrblup.mixed_solve(y, K=...)`; Ridge/ElasticNet/RandomForest rely on required scikit-learn.
- `bioinfo-py` is the default environment for common analysis.
- `dl_train` is the expected environment for deep learning and `pyrrblup` workflows in the reference project, including GBLUP.
- `rrblup` is the R environment used for phenotype BLUE/BLUP correction in the reference project.

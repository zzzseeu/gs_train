# gs-train Data Interface Decoupling Design

## Background

`gs-train` 已经实现了可用的训练框架，包括 CLI、YAML 配置、LightGBM、rrBLUP、MLP、GxE cross-attention、Ray Tune 和报告生成。

当前主要架构问题在 `gs_train.data`：它同时承担训练数据读取、schema 校验、样本对齐、label 合并、环境 one-hot 解析、多任务 GxE phenotype 构造等职责。实际科研项目中，例如 `rice2k_shujun`，项目层已经负责从原始 phenotype、VCF、feature set、split 和 label policy 生成训练就绪数据。继续把数据构造逻辑放在 `gs-train` 中会造成重复实现，并让通用训练框架绑定到具体项目规则。

本设计目标是把 `gs-train` 收敛为“训练就绪数据读取 + 模型训练评估”的通用包，把项目特异的数据构造留在项目或实验仓库中。

## Goals

- 保留当前训练框架可用性，不破坏现有三路径接口：

```text
data.train_features
data.test_features
data.labels
```

- 新增清晰的数据读取接口，支持项目层生成的训练就绪表格。
- 让 `gs-train` 不再负责原始 VCF、phenotype correction、trait/location/year/replicate 规则。
- 支持 `rice2k_shujun` 当前 GS v01 输出形态：

```text
single_task_labels/{blue,blup}/{trait}_labels.csv
04_genotype_dataset/genotype_features/{feature_set}_genotype.csv
01_splits/sample_splits.csv
06_baseline_models/task_manifest.csv
```

- 支持 HPC task manifest 单任务或分片训练，便于大规模 trait × label × feature_set × model × fold 并行。
- 建立稳定 schema 文档与测试，避免后续项目反复猜接口。

## Non-Goals

- 不在 `gs-train` 中实现 VCF dosage 提取。
- 不在 `gs-train` 中实现 SNP feature set 构建。
- 不在 `gs-train` 中实现 BLUE/BLUP phenotype correction。
- 不在 `gs-train` 中决定 location/trait/year/replicate 编码规则。
- 不在第一阶段删除当前 `load_data_bundle(...)` 和现有 YAML 字段。

## Current State

Current package files:

```text
gs_train/data.py
gs_train/runners.py
gs_train/interfaces.py
gs_train/tune.py
gs_train/models/
```

Current single-task flow:

```text
train feature table + test feature table + shared label table
-> load_data_bundle(...)
-> DataBundle(train=TabularDataset, test=TabularDataset)
-> trainer.fit(data)
```

Current multitask GxE flow:

```text
genotype features + per-trait phenotype files
-> load_multitask_gxe_data_bundle(...)
-> constructs environment signatures and trait mask inside gs_train.data
-> MultitaskGXEDataBundle
-> LightningGXECrossAttentionTrainer.fit(data)
```

Problem:

- Single-task reader is close to generic and should be retained.
- Multitask reader includes project-level phenotype construction and should be migrated out of the package.
- `runners.py` and `tune.py` call concrete `load_data_bundle(...)`, so adding reader types requires a reader dispatch layer.

## Design Decision

Adopt a layered data boundary:

```text
Project / experiment repo
  raw data -> corrected labels -> genotype matrices -> split files -> task manifests

gs-train
  training-ready tables/manifests -> validated data bundles -> trainers -> metrics/reports
```

`gs-train` should expose stable readers. Project scripts prepare input tables to those readers.

## Data Contracts

Canonical schema document:

```text
docs/schemas/training_io_schema.md
```

### 1. Single-Task Label Table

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
fold metadata if explicitly documented
```

Rules:

- `sample` is cast to string.
- `value` is numeric.
- Context columns are preserved in `TabularDataset.frame`.
- Numeric context columns may be merged into model features when requested.

Example from `rice2k_shujun`:

```text
sample,value,location_Beijing,location_Fujian,...,location_Zhejiang
sample_1,9.500947469710926,0,0,...,1
```

### 2. Feature Table

Required columns:

```text
sample,<feature_1>,<feature_2>,...
```

Rules:

- `sample` is cast to string.
- Feature columns must be numeric or coercible to numeric.
- Duplicate sample IDs are rejected unless a future schema explicitly supports repeated rows.
- Missing numeric features are filled with `0.0` only after validation records missingness.

Example:

```text
sample,Chr1:35952632:A:G,Chr1:37006831:T:G,...
sample_1,1.0,2.0,...
```

### 3. Supervised Table

Required columns:

```text
sample,value,<feature_1>,<feature_2>,...
```

Use this when the project already merged labels and features for one split. This is the cleanest reader for future experiments because it avoids implicit feature/label merging inside `gs-train`.

### 4. Split Assignment Table

Recommended columns:

```text
sample,split_group,cv_fold
```

Example:

```text
sample_1035,external_test,
sample_1,internal_cv,1
```

Rules:

- `cv_fold` means the sample's outer CV fold assignment.
- `heldout_cv_fold` in YAML or manifest selects the current internal evaluation/test fold.
- External test rows must not be used for training, validation, tuning, or internal CV evaluation.
- Recommended validation is random sampling from non-heldout internal CV samples.

### 5. Task Manifest

Recommended minimal fields:

```text
task_id,trait,label_method,feature_set,model,fold,label_path,genotype_path,output_dir,random_seed
```

Reference project fields may include:

```text
phase,comparison_name,n_train_rows_for_memory,row_count_basis,n_features,
queue,cpus,memory_gb_limit,gpu_count,resource_reason,status
```

Rules:

- `gs-train` should be able to execute one task by `task_id`.
- Aggregation remains project-level unless a later generic aggregator is designed.

### 6. Multitask GxE Table

Project layer should construct multitask rows before calling `gs-train`.

Recommended phenotype/context table:

```text
sample,environment_signature,<env_* columns>,<trait columns>,<mask_trait columns>
```

Genotype table:

```text
sample,<genotype feature columns>
```

Rules:

- `gs-train` reads and validates the already constructed wide/masked multitask table.
- `gs-train` does not pivot per-trait phenotype files.
- `gs-train` does not define environment signatures from raw location columns.

### 7. Metrics And Prediction Outputs

Run outputs must be stable enough for project-level aggregation.

Required run-level files:

```text
run_summary.json
metrics.json
test_predictions.csv
```

Recommended CV files:

```text
cv_fold_metrics.csv
cv_summary.csv
cv_fold_predictions.csv
```

Recommended project-level aggregation:

```text
metrics_long.csv
```

Core rules:

- Test/final evaluation metrics use raw metric names such as `rmse`, `mae`, `r2`, `pearson`, `accuracy`, or `f1`.
- Internal CV summaries use `cv_mean_<metric>` and `cv_std_<metric>` in `metrics.json`.
- Missing or undefined metric values should be serialized as JSON `null`, not `NaN` or `Infinity`.
- `cv_fold_metrics.csv` uses one row per internal CV fold.
- `cv_summary.csv` uses `metric,mean,std`.
- Prediction files use `observed` for ground truth and `predicted` for model output.
- Batch aggregation should distinguish `test_fold`, `valid`, `external_test`, and `cv_summary` via an `evaluation_set` column.

## Public API Changes

### Keep Existing API

Keep:

```python
load_data_bundle(train_feature_path, test_feature_path, label_path)
build_dataset(feature_path, label_path, split_name="dataset")
DataBundle
TabularDataset
```

Mark as legacy-compatible in documentation, not deprecated immediately.

### Add Reader Config Dispatcher

Add:

```python
read_data_bundle(data_config: dict) -> DataBundle | MultitaskGXEDataBundle
```

Dispatch by:

```yaml
data:
  format: legacy_feature_label
```

Supported initial formats:

```text
legacy_feature_label
single_task_feature_label
single_task_supervised
multitask_gxe_prebuilt
```

### Single-Task Reader

Add:

```python
read_single_task_bundle(config: dict) -> DataBundle
```

Supported config patterns:

Feature + label:

```yaml
data:
  format: single_task_feature_label
  train_features: path/to/train_features.csv
  test_features: path/to/test_features.csv
  labels: path/to/labels.csv
```

Supervised split tables:

```yaml
data:
  format: single_task_supervised
  train_table: path/to/train.csv
  test_table: path/to/test.csv
```

Feature + label + split table:

```yaml
data:
  format: single_task_feature_label
  features: path/to/features.csv
  labels: path/to/labels.csv
  splits: path/to/sample_splits.csv
  fold: 0
  train_splits: ["train", "valid"]
  test_splits: ["test"]
```

The split-table mode is useful for `rice2k_shujun` baseline tasks.

### Multitask Reader

Add:

```python
read_multitask_gxe_bundle(config: dict) -> MultitaskGXEDataBundle
```

Expected config:

```yaml
data:
  format: multitask_gxe_prebuilt
  genotype_features:
    train: path/to/train_genotype.csv
    test: path/to/test_genotype.csv
  phenotype_table:
    train: path/to/train_multitask.csv
    test: path/to/test_multitask.csv
  traits: ["ETN", "SPY", "TGW"]
  environment_columns: ["location_Beijing", "location_Hunan"]
  mask_prefix: "mask_"
```

This replaces package-side phenotype pivoting.

### Task Manifest Runner

Add later in runner layer:

```python
run_task_from_manifest(manifest_path: str | Path, task_id: str, output_dir: str | Path | None = None) -> dict
```

Initial behavior:

- read one row from manifest
- map row fields into a normal `run_from_config` config
- execute one fold/task
- write task-level summary

The manifest schema remains project-owned. `gs-train` only requires a documented minimal subset.

## Runner Changes

Current `run_from_config` should change from direct data calls:

```python
from gs_train.data import load_data_bundle
data = load_data_bundle(...)
```

to:

```python
from gs_train.readers import read_data_bundle
data = read_data_bundle(config["data"])
```

Default behavior:

- If `data.format` is missing and legacy keys exist, use `legacy_feature_label`.
- This keeps old configs working.

## Tune Changes

Current `run_grid_search(...)` accepts separate feature and label paths. Keep this function for compatibility, but add a config-based variant:

```python
run_grid_search_from_config(data_config: dict, ...)
```

Then update `run_from_config` to call the config-based version when tuning is enabled.

## Migration Plan

### Phase 1: Documentation And Compatibility

- Add this design doc.
- Add data schema docs.
- Add `read_data_bundle(...)` dispatcher while keeping old functions.
- Route `run_from_config` through dispatcher.
- Add tests for current legacy behavior.

### Phase 2: New Readers

- Implement `single_task_supervised`.
- Implement split-table mode for project-generated feature + label files.
- Implement `multitask_gxe_prebuilt`.
- Add tests using small CSV fixtures.

### Phase 3: Manifest Runner

- Implement one-task manifest execution.
- Support task output directories by task id.
- Keep manifest generation in project repo.

### Phase 4: Deprecate Package-Side Multitask Construction

- Keep old `load_multitask_gxe_data_bundle` for one release cycle if needed.
- Add clear documentation that phenotype pivoting belongs in project scripts.
- Move or copy rice-specific construction examples into `rice2k_shujun`.

## Testing Strategy

Unit tests should cover:

- CSV and parquet reading.
- Missing file errors.
- Required column validation.
- Duplicate sample rejection in feature tables.
- Non-numeric feature and label handling.
- Feature column mismatch between train/test.
- Label/context columns merged into feature frame.
- Split-table train/test selection.
- Multitask prebuilt mask validation.
- Legacy config fallback when `data.format` is absent.

Minimal test fixtures should be tiny and live in tests, not in project result directories.

## Compatibility Risks

- Existing code imports `DataBundle` from `gs_train.data`; keep that stable.
- Existing trainers expect `data.train.X`, `data.train.y`, `data.test.X`, `data.test.y`; preserve these fields.
- GxE trainer expects `genotype_X`, `environment_X`, `y`, `mask`, `traits`; prebuilt reader must populate the same dataclass.
- `tune.py` currently constructs data once before Ray trials; config-based readers should preserve that behavior.

## Recommended Immediate Implementation

The first code change should be small:

1. Create `gs_train/readers.py`.
2. Move only dispatch logic into it.
3. Call existing `load_data_bundle(...)` for `legacy_feature_label`.
4. Update `runners.py` to use the dispatcher.
5. Add a legacy config fallback test.

This gives a stable extension point without destabilizing model code.

## Open Questions

- Whether formal project outputs should require PDF figures from `gs-train` directly, or keep package PNG diagnostics and let project aggregation produce PDFs.
- Whether task manifest execution should live in `gs-train` CLI as `gs-train run-task --manifest ... --task-id ...` or stay as a Python API first.
- Whether `pyproject.toml` should depend on package name `pyrrBLUP` while documenting import name `pyrrblup`, or switch optional dependency after verifying the install name in the target environment.

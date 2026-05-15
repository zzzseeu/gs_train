# rice2k Step 00-05 与 gs-train 对齐设计

## 背景

`rice2k_shujun` 的 GS 实验目录已经完成到 Step 06a baseline 聚合，当前结果位于：

```text
/share/org/YZWL/yzbsl_zhangchao/xinzhou/project/rice2k_shujun/results/gs_experiments/v01_blue_blup_snp_model_ablation
```

`gs-train` 当前稳定输入契约已经收敛为：

- 单任务标签：`sample,value,<optional context columns>`
- 单任务特征：`sample,<numeric feature columns>`
- 样本划分：`sample,split_group,cv_fold`
- 单任务配置：`data.format=single_task_feature_label`
- 多任务 GxE 配置：`data.format=multitask_gxe_prebuilt`

本设计只覆盖 `rice2k_shujun` 的 Step 00-05 到 `gs-train` 的输入与任务交接对齐。Step 06 以及之后的 baseline tuning、deep learning、multitask、Pareto selection 和 report 继续由项目层独立设计和实现。

## 目标

1. 让 Step 00-04 输出成为 `gs-train` 可直接读取的基础训练资产。
2. 让 Step 01 的主 split 输出改成 `gs-train` 标准格式。
3. 让 Step 05 在需要调用 `gs-train` 做 BLUE/BLUP 标签选择时，生成 Step 05 自己的 `gs-train` base config 和 manifest。
4. 保持 Step 05 manifest 与 Step 06 manifest 独立，避免不同实验目标之间共享任务定义。

## 非目标

- 不把 VCF 解析、AgroNT scoring、feature set 构造、BLUE/BLUP 校正迁入 `gs-train`。
- 不改变 Step 06 之后的项目层实验设计。
- 不要求 Step 06 复用 Step 05 的 `gs-train` manifest。
- 不在 Step 01 继续生成每个 fold 展开的 `train/valid/test` 显式 split 表。

## 当前差距

### Step 01 split 表格式不一致

当前 Step 01 主输出为：

```text
sample,fold,split,split_group
```

它是显式展开表：每个 internal CV 样本在每个 fold 下都有一行，`split` 表示该 fold 内的 `train`、`valid` 或 `test`。

当前 `gs-train` reader 使用的格式为：

```text
sample,split_group,cv_fold
```

它是 fold assignment 表：每个样本只出现一行，`cv_fold` 表示该样本所属外层 CV fold。每个训练任务通过 `data.heldout_cv_fold` 决定当前 heldout test fold，并通过 `data.validation` 在非 heldout 样本中产生 validation set。

### Step 05 尚未生成自己的 gs-train manifest

Step 05 当前以项目层脚本直接运行 BLUE/BLUP 标签选择模型比较。后续如果 Step 05 继续需要调用 `gs-train`，它应生成自己的 manifest，而不是复用或影响 Step 06 的 manifest。

### Step 06 不应承担 Step 01 标准化职责

Step 06 已经生成了一个 `gs_train_cv_splits.csv`，该文件格式接近 `gs-train` 标准 split 表。但 split 标准化属于 Step 01 的职责，不能由后续训练步骤临时补齐。

## 设计

### Step 00：标签资产

Step 00 保持当前输出：

```text
sample,value,location_Beijing,location_Fujian,...
```

约束：

- `sample` 可被 `gs-train` cast 为 string。
- `value` 必须为 numeric。
- `location_*` 作为 context columns 保留，并在单任务 reader 合并后作为数值特征进入训练。
- BLUE 和 BLUP 标签文件分别保存在独立目录，Step 05/06 按实验目标选择读取。

### Step 01：标准 split 资产

Step 01 主输出 `sample_splits.csv` 改为：

```text
sample,split_group,cv_fold
```

语义：

- 每个样本只出现一行。
- internal CV 样本：`split_group=internal_cv`，`cv_fold=<0..n_folds-1>`。
- external test 样本：`split_group=external_test`，`cv_fold=external`。
- `cv_fold` 是样本的外层 fold assignment，不是当前任务编号。
- Step 01 不再输出旧的 `fold,split` 显式展开表。

`validation_fraction` 不再用于在 Step 01 物化 valid 样本。它可以作为后续 `gs-train` base config 的默认 validation 参数，例如：

```yaml
data:
  validation:
    method: random
    fraction: 0.15
    seed: 20260513
```

由 `gs-train` 在每个 task 内部从 `cv_fold != heldout_cv_fold` 的 internal CV 样本中随机抽取 validation set。

### Step 02/03：feature set 资产

Step 02 和 Step 03 继续留在项目层：

- Step 02 构建 LD-pruned、GWAS-QTL、intersection、harmonized intersection、union 等 feature set 定义。
- Step 03 构建 AgroNT score 和 `agront_top_14856` feature set。

这些步骤输出 feature set index 和 variant list，供 Step 04 物化 genotype matrix。`gs-train` 不读取 VCF 或 feature set 定义文件。

### Step 04：genotype feature 资产

Step 04 保持输出：

```text
sample,<numeric SNP feature columns>
```

并继续维护：

```text
genotype_dataset_index.csv
```

约束：

- `sample` 唯一。
- SNP feature columns 必须可转为 numeric。
- 各 feature set 的 `genotype_path` 可被后续步骤写入自己的 `gs-train` manifest。
- Step 04 不依赖 Step 05 或 Step 06 的模型组合。

### Step 05：独立 gs-train 任务资产

Step 05 的实验目标是 BLUE/BLUP 标签选择。若 Step 05 使用 `gs-train` 运行模型比较，应在 `05_label_selection` 目录生成自己的任务资产：

```text
05_label_selection/gs_train_base_config.yaml
05_label_selection/gs_train_task_manifest.csv
```

`gs_train_base_config.yaml` 建议包含：

```yaml
task:
  type: ml
  model: ridge
  objective: single_task

data:
  format: single_task_feature_label
  splits: <step01/sample_splits.csv>
  validation:
    method: random
    fraction: 0.15
    seed: 20260513

model:
  params: {}

tuning:
  enabled: false

runtime:
  seed: 20260513

output:
  dir: <step05/gs_train_runs>
```

`gs_train_task_manifest.csv` 每行对应 Step 05 的一个独立 `gs-train` task，建议字段：

```text
task_id,phase,comparison_name,trait,label_method,feature_set,model,
task_type,objective,heldout_cv_fold,label_path,genotype_path,split_path,
output_dir,random_seed,status
```

字段语义：

- `phase=05_label_selection`
- `comparison_name=blue_blup_label_selection`
- `label_method` 是 `BLUE` 或 `BLUP`
- `label_path` 指向 Step 00 对应 label 文件
- `genotype_path` 指向 Step 04 对应 feature set 的 genotype matrix
- `split_path` 指向 Step 01 标准 `sample_splits.csv`
- `heldout_cv_fold` 为当前外层 test fold
- `output_dir` 位于 Step 05 自己的 `gs_train_runs` 或类似目录

Step 05 仍可在项目层聚合 `gs-train` 输出，生成：

```text
metrics_long.csv
predictions_long.csv
label_selection.csv
```

这些聚合结果属于 Step 05 的项目层产物。Step 06 可以读取 `label_selection.csv` 作为标签策略输入，但不能复用 Step 05 manifest。

## 数据流

```text
Step 00 labels
        |
        +--------------------------+
                                   |
Step 01 sample_splits.csv          |
        |                          |
        +------> Step 05 gs-train manifest -> Step 05 gs-train runs -> label_selection.csv
        |                          |
Step 04 genotype_dataset_index ----+
        ^
        |
Step 02/03 feature set definitions
```

Step 06 后续自行读取：

- Step 05 的 `label_selection.csv`
- Step 00 label files
- Step 01 `sample_splits.csv`
- Step 04 genotype dataset index

并生成 Step 06 自己的 manifest。

## 错误处理

Step 01 应在生成 split 前后检查：

- `n_folds >= 2`
- external test 样本存在于 common labels
- 每个样本在 `sample_splits.csv` 中只出现一次
- internal CV 样本每个 `cv_fold` 至少有 1 个样本
- `split_group` 只包含 `internal_cv` 和 `external_test`

Step 05 manifest 生成应检查：

- 每个 `label_path` 存在，并满足 `sample,value,...`
- 每个 `genotype_path` 存在，并满足 `sample,<numeric features>`
- `split_path` 存在，并满足 `sample,split_group,cv_fold`
- `heldout_cv_fold` 能在 split 表中选出 test 样本
- 每个 task 的 `output_dir` 唯一

## 测试与验证

建议新增或更新项目层测试：

1. Step 01 输出 `sample_splits.csv` 必须包含 `sample,split_group,cv_fold`。
2. Step 01 输出每个样本唯一。
3. external test 样本全部标记为 `split_group=external_test`，且不会被 `gs-train` reader 选入 train/valid/test。
4. 使用 Step 01 输出、Step 00 label、Step 04 genotype 构造一个最小 `single_task_feature_label` 配置，`gs_train.readers.read_data_bundle()` 能读出 train、valid、test。
5. Step 05 生成的 manifest 字段完整，且一行 manifest 能被 `gs-train` manifest runner merge 成有效 config。
6. Step 05 manifest 与 Step 06 manifest 文件路径不同，字段和输出目录互不依赖。

## 迁移影响

- 旧的显式 `sample,fold,split,split_group` 表不再作为 Step 01 主输出。
- 如果旧脚本需要显式 split，可在脚本内部即时从标准 split 和 validation 配置派生，但不再持久化为主契约。
- Step 06 中临时生成 `gs_train_cv_splits.csv` 的逻辑应在后续项目层改造中删除，改为直接使用 Step 01 的 `sample_splits.csv`。
- 任何下游脚本如果仍依赖 `split` 列，需要迁移到 `gs-train` 标准 split 语义。

## 自检

- 已检查未发现未完成内容。
- 范围限定在 Step 00-05 与 `gs-train` 的输入/manifest 对齐。
- Step 05 manifest 与 Step 06 manifest 的职责边界明确。
- Step 01 不再物化 validation；validation 由 `gs-train` 每个 task 根据 config 生成。

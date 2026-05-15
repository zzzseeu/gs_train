# gs-train

`gs-train` 是一个面向基因组选择（Genomic Selection, GS）的训练框架。它负责读取已经构建好的训练输入、训练模型、评估结果、导出预测和报告，不负责原始 VCF、表型 QC、BLUE/BLUP 校正或项目特异特征集构造。

项目层应先生成稳定的表格输入，例如：

- `sample,value` 格式的标签表。
- `sample,<numeric feature columns>` 格式的特征表。
- `sample,split_group,cv_fold` 格式的样本划分表。
- 可选的 task manifest，用于 HPC 或批量实验。

## 主要能力

- 单任务回归和分类训练：LightGBM、rrBLUP、GBLUP、Ridge、ElasticNet、RandomForest。
- 深度学习训练：MLP、GxE cross-attention。
- 统一 reader：`single_task_feature_label` 和 `multitask_gxe_prebuilt`。
- 统一 split 语义：`heldout_cv_fold` 作为当前外层测试折，`validation.method=random` 从非 heldout 样本中抽取验证集。
- Ray Tune 网格搜索：trial 在 `train` 上训练、用 `valid` 选择超参，最终用 `train+valid` 重新训练并在 `test` 上评估。
- Manifest 批量执行：一行 manifest 对应一个独立训练任务。
- 标准输出：`run_summary.json`、`metrics.json`、`test_predictions.csv`、CV 表、调参 summary 和 trial CSV。

## 安装

基础训练依赖：

```bash
pip install -e .
```

按需安装可选依赖：

```bash
pip install -e ".[tune]"
pip install -e ".[dl]"
pip install -e ".[gblup]"
pip install -e ".[report]"
pip install -e ".[all]"
```

在参考环境中，深度学习、GxE 和 `pyrrblup` 相关流程推荐使用 `dl_train` 环境。

## 快速开始

仓库提供了一个小型 toy 数据集和几份配置，可从仓库根目录运行。

### 单任务 Ridge 训练

```bash
gs-train --config examples/single_task_ridge.yaml
```

该示例读取：

```text
examples/data/single_task_features.csv
examples/data/single_task_labels.csv
examples/data/sample_splits.csv
```

输出写入：

```text
runs/examples/ridge/
```

### LightGBM 网格搜索

```bash
gs-train --config examples/single_task_lightgbm_tuning.yaml
```

该示例启用 `tuning.enabled=true`。调参流程为：

1. 每个 trial 只在 `DataBundle.train` 上训练。
2. 每个 trial 只用 `DataBundle.valid` 指标选择超参。
3. 最佳参数会在 `train+valid` 上重新训练。
4. 最终指标只在 `DataBundle.test` 上计算。

调参输出包括：

```text
grid_search_summary.json
grid_search_trials.csv
ray_results/
ray_tune/<trial>/
```

### Multitask GxE 示例

```bash
gs-train --config examples/multitask_gxe_tuning.yaml
```

该示例展示预构建多任务 GxE 输入格式：

```text
sample,environment_signature,<environment columns>,<trait columns>,mask_<trait columns>
sample,<numeric genotype feature columns>
```

多任务 GxE 依赖深度学习栈，运行前需要安装 `.[dl]`，调参还需要 `.[tune]`。

### Manifest 批量运行

```bash
gs-train \
  --config examples/manifest_base.yaml \
  --manifest examples/task_manifest.csv \
  --output-dir runs/examples/batch
```

Manifest 行会覆盖 base YAML 中的模型、输入路径、fold、seed 和输出目录。批量运行会写出：

```text
manifest_run_summary.json
manifest_run_summary.csv
```

## 配置结构

最小单任务配置：

```yaml
task:
  type: ml
  model: ridge

data:
  format: single_task_feature_label
  features: examples/data/single_task_features.csv
  labels: examples/data/single_task_labels.csv
  splits: examples/data/sample_splits.csv
  heldout_cv_fold: 1
  validation:
    method: random
    fraction: 0.25
    seed: 42

model:
  params:
    alpha: 1.0

tuning:
  enabled: false

runtime:
  seed: 42

output:
  dir: runs/examples/ridge
```

启用网格搜索：

```yaml
tuning:
  enabled: true
  metric: valid_rmse
  mode: min
  param_grid:
    alpha: [0.1, 1.0, 10.0]
  resources_per_trial:
    cpu: 2
  max_concurrent_trials: 2
```

如果 `tuning.param_grid` 缺省或为空，`gs-train` 会使用模型默认小网格；非空自定义网格会完全覆盖默认网格。

## 输入约定

单任务标签表：

```text
sample,value,<optional context columns>
```

特征表：

```text
sample,<numeric feature columns>
```

划分表：

```text
sample,split_group,cv_fold
```

推荐划分语义：

```text
test = split_group == "internal_cv" and cv_fold == heldout_cv_fold
train_valid_pool = split_group == "internal_cv" and cv_fold != heldout_cv_fold
valid = random fraction of train_valid_pool
train = train_valid_pool - valid
```

`split_group=external_test` 的样本不会进入内部训练、验证、调参或 heldout fold 评估。

## 输出约定

常见输出文件：

```text
run_summary.json
metrics.json
test_predictions.csv
cv_fold_metrics.csv
cv_summary.csv
cv_fold_predictions.csv
model_manifest.json
```

调参输出文件：

```text
grid_search_summary.json
grid_search_trials.csv
ray_results/
ray_tune/<trial>/
```

指标命名规则：

- 最终测试指标使用 raw metric names，例如 `rmse`、`mae`、`r2`、`pearson`、`accuracy`、`f1`。
- 内部 CV 汇总使用 `cv_mean_<metric>` 和 `cv_std_<metric>`。
- Ray Tune 验证指标使用 `valid_<metric>`。
- 项目级长表聚合应使用 `evaluation_set` 区分 `valid`、`test_fold`、`external_test` 和 `cv_summary`。

## 设计边界

`gs-train` 不应包含项目特异的数据构建逻辑。以下工作应放在项目仓库或实验脚本中：

- 原始 VCF 解析和 dosage 矩阵构建。
- 表型 QC、BLUE/BLUP 校正和 label policy。
- GWAS/QTL/LD-pruned/intersection/union 等特征集定义。
- trait、location、year、replicate 等项目规则。
- HPC 任务拆分和项目级汇总图表。

`gs-train` 保持为训练、评估、调参、报告和稳定训练输入读取框架。

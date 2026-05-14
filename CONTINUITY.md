# CONTINUITY

## Current Stage

`gs-train` 当前处于训练框架稳定化与数据边界重构实现阶段。

当前已确认的问题是：包内 `gs_train.data` 同时承担了数据读取、schema 校验、样本对齐、label 合并、GxE 多任务 phenotype 构造、环境 one-hot 解析等职责；而实际科研项目如 `rice2k_shujun` 已经在项目层生成训练就绪的 label、genotype matrix、split 和 task manifest。这导致项目层数据构建与包内 data 模块职责重复。

推荐方向：将数据集生成构造从 `gs-train` 中解耦。`gs-train` 保留统一数据读取接口、数据容器、schema 校验、训练入口、模型实现、评估和报告；项目或实验目录负责从原始 VCF/表型/QC/特征选择结果构建训练就绪数据。当前主线正在把 `DataBundle.valid` 从 reader 贯通到 runner summary，后续再决定各模型如何消费 validation set。

## Latest Completed Tasks

- 查看了 `gs_train.data`、`gs_train.runners`、`gs_train.interfaces`、`gs_train.tune` 和主要模型实现。
- 查看了参考项目：
  - `/share/org/YZWL/yzbsl_zhangchao/xinzhou/project/rice2k_shujun`
  - GS v01 已生成训练就绪的 label 文件、genotype 矩阵、sample split、label selection、baseline task manifest。
- 新增长期连续性文件：
  - `CONTINUITY.md`
  - `PROJECT_CONTEXT.md`
  - `AGENTS.md`
- 新增数据接口解耦设计与实施计划：
  - `docs/superpowers/specs/2026-05-14-gs-train-data-interface-decoupling-design.md`
  - `docs/superpowers/plans/2026-05-14-gs-train-data-interface-decoupling.md`
- 初始化 Git 版本控制：
  - repository root: `/share/org/YZWL/yzbsl_zhangchao/xinzhou/gs_train`
  - default branch: `main`
  - `.gitignore` 已排除 `build/`、`*.egg-info/`、`__pycache__/`、`.pytest_cache/` 等生成物。
- 在隔离 worktree 中实现数据接口解耦第一阶段：
  - branch: `feature/data-interface-decoupling`
  - worktree: `/share/org/YZWL/yzbsl_zhangchao/xinzhou/gs_train/.worktrees/data-interface-decoupling`
  - 新增 `gs_train/readers.py`
  - `run_from_config` 单任务路径改为通过 `read_data_bundle(config["data"])`
  - tuning 路径新增 `run_grid_search_from_config(data_config=...)`
  - 旧 `run_grid_search(train_feature_path, test_feature_path, label_path, ...)` 保持兼容。
- 新增测试：
  - `tests/test_readers.py`
  - `tests/test_runners_reader_dispatch.py`
  - `tests/test_tune_reader_dispatch.py`
  - 当前验证：`python -m pytest -q` 通过 7 tests。
- 在隔离 worktree 中实现 split-aware single-task reader：
  - branch: `feature/split-aware-reader`
  - worktree: `/share/org/YZWL/yzbsl_zhangchao/xinzhou/gs_train/.worktrees/split-aware-reader`
  - `single_task_feature_label` 支持 `features + labels + splits + fold`
  - 默认 `train_splits=["train"]`，默认 `test_splits=["test"]`
  - 可显式设置 `train_splits=["train", "valid"]`
  - 按 `sample` 从 split 表选择 fold 内 train/test 样本，再与 label 和 feature 表对齐。
  - 新增公开 helper `build_dataset_from_frames(...)`，避免 reader 依赖私有 `_build_dataset_from_frames(...)`。
  - 当前验证：`python -m pytest -q` 通过 9 tests。
- 在隔离 worktree 中修正正式 CV fold 语义：
  - branch: `feature/cv-fold-reader`
  - worktree: `/share/org/YZWL/yzbsl_zhangchao/xinzhou/gs_train/.worktrees/cv-fold-reader`
  - 推荐 split 表语义改为 `sample,split_group,cv_fold`
  - `cv_fold` 表示样本所属外层 CV 折，不再表示任务编号。
  - `heldout_cv_fold` 表示当前训练任务留作 CV evaluation 的折。
  - validation 可用 `validation: {method: cv_fold, cv_fold: <fold>}` 从非 heldout 样本中指定验证折。
  - `manifest` 不是必需参数；manifest 仅用于批量/正式实验调度。
  - 当前验证：`python -m pytest -q` 通过 11 tests。
- 在隔离 worktree 中实现主线 random validation：
  - branch: `feature/random-validation-reader`
  - worktree: `/share/org/YZWL/yzbsl_zhangchao/xinzhou/gs_train/.worktrees/random-validation-reader`
  - `validation.method=random` 从 `cv_fold != heldout_cv_fold` 的 internal CV 样本中按 seed 抽取验证集。
  - `validation.fraction` 必须在 `(0, 1)` 内，默认可由 config 提供。
  - external test 样本不参与 random validation。
  - 当前验证：`python -m pytest -q` 通过 13 tests。
- 在隔离 worktree 中实现 runner 对可选 validation set 的基础接线：
  - branch: `feature/valid-runner-summary`
  - worktree: `/share/org/YZWL/yzbsl_zhangchao/xinzhou/gs_train/.worktrees/valid-runner-summary`
  - `run_from_config` 将 reader 返回的完整 `DataBundle` 传给 trainer。
  - 若 `DataBundle.valid` 存在，`run_summary.json` 记录 `valid_size` 与 `data_filtering.valid`。
  - 当前验证：`python -m pytest -q` 通过 13 tests；`python -m py_compile gs_train/*.py gs_train/models/*.py gs_train/reporting/*.py` 通过。
- 新增稳定 I/O schema 文档基础版：
  - branch: `docs/schema-contracts`
  - worktree: `/share/org/YZWL/yzbsl_zhangchao/xinzhou/gs_train/.worktrees/schema-contracts`
  - 新增 `docs/schemas/training_io_schema.md`
  - 覆盖 single-task label、feature、split assignment、DataBundle、task manifest、run summary、metrics.json、CV metrics、prediction、metrics_long 聚合长表。
  - 回补 `docs/superpowers/specs/2026-05-14-gs-train-data-interface-decoupling-design.md` 中 metrics 和 prediction 输出 contract。
- 确认 `rice2k_shujun` 当前 label 文件格式：

```text
sample,value,location_Beijing,location_Fujian,...
```

- 确认 `rice2k_shujun` 当前 genotype 文件格式：

```text
sample,Chr1:...,Chr2:..., ...
```

- 确认 `rice2k_shujun` 当前 task manifest 已包含：

```text
task_id,phase,comparison_name,trait,label_method,feature_set,model,fold,
label_path,genotype_path,n_train_rows_for_memory,row_count_basis,n_features,
queue,cpus,memory_gb_limit,gpu_count,resource_reason,random_seed,status
```

## Key Decisions

- `gs-train` 不应长期负责项目特异的数据集构造。
- 项目层或实验层应负责：
  - 原始 VCF 解析与 dosage 矩阵生成
  - SNP feature set 构建
  - AgroNT/GWAS-QTL/LD-pruned/intersection/union 等特征集定义
  - BLUE/BLUP label 生成
  - trait/location/year/replicate 规则
  - sample split、external test、fold 划分
  - label policy 和 task manifest
- `gs-train` 应负责：
  - 读取训练就绪表格或 manifest
  - 校验稳定 schema
  - 合并 feature 与 label
  - 过滤缺失样本并记录过滤统计
  - 提供 `DataBundle` / multitask bundle
  - 调用 LightGBM、rrBLUP、MLP、GxE Transformer 等 trainer
  - 输出 metrics、predictions、model artifact、report
- 保留向后兼容接口：
  - 当前 `data.train_features`
  - 当前 `data.test_features`
  - 当前 `data.labels`
  - 当前 `load_data_bundle(...)`
- 已实现兼容 reader dispatcher：
  - 缺省 `data.format` 且存在 `train_features/test_features/labels` 时自动推断为 `legacy_feature_label`
  - 未知 `data.format` 抛出清晰 `ValueError`
  - runner/tune 通过 config-based reader 进入数据加载层。
- 已实现 `single_task_feature_label` split-aware 数据读取：
  - 旧三路径模式仍可用：`train_features/test_features/labels`
  - 新增 fold 模式：`features/labels/splits/fold`
  - location one-hot 等 label context columns 会保留并并入训练特征。
- 已修正推荐数据划分语义：
  - Step01 应输出样本所属折：`sample,split_group,cv_fold`
  - 训练任务通过 `heldout_cv_fold` 决定当前 test/evaluation fold
  - `external_test` 样本不进入 internal CV train/valid/test 选择
  - `DataBundle` 支持可选 `valid`，runner summary 已记录 validation set 规模和过滤统计。
  - 现有 trainer 暂未统一消费 `valid`；后续需按模型族明确用途。
- 主线 validation 策略：
  - 推荐 `validation.method=random`
  - `test = cv_fold == heldout_cv_fold`
  - `train_valid_pool = internal_cv 且 cv_fold != heldout_cv_fold`
  - `valid` 从 `train_valid_pool` 中按 `fraction + seed` 随机抽取
  - `train = train_valid_pool - valid`
- 统一数据划分适用于所有模型族：
  - LightGBM/MLP 可用 validation set 做 early stopping 或调参监控。
  - rrBLUP/GBLUP/Ridge/ElasticNet 可使用相同 train/valid/test 结构做 `cv_eval`、模型选择和最终评估。
  - 外部测试集始终与训练、验证、内部 CV evaluation 隔离。
- 新增推荐接口：
  - 单任务 tabular reader：读取 `features + labels` 或已合并的 supervised table
  - 多任务 GxE reader：读取项目层预构建的 genotype table、environment table、trait matrix、mask matrix
  - task manifest runner：按 task manifest 中的一行或一组行训练，便于 HPC 并行。
- 输出 schema 决策：
  - `metrics.json` 保存当前 run 的测试/最终评估指标和 CV summary 指标。
  - 测试/最终评估指标使用原始指标名，如 `rmse`、`mae`、`r2`、`pearson`、`accuracy`、`f1`。
  - 内部 CV 汇总指标使用 `cv_mean_<metric>` 和 `cv_std_<metric>`。
  - `cv_fold_metrics.csv` 为每个内部 CV fold 一行。
  - `cv_summary.csv` 使用 `metric,mean,std`。
  - `test_predictions.csv` 使用 `observed` 和 `predicted`。
  - 批量聚合推荐 `metrics_long.csv`，字段包括 `phase,comparison_name,evaluation_set,trait,location,label_method,feature_set,model,heldout_cv_fold,metric,value`。
- `gs_train.data.load_multitask_gxe_data_bundle` 中从多个 phenotype 文件构造 multitask wide frame 的逻辑应迁出 `gs-train`，放在项目层脚本中。

## Current Best Results

- `gs-train` 当前已具备基础训练框架：
  - CLI：`gs-train = gs_train.cli:main`
  - 配置入口：YAML config + CLI overrides
  - ML models：LightGBM regression/classification、rrBLUP
  - DL models：Lightning MLP、GxE cross-attention
  - Tuning：Ray Tune grid search
  - Reporting：Jinja2 HTML / WeasyPrint PDF
- `rice2k_shujun` 当前 GS v01 项目数据状态：
  - fixed external test：25 samples
  - VCF 与 split 交集：1,982 samples
  - internal modeling samples：1,957 samples, 5 folds
  - LD-pruned feature set：97,448 SNPs
  - GWAS-QTL feature set：14,856 SNPs
  - strict intersection：29 SNPs
  - harmonized intersection：86 SNPs, 57 sites require dosage flip
  - union：112,275 SNPs
  - Step 06 baseline task manifest 已生成，等待训练入口实现。

## Active Problems

- `gs_train.data` 目前职责过重，混合了通用读取接口和 rice-like 项目构造逻辑。
- `gs_train.interfaces.BaseTrainer.fit` 类型依赖 `DataBundle`，未来需要允许 single-task bundle 与 multitask bundle 的清晰协议。
- `DataBundle.valid` 已能从 reader 进入 runner summary，但 LightGBM、MLP、rrBLUP 等 trainer 尚未形成统一 validation 消费策略。
- metrics schema 已有文档基础版，但代码层还没有统一的 metrics/prediction writer 或 schema validator。
- 当前部分 trainer 可能将 `NaN` 写入 JSON；目标 schema 要求缺失或未定义指标写为 `null`，后续需要统一 sanitizer。
- 当前 plotting 默认输出 PNG；科研项目规则倾向 PDF，需要在后续报告/图表规范中统一。
- 当前 `pyproject.toml` optional dependency 写的是 `pyrrBLUP`，但项目规则确认 Python import 名为 `pyrrblup`，后续需要核对包名与 import 名。

## Failed Attempts

- 不建议继续在 `gs-train` 内扩展项目特异数据构造逻辑。原因：
  - 会复制每个项目自己的 phenotype/QC/VCF/feature-set 规则。
  - 会让训练框架依赖具体实验设计。
  - 会增加维护成本，并使同一训练框架难以复用于其他作物或其他数据组织方式。
- 不建议一次性删除 `gs_train.data` 现有接口。原因：
  - 当前 runner、tune、trainer、reporting 已依赖 `DataBundle`。
  - 参考项目当前训练准备可能仍可复用旧三路径接口。
  - 应以兼容迁移方式演进。

## Next Steps

1. 增加 task manifest 批量执行入口：
   - manifest 不是单次训练必需参数。
   - manifest runner 负责把默认 YAML 与每行 task overrides 合并。
   - 每行 task 可覆盖 `heldout_cv_fold`、模型、输入路径、输出路径、seed 和资源字段。
2. 明确各模型对 validation set 的消费策略：
   - LightGBM/MLP：用于 early stopping、调参监控或模型选择。
   - rrBLUP/GBLUP/Ridge/ElasticNet：用于统一 `cv_eval` 和稳定性评估，最终 test fold 不参与调参。
3. 实现 metrics/prediction schema helper：
   - 统一 `metrics.json`、`cv_fold_metrics.csv`、`cv_summary.csv`、`test_predictions.csv` 的写出规则。
   - 将 `NaN` / `Infinity` 统一清洗为 JSON `null`。
   - 为 `metrics_long.csv` 聚合预留标准字段。
4. 继续迁出或标记弃用包内项目特异构造逻辑，保留通用 reader、schema 校验和 `DataBundle`。
5. 为 reader 和 metrics schema 添加更多小型单元测试，覆盖样本对齐、重复 sample、特征列不一致、mask 校验、metric name 规范。

## Important File Paths

`gs-train` package:

```text
/share/org/YZWL/yzbsl_zhangchao/xinzhou/gs_train/
/share/org/YZWL/yzbsl_zhangchao/xinzhou/gs_train/pyproject.toml
/share/org/YZWL/yzbsl_zhangchao/xinzhou/gs_train/gs_train/data.py
/share/org/YZWL/yzbsl_zhangchao/xinzhou/gs_train/gs_train/runners.py
/share/org/YZWL/yzbsl_zhangchao/xinzhou/gs_train/gs_train/interfaces.py
/share/org/YZWL/yzbsl_zhangchao/xinzhou/gs_train/gs_train/tune.py
/share/org/YZWL/yzbsl_zhangchao/xinzhou/gs_train/gs_train/models/
/share/org/YZWL/yzbsl_zhangchao/xinzhou/gs_train/docs/schemas/training_io_schema.md
```

Reference project:

```text
/share/org/YZWL/yzbsl_zhangchao/xinzhou/project/rice2k_shujun/
/share/org/YZWL/yzbsl_zhangchao/xinzhou/project/rice2k_shujun/scripts/gs_experiments/
/share/org/YZWL/yzbsl_zhangchao/xinzhou/project/rice2k_shujun/results/gs_experiments/v01_blue_blup_snp_model_ablation/
```

Reference training-ready outputs:

```text
results/gs_experiments/v01_blue_blup_snp_model_ablation/00_inputs/single_task_labels/
results/gs_experiments/v01_blue_blup_snp_model_ablation/01_splits/sample_splits.csv
results/gs_experiments/v01_blue_blup_snp_model_ablation/04_genotype_dataset/genotype_features/
results/gs_experiments/v01_blue_blup_snp_model_ablation/04_genotype_dataset/genotype_dataset_index.csv
results/gs_experiments/v01_blue_blup_snp_model_ablation/06_baseline_models/task_manifest.csv
```

## Runtime Environment

- Current shell context:

```text
cwd: /share/org/YZWL/yzbsl_zhangchao/xinzhou/gs_train
timezone: Asia/Shanghai
date: 2026-05-14
```

- Current base Python check from `gs_train` root:

```text
python 3.12.0
numpy 2.3.4
pandas 2.3.3
sklearn 1.7.2
```

- Current base environment missing model dependencies:

```text
lightgbm: missing
torch: missing
lightning: missing
ray: missing
pyrrblup: missing
```

- Project-level known environments from `rice2k_shujun`:

```text
bioinfo-py: common Python analysis, QC, plotting, tabular processing
dl_train: deep learning / model training workflows; pyrrblup expected here
rrblup: R BLUE/BLUP correction with lme4, readr, dplyr, jsonlite, emmeans
R-4.3.1: alternative R environment for BLUE-related packages
```

- HPC rules inherited from reference project:

```text
c01: CPU jobs, memory = 11GB per requested CPU
g02: GPU jobs, 4 x NVIDIA Tesla L20, every 16 CPUs allocates 1 GPU
Use csub < path/to/job_script.sh so #CSUB directives are parsed.
Prefer /share/apps/anaconda3/bin/conda run -n <env> <command> in job scripts.
```

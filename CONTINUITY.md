# CONTINUITY

## Current Stage

`biotrainkit` 当前处于训练框架稳定化与数据边界重构实现阶段。

当前已确认的问题是：包内 `biotrainkit.data` 同时承担了数据读取、schema 校验、样本对齐、label 合并、GxE 多任务 phenotype 构造、环境 one-hot 解析等职责；而实际科研项目如 `rice2k_shujun` 已经在项目层生成训练就绪的 label、genotype matrix、split 和 task manifest。这导致项目层数据构建与包内 data 模块职责重复。

推荐方向：将数据集生成构造从 `biotrainkit` 中解耦。`biotrainkit` 保留统一数据读取接口、数据容器、schema 校验、训练入口、模型实现、评估和标准训练产物输出；项目或实验目录负责从原始 VCF/表型/QC/特征选择结果构建训练就绪数据。当前单任务 YAML 已收敛为 `single_task_feature_label`，多任务 GxE 读取接口已收敛为 `multitask_gxe_prebuilt`，manifest runner 已支持批量任务。

## Latest Completed Tasks

- 删除包内报告生成模块：
  - 移除 `biotrainkit.reporting` 和 HTML/PDF 模板目录。
  - 移除 CLI 报告参数、`report` optional extra、模板 package-data，以及 runner 中的自动报告生成逻辑。
  - `biotrainkit` 继续保留训练、评估、预测、metrics 和模型产物输出；正式报告/图表由项目层聚合生成。
- 完成 BioTrainKit 统一重命名：
  - Python import 包、发布包名和 CLI 命令均统一为 `biotrainkit`。
  - 不保留旧 console script。
  - 源码、测试和文档已迁移到 `biotrainkit` 命名。
  - `public_torch_py312` 环境已安装新的 `biotrainkit` editable 包。
- 完成 validation-set Ray Tune 网格搜索合同实现：
  - 新增 `biotrainkit/tuning_contracts.py`，集中维护支持 tuning 的模型、默认小网格、默认 selection metric/mode，以及 custom/default grid resolution。
  - `tuning.enabled=true` 现在要求 reader 产出 `valid`；trial 只用 `train` 训练，只用 `valid` 指标选择，不使用 `test`。
  - tuned final model 会在 `train+valid` 上重新训练，然后只在 `test` 上做最终评估。
  - trainer/evaluator 返回 raw metric names；tuning 层统一加 `valid_` 前缀并过滤 `None/NaN/Inf` 指标。
  - 已覆盖 `lightgbm`、`lightgbm_binary`、`lightgbm_multiclass`、`rrblup`、`gblup`、`ridge`、`elasticnet`、`random_forest`、`mlp`、`gxe_cross_attention`。
  - GxE multitask metrics 新增 `masked_rmse`，默认 tuning metric 为 `valid_masked_rmse`。
  - tuning runner 读取数据一次并将同一份 bundle 传入 Ray Tune；空或缺省 `param_grid` 使用默认网格，非空 custom grid 完全覆盖默认。
  - 新增 tuning 输出：`grid_search_summary.json`、`grid_search_trials.csv`、`ray_results/`、`ray_tune/<trial>/`。
- 新增经典单任务回归模型支持：
  - `gblup` 使用 `pyrrblup.mixed_solve(y, K=...)`，从训练 genotype 特征构造 genomic relationship matrix，并保留训练集标准化参数用于新样本预测。
  - `ridge` 使用 `sklearn.linear_model.Ridge`。
  - `elasticnet` 使用 `sklearn.linear_model.ElasticNet`。
  - `random_forest` 使用 `sklearn.ensemble.RandomForestRegressor`。
  - 新增共享 trainer：`biotrainkit/models/classical_regression.py`。
  - 四个模型已接入 `ML_MODELS`、`DEFAULT_PARAM_GRID` 和 `ml_trainer_factory`，接口与现有 ML trainer 一致。
  - 新增测试：`tests/test_classical_sklearn_models.py`。
  - GBLUP 测试通过 fake `pyrrblup` 验证必须调用 `mixed_solve(y, K=...)`，不再因基础环境缺少真实 `pyrrblup` 而跳过。
- 完成第一批 classical 模型网格搜索兼容：
  - `tune.py` 不再假设所有 CV 结果都有 LightGBM 风格的 `best_iteration`。
  - `ridge`、`elasticnet`、`random_forest` 可通过 Ray Tune 路径使用内部 CV `rmse` 做 selection metric。
  - CLI `--model` choices 已补齐 `rrblup/gblup/ridge/elasticnet/random_forest`。
  - 新增测试覆盖 classical CV metrics without `best_iteration`、best-result 数值提取、CLI classical model override。
- 查看了 `biotrainkit.data`、`biotrainkit.runners`、`biotrainkit.interfaces`、`biotrainkit.tune` 和主要模型实现。
- 查看了参考项目：
  - `/share/org/YZWL/yzbsl_zhangchao/xinzhou/project/rice2k_shujun`
  - GS v01 已生成训练就绪的 label 文件、genotype 矩阵、sample split、label selection、baseline task manifest。
- 新增长期连续性文件：
  - `CONTINUITY.md`
  - `PROJECT_CONTEXT.md`
  - `AGENTS.md`
- 历史设计/计划文档已从仓库移除；稳定接口说明保留在 `docs/schemas/`。
- 初始化 Git 版本控制：
  - repository root: `/share/org/YZWL/yzbsl_zhangchao/xinzhou/biotrainkit`
  - default branch: `main`
  - `.gitignore` 已排除 `build/`、`*.egg-info/`、`__pycache__/`、`.pytest_cache/` 等生成物。
- 在隔离 worktree 中实现数据接口解耦第一阶段：
  - branch: `feature/data-interface-decoupling`
  - worktree: `/share/org/YZWL/yzbsl_zhangchao/xinzhou/biotrainkit/.worktrees/data-interface-decoupling`
  - 新增 `biotrainkit/readers.py`
  - `run_from_config` 单任务路径改为通过 `read_data_bundle(config["data"])`
  - tuning 路径新增 `run_grid_search_from_config(data_config=...)`
- 新增测试：
  - `tests/test_readers.py`
  - `tests/test_runners_reader_dispatch.py`
  - `tests/test_tune_reader_dispatch.py`
  - 当前验证：`python -m pytest -q` 通过 7 tests。
- 在隔离 worktree 中实现 split-aware single-task reader：
  - branch: `feature/split-aware-reader`
  - worktree: `/share/org/YZWL/yzbsl_zhangchao/xinzhou/biotrainkit/.worktrees/split-aware-reader`
  - `single_task_feature_label` 统一为 `features + labels + splits + heldout_cv_fold`
  - 按 `sample,split_group,cv_fold` 从 split 表选择 train/valid/test 样本，再与 label 和 feature 表对齐。
  - 新增公开 helper `build_dataset_from_frames(...)`，避免 reader 依赖私有 `_build_dataset_from_frames(...)`。
  - 当前验证：`python -m pytest -q` 通过 9 tests。
- 在隔离 worktree 中修正正式 CV fold 语义：
  - branch: `feature/cv-fold-reader`
  - worktree: `/share/org/YZWL/yzbsl_zhangchao/xinzhou/biotrainkit/.worktrees/cv-fold-reader`
  - 推荐 split 表语义改为 `sample,split_group,cv_fold`
  - `cv_fold` 表示样本所属外层 CV 折，不再表示任务编号。
  - `heldout_cv_fold` 表示当前训练任务留作 CV evaluation 的折。
  - validation 可用 `validation: {method: cv_fold, cv_fold: <fold>}` 从非 heldout 样本中指定验证折。
  - `manifest` 不是必需参数；manifest 仅用于批量/正式实验调度。
  - 当前验证：`python -m pytest -q` 通过 11 tests。
- 在隔离 worktree 中实现主线 random validation：
  - branch: `feature/random-validation-reader`
  - worktree: `/share/org/YZWL/yzbsl_zhangchao/xinzhou/biotrainkit/.worktrees/random-validation-reader`
  - `validation.method=random` 从 `cv_fold != heldout_cv_fold` 的 internal CV 样本中按 seed 抽取验证集。
  - `validation.fraction` 必须在 `(0, 1)` 内，默认可由 config 提供。
  - external test 样本不参与 random validation。
  - 当前验证：`python -m pytest -q` 通过 13 tests。
- 在隔离 worktree 中实现 runner 对可选 validation set 的基础接线：
  - branch: `feature/valid-runner-summary`
  - worktree: `/share/org/YZWL/yzbsl_zhangchao/xinzhou/biotrainkit/.worktrees/valid-runner-summary`
  - `run_from_config` 将 reader 返回的完整 `DataBundle` 传给 trainer。
  - 若 `DataBundle.valid` 存在，`run_summary.json` 记录 `valid_size` 与 `data_filtering.valid`。
  - 当前验证：`python -m pytest -q` 通过 13 tests；`python -m py_compile biotrainkit/*.py biotrainkit/models/*.py` 通过。
- 新增稳定 I/O schema 文档基础版：
  - branch: `docs/schema-contracts`
  - worktree: `/share/org/YZWL/yzbsl_zhangchao/xinzhou/biotrainkit/.worktrees/schema-contracts`
  - 新增 `docs/schemas/training_io_schema.md`
  - 覆盖 single-task label、feature、split assignment、DataBundle、task manifest、run summary、metrics.json、CV metrics、prediction、metrics_long 聚合长表。
  - metrics 和 prediction 输出 contract 已收敛到 `docs/schemas/training_io_schema.md`。
- 实现 task manifest 批量 runner：
  - branch: `feature/task-manifest-runner`
  - worktree: `/share/org/YZWL/yzbsl_zhangchao/xinzhou/biotrainkit/.worktrees/task-manifest-runner`
  - 新增 `run_manifest_from_config(base_config, manifest_path, task_ids=None, output_dir=None, fail_fast=False)`
  - CLI 新增 `--manifest`、`--task-id`、`--manifest-fail-fast`
  - manifest 行会覆盖普通 YAML config 中的 `model`、`features/genotype_path`、`labels/label_path`、`heldout_cv_fold/fold`、`random_seed/seed`、`output_dir`
  - 批量输出 `manifest_run_summary.json` 和 `manifest_run_summary.csv`
  - 新增测试 `tests/test_manifest_runner.py`、`tests/test_cli_manifest.py`
- 收敛单任务 YAML 到唯一版本：
  - 只支持 `data.format=single_task_feature_label`
  - 数据字段统一为 `features`、`labels`、`splits`、`heldout_cv_fold`、`validation`
  - CLI 移除数据路径覆盖参数，避免命令行继续暴露第二套数据入口
  - `readers.py` 移除三路径和预定义 split 读取分支
  - `tune.py` 只保留 `run_grid_search_from_config(data_config=...)`
- 明确模型 validation 使用语义：
  - 新增 `docs/schemas/model_validation_usage.md`
  - 非 tuning `fit()` 路径保留历史内部 CV on `data.train` 行为。
  - tuning 路径已统一使用 `DataBundle.valid` / `MultitaskGXEDataBundle.valid` 做模型选择，并在 `train+valid` 上做 final refit。
- 在隔离 worktree 中实现 prebuilt multi-task GxE reader 与 runner 接线：
  - branch: `feature/multitask-prebuilt`
  - worktree: `/share/org/YZWL/yzbsl_zhangchao/xinzhou/biotrainkit/.worktrees/multitask-prebuilt`
  - merged to `main`: commit `0039e9d`
  - 新增 `data.format=multitask_gxe_prebuilt`
  - 多任务 YAML 统一为 `genotype_features + phenotype_table + splits + heldout_cv_fold + traits + environment_columns`
  - 多任务 phenotype 表允许同一样本多环境行，schema 为 `sample,environment_signature,<environment columns>,<trait columns>,mask_<trait columns>`
  - 多任务 reader 使用与单任务一致的 `sample,split_group,cv_fold` 和 `validation.method=random/cv_fold` 语义。
  - `run_from_config` 的 `objective=multitask_regression` 路径改为通过 `read_data_bundle(config["data"])`，不再直接调用旧 `load_multitask_gxe_data_bundle`。
  - manifest runner 对多任务行支持 `genotype_path/features -> data.genotype_features` 和 `phenotype_table/phenotype_path/multitask_table -> data.phenotype_table`。
- 已在 `dl_train` 环境中安装当前主线最新 `biotrainkit`：
  - install mode: editable local install
  - source: `/share/org/YZWL/yzbsl_zhangchao/xinzhou/biotrainkit`
  - current main commit at install time: `e62f103`
  - verified formats: `single_task_feature_label`, `multitask_gxe_prebuilt`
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

- `biotrainkit` 不应长期负责项目特异的数据集构造。
- 项目层或实验层应负责：
  - 原始 VCF 解析与 dosage 矩阵生成
  - SNP feature set 构建
  - AgroNT/GWAS-QTL/LD-pruned/intersection/union 等特征集定义
  - BLUE/BLUP label 生成
  - trait/location/year/replicate 规则
  - sample split、external test、fold 划分
  - label policy 和 task manifest
- `biotrainkit` 应负责：
  - 读取训练就绪表格或 manifest
  - 校验稳定 schema
  - 合并 feature 与 label
  - 过滤缺失样本并记录过滤统计
  - 提供 `DataBundle` / multitask bundle
  - 调用 LightGBM、rrBLUP、MLP、GxE Transformer 等 trainer
  - 输出 metrics、predictions、model artifact、report
- 已实现统一 reader dispatcher：
  - 当前单任务 YAML 只保留 `single_task_feature_label`
  - 缺省 `data.format` 且存在 `features/labels/splits` 时自动推断为 `single_task_feature_label`
  - 缺省 `data.format` 且存在 `genotype_features/phenotype_table/splits/traits/environment_columns` 时自动推断为 `multitask_gxe_prebuilt`
  - 未知 `data.format` 抛出清晰 `ValueError`
  - runner/tune 通过 config-based reader 进入数据加载层。
- 已实现 `single_task_feature_label` split-aware 数据读取：
  - 统一模式：`features/labels/splits/heldout_cv_fold`
  - location one-hot 等 label context columns 会保留并并入训练特征。
- 已修正推荐数据划分语义：
  - Step01 应输出样本所属折：`sample,split_group,cv_fold`
  - 训练任务通过 `heldout_cv_fold` 决定当前 test/evaluation fold
  - `external_test` 样本不进入 internal CV train/valid/test 选择
  - `DataBundle` 支持可选 `valid`，runner summary 已记录 validation set 规模和过滤统计。
  - Ray Tune 路径已统一消费 `valid` 做 selection；非 tuning 路径保留各 trainer 历史内部 CV 行为。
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
- 当前 trainer validation 事实：
  - 非 tuning `fit()` 路径：LightGBM/MLP/GxE/rrBLUP/GBLUP/Ridge/ElasticNet/RandomForest 仍主要使用 trainer-internal CV on `data.train`，最终评估在 `data.test`。
  - tuning 路径：所有注册支持 tuning 的模型实现 `fit_train/evaluate_valid/fit_final`；trial 只训练 `train`、评估 `valid`，final refit 使用 `train+valid` 后评估 `test`。
  - LightGBM/MLP/GxE 在 tuning trial 中可使用 explicit `valid` 做 monitoring/early stopping；rrBLUP/GBLUP/Ridge/ElasticNet/RandomForest 使用 `valid` 做模型选择/比较，不做 early stopping。
- GBLUP 实现决策：
  - GBLUP 固定使用 Python import 名 `pyrrblup`；基础环境可注册模型但训练会要求安装依赖。
  - `dl_train` 环境已确认包含 `pyrrblup 1.0.0`。
  - 使用 `pyrrblup.mixed_solve(y, K=K_train)` 估计 `Vu/Ve/lambda`，预测新样本时用 marker 标准化后的 `K_new_train` 与训练残差双系数计算。
- 已实现推荐接口：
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
- `biotrainkit.data.load_multitask_gxe_data_bundle` 仍保留为旧内部 helper；主 runner 已改用 `readers.py` 的 `multitask_gxe_prebuilt`，后续可在项目层脚本替代旧的包内 phenotype pivoting。

## Current Best Results

- `biotrainkit` 当前已具备基础训练框架：
  - CLI：`biotrainkit = biotrainkit.cli:main`
  - 配置入口：YAML config + CLI overrides
  - ML models：LightGBM regression/classification、rrBLUP、GBLUP、Ridge、ElasticNet、RandomForest
  - DL models：Lightning MLP、GxE cross-attention
  - Tuning：Ray Tune grid search
- `rice2k_shujun` 当前 GS v01 项目数据状态：
  - fixed external test：25 samples
  - VCF 与 split 交集：1,982 samples
  - internal modeling samples：1,957 samples, 5 folds
  - LD-pruned feature set：97,448 SNPs
  - GWAS-QTL feature set：14,856 SNPs
  - strict intersection：29 SNPs
  - harmonized intersection：86 SNPs, 57 sites require dosage flip
  - union：112,275 SNPs
  - Step 06 baseline task manifest 已生成，可对接当前 manifest runner。

## Active Problems

- `biotrainkit.data` 仍包含旧多任务 phenotype 构造 helper，后续需要标记弃用或迁出项目层。
- `biotrainkit.interfaces.BaseTrainer.fit` 类型依赖 `DataBundle`，未来需要允许 single-task bundle 与 multitask bundle 的清晰协议。
- Ray Tune 路径已统一消费 `valid` 做模型选择；普通非 tuning `fit()` 路径是否进一步使用 `valid` 仍需按模型族设计。
- metrics schema 已有文档基础版，但代码层还没有统一的 metrics/prediction writer 或 schema validator。
- 当前部分旧 trainer 可能将 `NaN` 写入 JSON；目标 schema 要求缺失或未定义指标写为 `null`，后续需要统一 sanitizer。新增 classical regression trainer 已对自身 `metrics.json` / `model_manifest.json` 做非有限值清洗。
- manifest runner 已有批量执行主路径，但还没有并行执行、失败重试、任务状态恢复、或项目级 `metrics_long.csv` 聚合器。
- 当前 plotting 默认输出 PNG；科研项目规则倾向 PDF，需要在后续报告/图表规范中统一。
- `pyproject.toml` 已同时提供 `rrblup` 和 `gblup` extras，二者安装包名均为 `pyrrBLUP`，Python import 名为 `pyrrblup`。

## Failed Attempts

- 不建议继续在 `biotrainkit` 内扩展项目特异数据构造逻辑。原因：
  - 会复制每个项目自己的 phenotype/QC/VCF/feature-set 规则。
  - 会让训练框架依赖具体实验设计。
  - 会增加维护成本，并使同一训练框架难以复用于其他作物或其他数据组织方式。
- 不建议删除 `biotrainkit.data` 核心 dataclass 和通用构建函数。原因：
  - 当前 runner、tune、trainer、reporting 已依赖 `DataBundle`。
  - reader 和 trainer 仍需要稳定的 `TabularDataset` / `DataBundle` 协议。

## TODO / Optimization Backlog

### P1 - Training Output Consistency

- 实现统一 artifact / metrics writer，例如 `biotrainkit/artifacts.py`：
  - 统一写出 `metrics.json`、`model_manifest.json`、`test_predictions.csv`、`cv_fold_metrics.csv`、`cv_summary.csv`、`cv_fold_predictions.csv`。
  - 将 `NaN` / `Infinity` 统一清洗为 JSON `null`，并默认使用 `allow_nan=False`。
  - 统一记录 saved files、model params、feature names、sample counts、validation counts。
  - 让 LightGBM、classification、rrBLUP、MLP、GxE、classical regression trainer 逐步迁移到同一 writer。
- 决定普通非 tuning `fit()` 是否消费 `DataBundle.valid`：
  - 当前 tuning 路径已通过 `fit_train/evaluate_valid/fit_final` 使用 `valid`。
  - 非 tuning 路径仍主要使用 trainer-internal CV；如要改变，需要保持历史输出兼容。
- 用 model registry 替代 `runners.py` 中不断增长的 `if model_name == ...` 分支：
  - 保持 lazy import，避免重依赖提前加载。
  - 将 `ML_MODELS`、`DL_MODELS`、默认 param grid 和 trainer factory 统一到注册表。

### P2 - Batch Experiment Robustness

- 实现 package-level 或 project-level `metrics_long.csv` 聚合器：
  - 从 manifest batch outputs 读取 `run_summary.json` / `metrics.json`。
  - 输出字段保持 `phase,comparison_name,evaluation_set,trait,location,label_method,feature_set,model,fold,metric,value`。
  - 支持区分 `test_fold`、`valid`、`external_test`、`cv_summary`。
- 增强 manifest runner 的可恢复性：
  - 已完成任务可 skip。
  - 每个 task 写机器可读 status / failure reason。
  - 支持 rerun failed-only。
  - 记录 elapsed time、final status、input/output paths。
- 清理旧数据构造边界：
  - 标记或迁出 `biotrainkit.data.load_multitask_gxe_data_bundle` 旧 helper。
  - 保持 `biotrainkit` 只读训练就绪输入，不添加项目特异 phenotype pivot / VCF 构造逻辑。

### P3 - Performance, Docs, And Examples

- 面向大矩阵性能优化：
  - parquet 优先，CSV 作为兼容格式。
  - genotype/features 默认保持 `float32`。
  - 训练前记录样本数、特征数和粗略内存估算。
  - 为 RandomForest 默认参数和 `n_jobs` 提供更保守的 HPC 预设。
  - 明确 GBLUP 的 `n_samples x n_samples` relationship matrix 内存边界。
- 补充最小示例配置：
  - `examples/single_task_lightgbm.yaml`
  - `examples/single_task_gblup.yaml`
  - `examples/single_task_ridge.yaml`
  - `examples/manifest_batch.yaml`
- 持续补测试：
  - reader schema error tests。
  - manifest resume/failure tests。
  - metrics writer JSON null serialization tests。
  - model registry tests。

## Important File Paths

`biotrainkit` package:

```text
/share/org/YZWL/yzbsl_zhangchao/xinzhou/biotrainkit/
/share/org/YZWL/yzbsl_zhangchao/xinzhou/biotrainkit/pyproject.toml
/share/org/YZWL/yzbsl_zhangchao/xinzhou/biotrainkit/biotrainkit/data.py
/share/org/YZWL/yzbsl_zhangchao/xinzhou/biotrainkit/biotrainkit/runners.py
/share/org/YZWL/yzbsl_zhangchao/xinzhou/biotrainkit/biotrainkit/interfaces.py
/share/org/YZWL/yzbsl_zhangchao/xinzhou/biotrainkit/biotrainkit/tune.py
/share/org/YZWL/yzbsl_zhangchao/xinzhou/biotrainkit/biotrainkit/models/
/share/org/YZWL/yzbsl_zhangchao/xinzhou/biotrainkit/docs/schemas/training_io_schema.md
/share/org/YZWL/yzbsl_zhangchao/xinzhou/biotrainkit/docs/schemas/model_validation_usage.md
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
cwd: /share/org/YZWL/yzbsl_zhangchao/xinzhou/biotrainkit
timezone: Asia/Shanghai
date: 2026-05-14
```

- Current base Python check from `biotrainkit` root:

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

- `dl_train` current verified package state:

```text
biotrainkit 0.1.0 editable from /share/org/YZWL/yzbsl_zhangchao/xinzhou/biotrainkit
torch 2.9.0+cu128
lightning 2.6.1
DL trainers import check: passed
```

- HPC rules inherited from reference project:

```text
c01: CPU jobs, memory = 11GB per requested CPU
g02: GPU jobs, 4 x NVIDIA Tesla L20, every 16 CPUs allocates 1 GPU
Use csub < path/to/job_script.sh so #CSUB directives are parsed.
Prefer /share/apps/anaconda3/bin/conda run -n <env> <command> in job scripts.
```

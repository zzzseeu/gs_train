# BioTrainKit Examples

本目录提供最小可读示例，用于展示 BioTrainKit 的主要用法。示例数据是 toy 数据，只用于验证配置结构和输出文件，不代表真实 GS 实验规模。

从仓库根目录运行：

```bash
biotrainkit --config examples/single_task_ridge.yaml
biotrainkit --config examples/single_task_lightgbm_tuning.yaml
biotrainkit --config examples/manifest_base.yaml --manifest examples/task_manifest.csv --output-dir runs/examples/batch
```

深度学习和 GxE 示例需要额外依赖：

```bash
pip install -e ".[dl,tune]"
biotrainkit --config examples/multitask_gxe_tuning.yaml
```

## 文件说明

- `single_task_ridge.yaml`：基础单任务回归训练，不启用 tuning。
- `single_task_lightgbm_tuning.yaml`：单任务 LightGBM 网格搜索示例。
- `multitask_gxe_tuning.yaml`：预构建 multitask GxE 输入和 tuning 示例。
- `manifest_base.yaml`：manifest 批量运行的 base config。
- `task_manifest.csv`：两行单任务批量运行示例。
- `data/`：toy CSV 输入数据。

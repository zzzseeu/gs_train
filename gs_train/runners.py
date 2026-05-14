from __future__ import annotations

import copy
import json
import sys
from pathlib import Path


DEFAULT_PARAM_GRID = {
    "lightgbm": {
        "num_leaves": [31, 63, 127],
        "max_depth": [6, 8, -1],
        "learning_rate": [0.01, 0.03, 0.05],
        "feature_fraction": [0.6, 0.8],
        "bagging_fraction": [0.6, 0.8],
    },
    "lightgbm_binary": {
        "num_leaves": [31, 63, 127],
        "max_depth": [6, 8, -1],
        "learning_rate": [0.01, 0.03, 0.05],
        "feature_fraction": [0.6, 0.8],
        "bagging_fraction": [0.6, 0.8],
    },
    "lightgbm_multiclass": {
        "num_leaves": [31, 63, 127],
        "max_depth": [6, 8, -1],
        "learning_rate": [0.01, 0.03, 0.05],
        "feature_fraction": [0.6, 0.8],
        "bagging_fraction": [0.6, 0.8],
    },
    "rrblup": {},
    "mlp": {
        "hidden_dims": [[256, 128], [512, 256], [256, 128, 64]],
        "dropout": [0.1, 0.2],
        "lr": [1e-3, 5e-4],
        "batch_size": [32, 64],
        "weight_decay": [1e-4, 1e-5],
    },
    "gxe_cross_attention": {},
}


def ml_trainer_factory(model_name: str):
    if model_name == "lightgbm":
        from gs_train.models.lightgbm_model import LightGBMRegressorTrainer

        return lambda output_dir, seed, params: LightGBMRegressorTrainer(
            output_dir=output_dir,
            random_state=seed,
            params=params,
        )
    if model_name == "rrblup":
        from gs_train.models.rrblup_model import RRBLUPRegressorTrainer

        return lambda output_dir, seed, params: RRBLUPRegressorTrainer(
            output_dir=output_dir,
            random_state=seed,
            params=params,
        )
    if model_name == "lightgbm_binary":
        from gs_train.models.lightgbm_classification_model import LightGBMBinaryClassifierTrainer

        return lambda output_dir, seed, params: LightGBMBinaryClassifierTrainer(
            output_dir=output_dir,
            random_state=seed,
            params=params,
        )
    if model_name == "lightgbm_multiclass":
        from gs_train.models.lightgbm_classification_model import LightGBMMulticlassClassifierTrainer

        return lambda output_dir, seed, params: LightGBMMulticlassClassifierTrainer(
            output_dir=output_dir,
            random_state=seed,
            params=params,
        )
    raise ValueError(f"Unsupported machine learning model: {model_name}")


def dl_trainer_factory(model_name: str):
    if model_name == "mlp":
        from gs_train.models.mlp_lightning import LightningMLPTrainer

        return lambda output_dir, seed, params: LightningMLPTrainer(
            output_dir=output_dir,
            random_state=seed,
            params=params,
        )
    if model_name == "gxe_cross_attention":
        from gs_train.models.gxe_cross_attention import LightningGXECrossAttentionTrainer

        return lambda output_dir, seed, params: LightningGXECrossAttentionTrainer(
            output_dir=output_dir,
            random_state=seed,
            params=params,
        )
    raise ValueError(f"Unsupported deep learning model: {model_name}")


def trainer_factory_by_task(task_type: str, model_name: str):
    if task_type == "ml":
        return ml_trainer_factory(model_name)
    if task_type == "dl":
        return dl_trainer_factory(model_name)
    raise ValueError(f"Unsupported task type: {task_type}")


def _normalize_reporting_config(config: dict) -> dict:
    reporting = dict(config.get("reporting", {}))
    return {
        "enabled": bool(reporting.get("enabled", False)),
        "format": reporting.get("format", "html"),
        "output_dir": reporting.get("output_dir"),
    }


def _resolve_report_output_dir(reporting_config: dict, training_output_dir: Path) -> Path:
    explicit = reporting_config.get("output_dir")
    if explicit:
        return Path(explicit)
    return training_output_dir / "report"


def _generate_training_report(run_dir: Path, config_path: str | None, reporting_config: dict) -> Path | None:
    from gs_train.reporting.builders import build_training_report
    from gs_train.reporting.loaders import load_run_artifacts
    from gs_train.reporting.renderers import export_pdf_report, render_training_report

    output_dir = _resolve_report_output_dir(reporting_config, run_dir)
    loaded = load_run_artifacts(run_dir=run_dir, config_path=config_path)
    report = build_training_report(loaded)
    html_path = render_training_report(report=report, output_dir=output_dir)
    if reporting_config.get("format") in {"pdf", "all"}:
        export_pdf_report(html_path)
    return html_path


def run_from_config(config: dict) -> dict:
    task_type = config["task"]["type"]
    model_name = config["task"]["model"]
    objective = config["task"].get("objective", "single_task")
    output_dir = Path(config["output"]["dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    seed = int(config.get("runtime", {}).get("seed", 42))
    ray_num_cpus = config.get("runtime", {}).get("ray_num_cpus")
    ray_num_gpus = config.get("runtime", {}).get("ray_num_gpus")
    params = dict(config.get("model", {}).get("params", {}))
    tuning_config = config.get("tuning", {})
    param_grid = dict(tuning_config.get("param_grid", DEFAULT_PARAM_GRID.get(model_name, {})))
    resources_per_trial = tuning_config.get("resources_per_trial", {"cpu": 2})
    max_concurrent_trials = tuning_config.get("max_concurrent_trials")

    data_paths = config["data"]
    trainer_factory = trainer_factory_by_task(task_type, model_name)

    if objective == "multitask_regression":
        if tuning_config.get("enabled", False):
            raise ValueError("Tuning is not supported for multitask_regression.")
        from gs_train.data import load_multitask_gxe_data_bundle

        data = load_multitask_gxe_data_bundle(data_paths)
        trainer = trainer_factory(output_dir, seed, params)
        metrics = trainer.fit(data)

        summary = {
            "task_type": task_type,
            "model": model_name,
            "objective": objective,
            "params": params,
            "metrics": metrics,
            "train_size": int(len(data.train.samples)),
            "test_size": int(len(data.test.samples)),
            "genotype_feature_dim": int(data.train.genotype_X.shape[1]),
            "environment_feature_dim": int(data.train.environment_X.shape[1]),
            "trait_count": int(len(data.train.traits)),
            "traits": data.train.traits,
            "data_filtering": {
                "train": {
                    "original_genotype_samples": int(data.train.original_genotype_sample_count),
                    "matched_genotype_samples": int(data.train.matched_genotype_sample_count),
                    "filtered_genotype_samples": int(data.train.filtered_genotype_sample_count),
                    "final_rows_after_environment_expand": int(len(data.train.samples)),
                },
                "test": {
                    "original_genotype_samples": int(data.test.original_genotype_sample_count),
                    "matched_genotype_samples": int(data.test.matched_genotype_sample_count),
                    "filtered_genotype_samples": int(data.test.filtered_genotype_sample_count),
                    "final_rows_after_environment_expand": int(len(data.test.samples)),
                },
            },
        }
        with open(output_dir / "run_summary.json", "w", encoding="utf-8") as fp:
            json.dump(summary, fp, indent=2, ensure_ascii=False)
        return summary

    if tuning_config.get("enabled", False):
        from gs_train.tune import run_grid_search

        summary = run_grid_search(
            model_name=model_name,
            train_feature_path=data_paths["train_features"],
            test_feature_path=data_paths["test_features"],
            label_path=data_paths["labels"],
            output_dir=output_dir,
            param_grid=param_grid,
            trainer_factory=trainer_factory,
            random_state=seed,
            ray_num_cpus=ray_num_cpus,
            ray_num_gpus=ray_num_gpus,
            resources_per_trial=resources_per_trial,
            max_concurrent_trials=max_concurrent_trials,
        )
        params.update(summary["best_config"])

    from gs_train.data import load_data_bundle

    data = load_data_bundle(
        train_feature_path=data_paths["train_features"],
        test_feature_path=data_paths["test_features"],
        label_path=data_paths["labels"],
    )
    trainer = trainer_factory(output_dir, seed, params)
    metrics = trainer.fit(data)

    summary = {
        "task_type": task_type,
        "model": model_name,
        "params": params,
        "metrics": metrics,
        "train_size": int(len(data.train.samples)),
        "test_size": int(len(data.test.samples)),
        "feature_dim": int(data.train.X.shape[1]),
        "data_filtering": {
            "train": {
                "original_feature_samples": int(data.train.original_feature_sample_count),
                "matched_feature_samples": int(data.train.matched_feature_sample_count),
                "filtered_feature_samples": int(data.train.filtered_feature_sample_count),
                "final_rows_after_label_expand": int(len(data.train.samples)),
            },
            "test": {
                "original_feature_samples": int(data.test.original_feature_sample_count),
                "matched_feature_samples": int(data.test.matched_feature_sample_count),
                "filtered_feature_samples": int(data.test.filtered_feature_sample_count),
                "final_rows_after_label_expand": int(len(data.test.samples)),
            },
        },
    }
    with open(output_dir / "run_summary.json", "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)

    reporting_config = _normalize_reporting_config(config)
    if reporting_config["enabled"]:
        try:
            report_path = _generate_training_report(
                run_dir=output_dir,
                config_path=config.get("config_path"),
                reporting_config=reporting_config,
            )
            if report_path is not None:
                print(f"[reporting] generated report: {report_path}")
        except Exception as exc:
            print(f"[reporting] warning: failed to generate report: {exc}", file=sys.stderr)

    return summary


def merge_config_overrides(config: dict, overrides: dict) -> dict:
    merged = copy.deepcopy(config)

    task_overrides = {
        "type": overrides.get("task_type"),
        "model": overrides.get("model"),
    }
    data_overrides = {
        "train_features": overrides.get("train_features"),
        "test_features": overrides.get("test_features"),
        "labels": overrides.get("labels"),
    }
    runtime_overrides = {
        "seed": overrides.get("seed"),
    }
    output_overrides = {
        "dir": overrides.get("output_dir"),
    }
    reporting_overrides = {
        "format": overrides.get("report_format"),
        "output_dir": overrides.get("report_output_dir"),
    }

    merged.setdefault("task", {})
    merged["task"].update({k: v for k, v in task_overrides.items() if v is not None})

    merged.setdefault("data", {})
    merged["data"].update({k: v for k, v in data_overrides.items() if v is not None})

    merged.setdefault("runtime", {})
    merged["runtime"].update({k: v for k, v in runtime_overrides.items() if v is not None})

    merged.setdefault("output", {})
    merged["output"].update({k: v for k, v in output_overrides.items() if v is not None})

    merged.setdefault("reporting", {})
    merged["reporting"].update({k: v for k, v in reporting_overrides.items() if v is not None})

    if overrides.get("generate_report"):
        merged["reporting"]["enabled"] = True
    if overrides.get("no_generate_report"):
        merged["reporting"]["enabled"] = False

    if overrides.get("disable_tuning"):
        merged.setdefault("tuning", {})
        merged["tuning"]["enabled"] = False

    merged["reporting"].setdefault("enabled", False)
    merged["reporting"].setdefault("format", "html")
    merged["reporting"].setdefault("output_dir", None)

    return merged

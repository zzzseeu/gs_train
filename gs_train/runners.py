from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pandas as pd

from gs_train.data import combine_multitask_train_valid, combine_train_valid
from gs_train.tuning_contracts import resolve_param_grid, resolve_selection_metric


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
    "gblup": {
        "standardize": [True],
        "jitter": [1e-8],
    },
    "ridge": {
        "alpha": [0.1, 1.0, 10.0, 100.0],
    },
    "elasticnet": {
        "alpha": [0.01, 0.1, 1.0],
        "l1_ratio": [0.1, 0.5, 0.9],
    },
    "random_forest": {
        "n_estimators": [200, 500],
        "max_features": ["sqrt", 0.5],
        "min_samples_leaf": [1, 3],
    },
    "mlp": {
        "hidden_dims": [[256, 128], [512, 256], [256, 128, 64]],
        "dropout": [0.1, 0.2],
        "lr": [1e-3, 5e-4],
        "batch_size": [32, 64],
        "weight_decay": [1e-4, 1e-5],
    },
    "gxe_cross_attention": {},
}


ML_MODELS = {
    "lightgbm",
    "lightgbm_binary",
    "lightgbm_multiclass",
    "rrblup",
    "gblup",
    "ridge",
    "elasticnet",
    "random_forest",
}
DL_MODELS = {"mlp", "gxe_cross_attention"}
MANIFEST_FEATURE_COLUMNS = ("features", "feature_path", "genotype_path", "genotype_features")
MANIFEST_LABEL_COLUMNS = ("labels", "label_path")
MANIFEST_PHENOTYPE_TABLE_COLUMNS = ("phenotype_table", "phenotype_path", "multitask_table")
MANIFEST_SPLIT_COLUMNS = ("splits", "split_path")
MANIFEST_FOLD_COLUMNS = ("heldout_cv_fold", "fold")
MANIFEST_SEED_COLUMNS = ("random_seed", "seed")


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
    if model_name == "gblup":
        from gs_train.models.classical_regression import GBLUPRegressorTrainer

        return lambda output_dir, seed, params: GBLUPRegressorTrainer(
            output_dir=output_dir,
            random_state=seed,
            params=params,
        )
    if model_name == "ridge":
        from gs_train.models.classical_regression import RidgeRegressorTrainer

        return lambda output_dir, seed, params: RidgeRegressorTrainer(
            output_dir=output_dir,
            random_state=seed,
            params=params,
        )
    if model_name == "elasticnet":
        from gs_train.models.classical_regression import ElasticNetRegressorTrainer

        return lambda output_dir, seed, params: ElasticNetRegressorTrainer(
            output_dir=output_dir,
            random_state=seed,
            params=params,
        )
    if model_name == "random_forest":
        from gs_train.models.classical_regression import RandomForestRegressorTrainer

        return lambda output_dir, seed, params: RandomForestRegressorTrainer(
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


def _tabular_filtering_summary(dataset) -> dict:
    return {
        "original_feature_samples": int(dataset.original_feature_sample_count),
        "matched_feature_samples": int(dataset.matched_feature_sample_count),
        "filtered_feature_samples": int(dataset.filtered_feature_sample_count),
        "final_rows_after_label_expand": int(len(dataset.samples)),
    }


def _multitask_filtering_summary(dataset) -> dict:
    return {
        "original_genotype_samples": int(dataset.original_genotype_sample_count),
        "matched_genotype_samples": int(dataset.matched_genotype_sample_count),
        "filtered_genotype_samples": int(dataset.filtered_genotype_sample_count),
        "final_rows_after_environment_expand": int(len(dataset.samples)),
    }


def _is_missing_manifest_value(value) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except TypeError:
        return False


def _clean_manifest_value(value):
    if _is_missing_manifest_value(value):
        return None
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _manifest_row_dict(row: pd.Series) -> dict:
    result = {}
    for key, value in row.to_dict().items():
        cleaned = _clean_manifest_value(value)
        if cleaned is not None:
            result[str(key)] = cleaned
    return result


def _first_present(row: dict, columns: tuple[str, ...]):
    for column in columns:
        if column in row:
            return row[column]
    return None


def _normalize_task_ids(task_ids) -> set[str] | None:
    if task_ids is None:
        return None
    if isinstance(task_ids, str):
        raw_items = task_ids.split(",")
    else:
        raw_items = []
        for item in task_ids:
            raw_items.extend(str(item).split(","))
    selected = {str(item).strip() for item in raw_items if str(item).strip()}
    return selected or None


def _infer_task_type(model_name: str, default_task_type: str | None) -> str:
    if model_name in ML_MODELS:
        return "ml"
    if model_name in DL_MODELS:
        return "dl"
    if default_task_type:
        return default_task_type
    raise ValueError(f"Unable to infer task.type for manifest model: {model_name}")


def _config_from_manifest_row(base_config: dict, row: dict, batch_output_dir: Path) -> dict:
    if "task_id" not in row:
        raise ValueError("Manifest row missing required field: task_id")

    config = copy.deepcopy(base_config)
    task_id = str(row["task_id"])
    model_name = str(row.get("model", config.get("task", {}).get("model", "")))
    if not model_name:
        raise ValueError(f"Manifest task {task_id!r} missing model and base config task.model")

    config.setdefault("task", {})
    config["task"]["model"] = model_name
    config["task"]["type"] = str(row.get("task_type") or row.get("type") or _infer_task_type(model_name, config["task"].get("type")))
    if "objective" in row:
        config["task"]["objective"] = str(row["objective"])

    config.setdefault("data", {})
    is_multitask = (
        config["task"].get("objective") == "multitask_regression"
        or config["data"].get("format") == "multitask_gxe_prebuilt"
    )
    features = _first_present(row, MANIFEST_FEATURE_COLUMNS)
    labels = _first_present(row, MANIFEST_LABEL_COLUMNS)
    phenotype_table = _first_present(row, MANIFEST_PHENOTYPE_TABLE_COLUMNS)
    splits = _first_present(row, MANIFEST_SPLIT_COLUMNS)
    heldout_cv_fold = _first_present(row, MANIFEST_FOLD_COLUMNS)
    if is_multitask:
        config["data"]["format"] = "multitask_gxe_prebuilt"
        if features is not None:
            config["data"]["genotype_features"] = str(features)
        if phenotype_table is not None:
            config["data"]["phenotype_table"] = str(phenotype_table)
    elif features is not None:
        config["data"]["features"] = str(features)
        config["data"]["format"] = "single_task_feature_label"
    if labels is not None and not is_multitask:
        config["data"]["labels"] = str(labels)
        if features is not None or "format" not in config["data"]:
            config["data"]["format"] = "single_task_feature_label"
    if splits is not None:
        config["data"]["splits"] = str(splits)
    if heldout_cv_fold is not None:
        config["data"]["heldout_cv_fold"] = heldout_cv_fold

    seed = _first_present(row, MANIFEST_SEED_COLUMNS)
    if seed is not None:
        config.setdefault("runtime", {})
        config["runtime"]["seed"] = int(seed)

    task_output_dir = row.get("output_dir")
    config.setdefault("output", {})
    config["output"]["dir"] = str(Path(str(task_output_dir)) if task_output_dir else batch_output_dir / task_id)
    config["manifest_task"] = row
    return config


def _read_manifest_rows(manifest_path: str | Path, task_ids=None) -> list[dict]:
    manifest_df = pd.read_csv(manifest_path)
    if "task_id" not in manifest_df.columns:
        raise ValueError("Manifest missing required column: task_id")

    selected_task_ids = _normalize_task_ids(task_ids)
    if selected_task_ids is not None:
        manifest_df = manifest_df[manifest_df["task_id"].astype(str).isin(selected_task_ids)].copy()
        found = set(manifest_df["task_id"].astype(str))
        missing = sorted(selected_task_ids - found)
        if missing:
            raise ValueError(f"Manifest task_id values not found: {missing}")

    return [_manifest_row_dict(row) for _, row in manifest_df.iterrows()]


def run_manifest_from_config(
    base_config: dict,
    manifest_path: str | Path,
    task_ids=None,
    output_dir: str | Path | None = None,
    fail_fast: bool = False,
) -> dict:
    batch_output_dir = Path(output_dir or base_config.get("output", {}).get("dir", "runs/manifest_batch"))
    batch_output_dir.mkdir(parents=True, exist_ok=True)

    rows = _read_manifest_rows(manifest_path, task_ids=task_ids)
    task_results: list[dict] = []
    for row in rows:
        task_id = str(row["task_id"])
        task_config = _config_from_manifest_row(base_config, row, batch_output_dir=batch_output_dir)
        task_output_dir = str(task_config["output"]["dir"])
        record = {
            "task_id": task_id,
            "status": "succeeded",
            "model": task_config["task"]["model"],
            "heldout_cv_fold": task_config["data"].get("heldout_cv_fold"),
            "output_dir": task_output_dir,
            "error": "",
        }
        try:
            summary = run_from_config(task_config)
            record["summary"] = summary
            for metric_name, metric_value in summary.get("metrics", {}).items():
                record[f"metric_{metric_name}"] = metric_value
        except Exception as exc:
            record["status"] = "failed"
            record["error"] = str(exc)
            if fail_fast:
                task_results.append(record)
                break
        task_results.append(record)

    succeeded = sum(1 for item in task_results if item["status"] == "succeeded")
    result = {
        "manifest_path": str(manifest_path),
        "output_dir": str(batch_output_dir),
        "task_count": len(task_results),
        "succeeded": succeeded,
        "failed": len(task_results) - succeeded,
        "tasks": task_results,
    }
    with open(batch_output_dir / "manifest_run_summary.json", "w", encoding="utf-8") as fp:
        json.dump(result, fp, indent=2, ensure_ascii=False, default=str)

    flat_records = [{key: value for key, value in item.items() if key != "summary"} for item in task_results]
    pd.DataFrame(flat_records).to_csv(batch_output_dir / "manifest_run_summary.csv", index=False)
    return result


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
    resources_per_trial = tuning_config.get("resources_per_trial", {"cpu": 2})
    max_concurrent_trials = tuning_config.get("max_concurrent_trials")

    data_paths = config["data"]
    trainer_factory = trainer_factory_by_task(task_type, model_name)
    tuning_enabled = bool(tuning_config.get("enabled", False))

    from gs_train.readers import read_data_bundle

    data = read_data_bundle(data_paths)

    if tuning_enabled:
        if data.valid is None:
            raise ValueError("tuning.enabled=true requires a validation set. Configure data.validation.")

        from gs_train.tune import run_grid_search_from_config

        param_grid, param_grid_source = resolve_param_grid(model_name, tuning_config)
        selection_metric, selection_mode = resolve_selection_metric(model_name, tuning_config)

        tuning_summary = run_grid_search_from_config(
            model_name=model_name,
            data_config=data_paths,
            output_dir=output_dir,
            param_grid=param_grid,
            trainer_factory=trainer_factory,
            random_state=seed,
            selection_metric=selection_metric,
            selection_mode=selection_mode,
            param_grid_source=param_grid_source,
            ray_num_cpus=ray_num_cpus,
            ray_num_gpus=ray_num_gpus,
            resources_per_trial=resources_per_trial,
            max_concurrent_trials=max_concurrent_trials,
        )
        params.update(tuning_summary["best_config"])

        final_data = (
            combine_multitask_train_valid(data)
            if objective == "multitask_regression"
            else combine_train_valid(data)
        )
        trainer = trainer_factory(output_dir, seed, params)
        metrics = trainer.fit_final(final_data)

        if objective == "multitask_regression":
            summary = {
                "task_type": task_type,
                "model": model_name,
                "objective": objective,
                "params": params,
                "metrics": metrics,
                "tuning": tuning_summary,
                "train_size": int(len(data.train.samples)),
                "valid_size": int(len(data.valid.samples)),
                "test_size": int(len(data.test.samples)),
                "genotype_feature_dim": int(data.train.genotype_X.shape[1]),
                "environment_feature_dim": int(data.train.environment_X.shape[1]),
                "trait_count": int(len(data.train.traits)),
                "traits": data.train.traits,
                "data_filtering": {
                    "train": _multitask_filtering_summary(data.train),
                    "valid": _multitask_filtering_summary(data.valid),
                    "test": _multitask_filtering_summary(data.test),
                },
            }
        else:
            summary = {
                "task_type": task_type,
                "model": model_name,
                "params": params,
                "metrics": metrics,
                "tuning": tuning_summary,
                "train_size": int(len(data.train.samples)),
                "valid_size": int(len(data.valid.samples)),
                "test_size": int(len(data.test.samples)),
                "feature_dim": int(data.train.X.shape[1]),
                "data_filtering": {
                    "train": _tabular_filtering_summary(data.train),
                    "valid": _tabular_filtering_summary(data.valid),
                    "test": _tabular_filtering_summary(data.test),
                },
            }

        with open(output_dir / "run_summary.json", "w", encoding="utf-8") as fp:
            json.dump(summary, fp, indent=2, ensure_ascii=False)
        return summary

    if objective == "multitask_regression":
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
                "train": _multitask_filtering_summary(data.train),
                "test": _multitask_filtering_summary(data.test),
            },
        }
        if data.valid is not None:
            summary["valid_size"] = int(len(data.valid.samples))
            summary["data_filtering"]["valid"] = _multitask_filtering_summary(data.valid)
        with open(output_dir / "run_summary.json", "w", encoding="utf-8") as fp:
            json.dump(summary, fp, indent=2, ensure_ascii=False)
        return summary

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
            "train": _tabular_filtering_summary(data.train),
            "test": _tabular_filtering_summary(data.test),
        },
    }
    if data.valid is not None:
        summary["valid_size"] = int(len(data.valid.samples))
        summary["data_filtering"]["valid"] = _tabular_filtering_summary(data.valid)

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

from __future__ import annotations

import json
from pathlib import Path


def _train_tune_trial(
    config: dict,
    data,
    output_dir_str: str,
    random_state: int,
    trainer_factory,
) -> None:
    from ray import tune

    trial_name = tune.get_context().get_trial_name()
    trial_dir = Path(output_dir_str) / "ray_tune" / trial_name
    trainer = trainer_factory(trial_dir, random_state, config)
    if hasattr(trainer, "cross_validate"):
        cv_result = trainer.cross_validate(data, persist_artifacts=False)
        summary = cv_result["summary"]
        if "rmse" in summary:
            metrics = {
                "rmse": float(summary["rmse"]["mean"]),
                "rmse_std": float(summary["rmse"]["std"]),
                "r2": float(summary["r2"]["mean"]),
                "r2_std": float(summary["r2"]["std"]),
                "pearson": float(summary["pearson"]["mean"]),
                "pearson_std": float(summary["pearson"]["std"]),
                "mae": float(summary["mae"]["mean"]),
                "mae_std": float(summary["mae"]["std"]),
                "best_iteration_mean": float(cv_result["best_iteration"]["mean"]),
                "best_iteration_std": float(cv_result["best_iteration"]["std"]),
            }
        else:
            primary_metric = "f1" if "f1" in summary else "f1_macro"
            metrics = {
                "accuracy": float(summary["accuracy"]["mean"]),
                "accuracy_std": float(summary["accuracy"]["std"]),
                "log_loss": float(summary["log_loss"]["mean"]),
                "log_loss_std": float(summary["log_loss"]["std"]),
                primary_metric: float(summary[primary_metric]["mean"]),
                f"{primary_metric}_std": float(summary[primary_metric]["std"]),
                "best_iteration_mean": float(cv_result["best_iteration"]["mean"]),
                "best_iteration_std": float(cv_result["best_iteration"]["std"]),
            }
    else:
        metrics = trainer.fit(data)
    tune.report(metrics)


def _run_grid_search_with_data(
    model_name: str,
    data,
    output_dir: str | Path,
    param_grid: dict,
    trainer_factory,
    random_state: int,
    ray_num_cpus: int | None = None,
    ray_num_gpus: int | None = None,
    resources_per_trial: dict | None = None,
    max_concurrent_trials: int | None = None,
) -> dict:
    try:
        import ray
        from ray import tune
        from ray.tune.search.basic_variant import BasicVariantGenerator
    except ImportError as exc:
        raise ImportError("Ray is required for grid search. Please install ray[tune].") from exc

    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    search_space = {key: tune.grid_search(values) for key, values in param_grid.items()}
    trainable = tune.with_parameters(
        _train_tune_trial,
        data=data,
        output_dir_str=str(output_dir),
        random_state=random_state,
        trainer_factory=trainer_factory,
    )

    if resources_per_trial is None:
        resources_per_trial = {"cpu": 2}

    search_alg_kwargs = {}
    if max_concurrent_trials is not None:
        search_alg_kwargs["max_concurrent"] = int(max_concurrent_trials)
    search_alg = BasicVariantGenerator(**search_alg_kwargs)

    ray_init_kwargs = {"ignore_reinit_error": True, "include_dashboard": False}
    if ray_num_cpus is not None:
        ray_init_kwargs["num_cpus"] = int(ray_num_cpus)
    if ray_num_gpus is not None:
        ray_init_kwargs["num_gpus"] = int(ray_num_gpus)

    ray.init(**ray_init_kwargs)
    if model_name == "lightgbm_binary":
        tune_metric = "f1"
        tune_mode = "max"
    elif model_name == "lightgbm_multiclass":
        tune_metric = "f1_macro"
        tune_mode = "max"
    else:
        tune_metric = "rmse"
        tune_mode = "min"

    analysis = tune.run(
        trainable,
        config=search_space,
        metric=tune_metric,
        mode=tune_mode,
        storage_path=(output_dir / "ray_results").as_uri(),
        name=f"{model_name}_grid_search",
        resources_per_trial=resources_per_trial,
        search_alg=search_alg,
        verbose=1,
    )
    if "rmse" in analysis.best_result:
        best_result = {
            "r2": float(analysis.best_result["r2"]),
            "rmse": float(analysis.best_result["rmse"]),
            "mae": float(analysis.best_result["mae"]),
            "pearson": float(analysis.best_result["pearson"]),
            "rmse_std": float(analysis.best_result["rmse_std"]),
            "r2_std": float(analysis.best_result["r2_std"]),
            "pearson_std": float(analysis.best_result["pearson_std"]),
            "mae_std": float(analysis.best_result["mae_std"]),
            "best_iteration_mean": float(analysis.best_result["best_iteration_mean"]),
            "best_iteration_std": float(analysis.best_result["best_iteration_std"]),
        }
    else:
        best_result = {
            "accuracy": float(analysis.best_result["accuracy"]),
            "accuracy_std": float(analysis.best_result["accuracy_std"]),
            "log_loss": float(analysis.best_result["log_loss"]),
            "log_loss_std": float(analysis.best_result["log_loss_std"]),
            tune_metric: float(analysis.best_result[tune_metric]),
            f"{tune_metric}_std": float(analysis.best_result[f"{tune_metric}_std"]),
            "best_iteration_mean": float(analysis.best_result["best_iteration_mean"]),
            "best_iteration_std": float(analysis.best_result["best_iteration_std"]),
        }
    best_config = analysis.best_config

    summary = {"best_config": best_config, "best_metrics": best_result}
    with open(output_dir / "grid_search_summary.json", "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)

    ray.shutdown()
    return summary


def run_grid_search_from_config(
    model_name: str,
    data_config: dict,
    output_dir: str | Path,
    param_grid: dict,
    trainer_factory,
    random_state: int,
    ray_num_cpus: int | None = None,
    ray_num_gpus: int | None = None,
    resources_per_trial: dict | None = None,
    max_concurrent_trials: int | None = None,
) -> dict:
    from gs_train.readers import read_data_bundle

    data = read_data_bundle(data_config)
    return _run_grid_search_with_data(
        model_name=model_name,
        data=data,
        output_dir=output_dir,
        param_grid=param_grid,
        trainer_factory=trainer_factory,
        random_state=random_state,
        ray_num_cpus=ray_num_cpus,
        ray_num_gpus=ray_num_gpus,
        resources_per_trial=resources_per_trial,
        max_concurrent_trials=max_concurrent_trials,
    )


def run_grid_search(
    model_name: str,
    train_feature_path: str,
    test_feature_path: str,
    label_path: str,
    output_dir: str | Path,
    param_grid: dict,
    trainer_factory,
    random_state: int,
    ray_num_cpus: int | None = None,
    ray_num_gpus: int | None = None,
    resources_per_trial: dict | None = None,
    max_concurrent_trials: int | None = None,
) -> dict:
    return run_grid_search_from_config(
        model_name=model_name,
        data_config={
            "format": "legacy_feature_label",
            "train_features": train_feature_path,
            "test_features": test_feature_path,
            "labels": label_path,
        },
        output_dir=output_dir,
        param_grid=param_grid,
        trainer_factory=trainer_factory,
        random_state=random_state,
        ray_num_cpus=ray_num_cpus,
        ray_num_gpus=ray_num_gpus,
        resources_per_trial=resources_per_trial,
        max_concurrent_trials=max_concurrent_trials,
    )

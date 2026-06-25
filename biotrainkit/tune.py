from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd


def _is_finite_number(value) -> bool:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    return math.isfinite(float(value))


def _best_result_metrics(best_result: dict) -> dict[str, float]:
    return {
        key: float(value)
        for key, value in best_result.items()
        if key.startswith("valid_") and _is_finite_number(value)
    }


def _prefix_metrics(metrics: dict, prefix: str) -> dict[str, float]:
    prefixed = {}
    for key, value in metrics.items():
        if not _is_finite_number(value):
            continue
        prefixed[f"{prefix}_{key}"] = float(value)
    return prefixed


def _select_metric_or_raise(metrics: dict[str, float], metric: str) -> float:
    if metric not in metrics:
        available = ", ".join(sorted(metrics))
        raise ValueError(f"Selection metric {metric!r} not found. Available metrics: {available}")
    return float(metrics[metric])


def _write_grid_search_trials_csv(analysis, output_dir: Path, best_config: dict, best_metrics: dict[str, float]) -> None:
    results_df = getattr(analysis, "results_df", None)
    if results_df is not None:
        results_df.to_csv(output_dir / "grid_search_trials.csv", index=False)
        return

    row = {f"param_{key}": value for key, value in best_config.items()}
    row.update(best_metrics)
    pd.DataFrame([row]).to_csv(output_dir / "grid_search_trials.csv", index=False)


def _train_tune_trial(
    config: dict,
    data,
    output_dir_str: str,
    random_state: int,
    trainer_factory,
    selection_metric: str,
) -> None:
    from ray import tune

    trial_name = tune.get_context().get_trial_name()
    trial_dir = Path(output_dir_str) / "ray_tune" / trial_name
    trainer = trainer_factory(trial_dir, random_state, config)
    trainer.fit_train(data)
    valid_metrics = _prefix_metrics(trainer.evaluate_valid(data), "valid")
    _select_metric_or_raise(valid_metrics, selection_metric)
    tune.report(valid_metrics)


def _run_grid_search_with_data(
    model_name: str,
    data,
    output_dir: str | Path,
    param_grid: dict,
    trainer_factory,
    random_state: int,
    selection_metric: str,
    selection_mode: str,
    param_grid_source: str,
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
        selection_metric=selection_metric,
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

    try:
        analysis = tune.run(
            trainable,
            config=search_space,
            metric=selection_metric,
            mode=selection_mode,
            storage_path=(output_dir / "ray_results").as_uri(),
            name=f"{model_name}_grid_search",
            resources_per_trial=resources_per_trial,
            search_alg=search_alg,
            verbose=1,
        )
        best_result = _best_result_metrics(analysis.best_result)
        best_config = dict(analysis.best_config)

        summary = {
            "model": model_name,
            "metric": selection_metric,
            "mode": selection_mode,
            "param_grid_source": param_grid_source,
            "trial_count": len(analysis.trials) if hasattr(analysis, "trials") else None,
            "best_config": best_config,
            "best_metrics": best_result,
            "final_training": "train_plus_valid",
        }
        _write_grid_search_trials_csv(analysis, output_dir, best_config, best_result)
        with open(output_dir / "grid_search_summary.json", "w", encoding="utf-8") as fp:
            json.dump(summary, fp, indent=2, ensure_ascii=False)
    finally:
        ray.shutdown()
    return summary


def run_grid_search_with_data(
    model_name: str,
    data,
    output_dir: str | Path,
    param_grid: dict,
    trainer_factory,
    random_state: int,
    selection_metric: str,
    selection_mode: str,
    param_grid_source: str,
    ray_num_cpus: int | None = None,
    ray_num_gpus: int | None = None,
    resources_per_trial: dict | None = None,
    max_concurrent_trials: int | None = None,
) -> dict:
    return _run_grid_search_with_data(
        model_name=model_name,
        data=data,
        output_dir=output_dir,
        param_grid=param_grid,
        trainer_factory=trainer_factory,
        random_state=random_state,
        selection_metric=selection_metric,
        selection_mode=selection_mode,
        param_grid_source=param_grid_source,
        ray_num_cpus=ray_num_cpus,
        ray_num_gpus=ray_num_gpus,
        resources_per_trial=resources_per_trial,
        max_concurrent_trials=max_concurrent_trials,
    )


def run_grid_search_from_config(
    model_name: str,
    data_config: dict,
    output_dir: str | Path,
    param_grid: dict,
    trainer_factory,
    random_state: int,
    selection_metric: str,
    selection_mode: str,
    param_grid_source: str,
    ray_num_cpus: int | None = None,
    ray_num_gpus: int | None = None,
    resources_per_trial: dict | None = None,
    max_concurrent_trials: int | None = None,
) -> dict:
    from biotrainkit.readers import read_data_bundle

    data = read_data_bundle(data_config)
    return run_grid_search_with_data(
        model_name=model_name,
        data=data,
        output_dir=output_dir,
        param_grid=param_grid,
        trainer_factory=trainer_factory,
        random_state=random_state,
        selection_metric=selection_metric,
        selection_mode=selection_mode,
        param_grid_source=param_grid_source,
        ray_num_cpus=ray_num_cpus,
        ray_num_gpus=ray_num_gpus,
        resources_per_trial=resources_per_trial,
        max_concurrent_trials=max_concurrent_trials,
    )

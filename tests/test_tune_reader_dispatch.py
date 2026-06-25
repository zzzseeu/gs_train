from pathlib import Path
import json
import sys
from types import ModuleType, SimpleNamespace

import pytest

from biotrainkit.tune import _best_result_metrics
from biotrainkit.tune import _prefix_metrics
from biotrainkit.tune import _run_grid_search_with_data
from biotrainkit.tune import _select_metric_or_raise
from biotrainkit.tune import _train_tune_trial
from biotrainkit.tune import run_grid_search_from_config


def test_run_grid_search_from_config_uses_reader_dispatch(monkeypatch, tmp_path: Path) -> None:
    calls = {}
    data_config = {
        "format": "single_task_feature_label",
        "features": "features.csv",
        "labels": "labels.csv",
        "splits": "sample_splits.csv",
        "heldout_cv_fold": 1,
    }
    sentinel_data = object()

    def fake_read_data_bundle(config: dict):
        calls["data_config"] = config
        return sentinel_data

    def fake_run_grid_search_with_data(**kwargs):
        calls["grid_kwargs"] = kwargs
        return {"best_config": {"alpha": 1}, "best_metrics": {"valid_rmse": 0.0}}

    monkeypatch.setattr("biotrainkit.readers.read_data_bundle", fake_read_data_bundle)
    monkeypatch.setattr("biotrainkit.tune._run_grid_search_with_data", fake_run_grid_search_with_data)

    result = run_grid_search_from_config(
        model_name="fake_model",
        data_config=data_config,
        output_dir=tmp_path,
        param_grid={"alpha": [1]},
        trainer_factory=lambda output_dir, seed, params: None,
        random_state=11,
        selection_metric="valid_rmse",
        selection_mode="min",
        param_grid_source="custom",
    )

    assert calls["data_config"] is data_config
    assert calls["grid_kwargs"]["data"] is sentinel_data
    assert calls["grid_kwargs"]["model_name"] == "fake_model"
    assert calls["grid_kwargs"]["selection_metric"] == "valid_rmse"
    assert calls["grid_kwargs"]["selection_mode"] == "min"
    assert calls["grid_kwargs"]["param_grid_source"] == "custom"
    assert result["best_config"] == {"alpha": 1}


def test_run_grid_search_from_config_requires_selection_contract(
    monkeypatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr("biotrainkit.readers.read_data_bundle", lambda config: object())
    monkeypatch.setattr(
        "biotrainkit.tune._run_grid_search_with_data",
        lambda **kwargs: {"best_config": {}, "best_metrics": {}},
    )

    with pytest.raises(TypeError):
        run_grid_search_from_config(
            model_name="fake_model",
            data_config={},
            output_dir=tmp_path,
            param_grid={"alpha": [1]},
            trainer_factory=lambda output_dir, seed, params: None,
            random_state=11,
        )


def test_run_grid_search_from_config_forwards_gxe_selection_metric(
    monkeypatch,
    tmp_path: Path,
) -> None:
    calls = {}
    data_config = {
        "format": "prebuilt_multitask_gxe",
        "phenotypes": "phenotypes.csv",
        "genotypes": "genotypes.csv",
        "splits": "sample_splits.csv",
        "heldout_cv_fold": 1,
    }
    sentinel_data = object()

    def fake_read_data_bundle(config: dict):
        calls["data_config"] = config
        return sentinel_data

    def fake_run_grid_search_with_data(**kwargs):
        calls["grid_kwargs"] = kwargs
        return {
            "best_config": {"learning_rate": 0.001},
            "best_metrics": {"valid_masked_rmse": 0.0},
        }

    monkeypatch.setattr("biotrainkit.readers.read_data_bundle", fake_read_data_bundle)
    monkeypatch.setattr("biotrainkit.tune._run_grid_search_with_data", fake_run_grid_search_with_data)

    result = run_grid_search_from_config(
        model_name="gxe_cross_attention",
        data_config=data_config,
        output_dir=tmp_path,
        param_grid={"learning_rate": [0.001]},
        trainer_factory=lambda output_dir, seed, params: None,
        random_state=11,
        selection_metric="valid_masked_rmse",
        selection_mode="min",
        param_grid_source="default",
    )

    assert calls["data_config"] is data_config
    assert calls["grid_kwargs"]["data"] is sentinel_data
    assert calls["grid_kwargs"]["model_name"] == "gxe_cross_attention"
    assert calls["grid_kwargs"]["selection_metric"] == "valid_masked_rmse"
    assert calls["grid_kwargs"]["selection_mode"] == "min"
    assert calls["grid_kwargs"]["param_grid_source"] == "default"
    assert result["best_config"] == {"learning_rate": 0.001}


def test_prefix_metrics_adds_valid_prefix() -> None:
    assert _prefix_metrics({"rmse": 1.2, "mae": 0.8}, "valid") == {
        "valid_rmse": 1.2,
        "valid_mae": 0.8,
    }


def test_prefix_metrics_skips_none_values() -> None:
    assert _prefix_metrics({"macro_rmse": 0.5, "macro_pearson": None}, "valid") == {
        "valid_macro_rmse": 0.5,
    }


def test_prefix_metrics_skips_bool_values() -> None:
    assert _prefix_metrics({"rmse": 0.5, "done": True}, "valid") == {
        "valid_rmse": 0.5,
    }


def test_prefix_metrics_skips_non_finite_values() -> None:
    assert _prefix_metrics({"rmse": 0.5, "pearson": float("nan"), "loss": float("inf")}, "valid") == {
        "valid_rmse": 0.5,
    }


def test_select_metric_or_raise_reports_available_metrics() -> None:
    with pytest.raises(ValueError, match="Available metrics: valid_mae, valid_rmse"):
        _select_metric_or_raise({"valid_rmse": 1.2, "valid_mae": 0.8}, "valid_pearson")


def test_train_tune_trial_uses_fit_train_and_evaluate_valid(
    monkeypatch,
    tmp_path: Path,
) -> None:
    reports = []
    calls = []

    fake_tune = ModuleType("ray.tune")
    fake_tune.get_context = lambda: SimpleNamespace(get_trial_name=lambda: "trial_ridge")
    fake_tune.report = lambda metrics: reports.append(metrics)
    fake_ray = ModuleType("ray")
    fake_ray.tune = fake_tune
    monkeypatch.setitem(sys.modules, "ray", fake_ray)
    monkeypatch.setitem(sys.modules, "ray.tune", fake_tune)

    class FakeTrainer:
        def __init__(self, output_dir, random_state, config) -> None:
            calls.append(("init", output_dir, random_state, config))

        def fit_train(self, data) -> None:
            calls.append(("fit_train", data))

        def evaluate_valid(self, data) -> dict:
            calls.append(("evaluate_valid", data))
            return {"rmse": 1.25, "mae": 0.9}

    data = object()
    _train_tune_trial(
        config={"alpha": 1.0},
        data=data,
        output_dir_str=str(tmp_path),
        random_state=7,
        trainer_factory=lambda output_dir, seed, params: FakeTrainer(output_dir, seed, params),
        selection_metric="valid_rmse",
    )

    assert calls[1:] == [("fit_train", data), ("evaluate_valid", data)]
    assert reports == [{"valid_rmse": 1.25, "valid_mae": 0.9}]


def test_best_result_metrics_excludes_bool_values() -> None:
    best_metrics = _best_result_metrics(
        {
            "valid_rmse": 1.0,
            "valid_rmse_std": 0.2,
            "valid_mae": 0.7,
            "valid_mae_std": 0.1,
            "training_iteration": 3,
            "pid": 12345,
            "done": True,
            "trial_id": "abc",
        }
    )

    assert best_metrics == {
        "valid_rmse": 1.0,
        "valid_rmse_std": 0.2,
        "valid_mae": 0.7,
        "valid_mae_std": 0.1,
    }


def test_best_result_metrics_excludes_non_finite_values() -> None:
    best_metrics = _best_result_metrics(
        {
            "valid_rmse": 1.0,
            "valid_pearson": float("nan"),
            "valid_loss": float("inf"),
        }
    )

    assert best_metrics == {"valid_rmse": 1.0}


def test_grid_search_summary_includes_contract_fields_and_trials_csv(
    monkeypatch,
    tmp_path: Path,
) -> None:
    class FakeAnalysis:
        best_result = {"valid_rmse": 0.3, "done": True}
        best_config = {"alpha": 1.0}
        trials = [object(), object()]

    shutdown_calls = []

    fake_tune = ModuleType("ray.tune")
    fake_tune.grid_search = lambda values: values
    fake_tune.with_parameters = lambda trainable, **kwargs: trainable
    fake_tune.run = lambda *args, **kwargs: FakeAnalysis()

    fake_ray = ModuleType("ray")
    fake_ray.tune = fake_tune
    fake_ray.init = lambda **kwargs: None
    fake_ray.shutdown = lambda: shutdown_calls.append("shutdown")

    fake_basic_variant = ModuleType("ray.tune.search.basic_variant")

    class FakeBasicVariantGenerator:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

    fake_basic_variant.BasicVariantGenerator = FakeBasicVariantGenerator

    monkeypatch.setitem(sys.modules, "ray", fake_ray)
    monkeypatch.setitem(sys.modules, "ray.tune", fake_tune)
    monkeypatch.setitem(sys.modules, "ray.tune.search.basic_variant", fake_basic_variant)

    summary = _run_grid_search_with_data(
        model_name="ridge",
        data=object(),
        output_dir=tmp_path,
        param_grid={"alpha": [1.0]},
        trainer_factory=lambda output_dir, seed, params: None,
        random_state=1,
        selection_metric="valid_rmse",
        selection_mode="min",
        param_grid_source="default",
    )

    written = json.loads((tmp_path / "grid_search_summary.json").read_text(encoding="utf-8"))
    trials_csv = (tmp_path / "grid_search_trials.csv").read_text(encoding="utf-8")

    assert summary == {
        "model": "ridge",
        "metric": "valid_rmse",
        "mode": "min",
        "param_grid_source": "default",
        "trial_count": 2,
        "best_config": {"alpha": 1.0},
        "best_metrics": {"valid_rmse": 0.3},
        "final_training": "train_plus_valid",
    }
    assert written == summary
    assert "param_alpha,valid_rmse" in trials_csv
    assert "1.0,0.3" in trials_csv
    assert shutdown_calls == ["shutdown"]


def test_run_grid_search_with_data_shuts_down_ray_when_tune_run_fails(
    monkeypatch,
    tmp_path: Path,
) -> None:
    shutdown_calls = []

    fake_tune = ModuleType("ray.tune")
    fake_tune.grid_search = lambda values: {"grid_search": values}
    fake_tune.with_parameters = lambda trainable, **kwargs: (trainable, kwargs)

    def fake_run(*args, **kwargs):
        raise RuntimeError("tune failed")

    fake_tune.run = fake_run

    fake_ray = ModuleType("ray")
    fake_ray.tune = fake_tune
    fake_ray.init = lambda **kwargs: None
    fake_ray.shutdown = lambda: shutdown_calls.append("shutdown")

    fake_basic_variant = ModuleType("ray.tune.search.basic_variant")

    class FakeBasicVariantGenerator:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

    fake_basic_variant.BasicVariantGenerator = FakeBasicVariantGenerator

    monkeypatch.setitem(sys.modules, "ray", fake_ray)
    monkeypatch.setitem(sys.modules, "ray.tune", fake_tune)
    monkeypatch.setitem(sys.modules, "ray.tune.search.basic_variant", fake_basic_variant)

    with pytest.raises(RuntimeError, match="tune failed"):
        _run_grid_search_with_data(
            model_name="ridge",
            data=object(),
            output_dir=tmp_path,
            param_grid={"alpha": [1.0]},
            trainer_factory=lambda output_dir, seed, params: None,
            random_state=7,
            selection_metric="valid_rmse",
            selection_mode="min",
            param_grid_source="custom",
        )

    assert shutdown_calls == ["shutdown"]

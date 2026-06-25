from pathlib import Path

import numpy as np
import pandas as pd

from biotrainkit.data import DataBundle, TabularDataset
from biotrainkit.runners import run_from_config


def make_dataset(sample_ids: list[str], values: list[float]) -> TabularDataset:
    frame = pd.DataFrame({"sample": sample_ids, "value": values, "f1": values})
    return TabularDataset(
        samples=np.asarray(sample_ids, dtype=str),
        feature_names=["f1"],
        X=np.asarray(values, dtype=np.float32).reshape(-1, 1),
        y=np.asarray(values, dtype=np.float32),
        frame=frame,
        original_feature_sample_count=len(sample_ids),
        matched_feature_sample_count=len(sample_ids),
        filtered_feature_sample_count=0,
    )


def test_run_from_config_uses_reader_dispatch(monkeypatch, tmp_path: Path) -> None:
    calls = []
    data = DataBundle(
        train=make_dataset(["s1", "s2"], [1.0, 2.0]),
        valid=make_dataset(["s4"], [4.0]),
        test=make_dataset(["s3"], [3.0]),
    )

    def fake_read_data_bundle(data_config: dict) -> DataBundle:
        calls.append(data_config)
        return data

    class FakeTrainer:
        def __init__(self, output_dir: str | Path, seed: int, params: dict) -> None:
            self.output_dir = Path(output_dir)
            self.seed = seed
            self.params = params

        def fit(self, bundle: DataBundle) -> dict:
            assert bundle is data
            return {"rmse": 0.0}

    def fake_trainer_factory(task_type: str, model_name: str):
        assert task_type == "ml"
        assert model_name == "fake_model"
        return lambda output_dir, seed, params: FakeTrainer(output_dir, seed, params)

    monkeypatch.setattr("biotrainkit.readers.read_data_bundle", fake_read_data_bundle)
    monkeypatch.setattr("biotrainkit.runners.trainer_factory_by_task", fake_trainer_factory)

    data_config = {
        "format": "single_task_feature_label",
        "features": "features.csv",
        "labels": "labels.csv",
        "splits": "sample_splits.csv",
        "heldout_cv_fold": 1,
        "validation": {"method": "random", "fraction": 0.2, "seed": 7},
    }
    summary = run_from_config(
        {
            "task": {"type": "ml", "model": "fake_model"},
            "data": data_config,
            "model": {"params": {"alpha": 1}},
            "runtime": {"seed": 7},
            "output": {"dir": str(tmp_path / "run")},
            "tuning": {"enabled": False},
        }
    )

    assert calls == [data_config]
    assert summary["model"] == "fake_model"
    assert summary["metrics"] == {"rmse": 0.0}
    assert summary["train_size"] == 2
    assert summary["valid_size"] == 1
    assert summary["test_size"] == 1
    assert summary["data_filtering"]["valid"]["final_rows_after_label_expand"] == 1


def test_run_from_config_tuning_requires_validation(monkeypatch, tmp_path: Path) -> None:
    data = DataBundle(
        train=make_dataset(["s1", "s2"], [1.0, 2.0]),
        valid=None,
        test=make_dataset(["s3"], [3.0]),
    )

    monkeypatch.setattr("biotrainkit.readers.read_data_bundle", lambda config: data)

    config = {
        "task": {"type": "ml", "model": "ridge"},
        "data": {"format": "single_task_feature_label"},
        "model": {"params": {}},
        "tuning": {"enabled": True},
        "runtime": {"seed": 7},
        "output": {"dir": str(tmp_path / "run")},
    }

    from biotrainkit.runners import run_from_config

    try:
        run_from_config(config)
    except ValueError as exc:
        assert "requires a validation set" in str(exc)
    else:
        raise AssertionError("Expected tuning without validation to fail")


def test_run_from_config_tuning_refits_final_model_on_train_plus_valid(monkeypatch, tmp_path: Path) -> None:
    calls = {}
    read_calls = []
    data = DataBundle(
        train=make_dataset(["s1", "s2"], [1.0, 2.0]),
        valid=make_dataset(["s3"], [3.0]),
        test=make_dataset(["s4"], [4.0]),
    )

    def fake_read_data_bundle(config: dict) -> DataBundle:
        read_calls.append(config)
        return data

    monkeypatch.setattr("biotrainkit.readers.read_data_bundle", fake_read_data_bundle)

    def fake_grid_search(**kwargs):
        calls["grid"] = kwargs
        return {"best_config": {"alpha": 10.0}, "best_metrics": {"valid_rmse": 0.5}}

    monkeypatch.setattr("biotrainkit.tune.run_grid_search_with_data", fake_grid_search)

    class FakeTrainer:
        def __init__(self, output_dir, seed, params) -> None:
            calls["final_params"] = params

        def fit_final(self, final_data):
            calls["final_train_samples"] = final_data.train.samples.tolist()
            calls["final_valid"] = final_data.valid
            return {"rmse": 0.25}

    monkeypatch.setattr("biotrainkit.runners.trainer_factory_by_task", lambda task_type, model_name: FakeTrainer)

    from biotrainkit.runners import run_from_config

    summary = run_from_config(
        {
            "task": {"type": "ml", "model": "ridge"},
            "data": {"format": "single_task_feature_label"},
            "model": {"params": {"fit_intercept": True}},
            "tuning": {"enabled": True},
            "runtime": {"seed": 7},
            "output": {"dir": str(tmp_path / "run")},
        }
    )

    assert calls["grid"]["selection_metric"] == "valid_rmse"
    assert calls["grid"]["selection_mode"] == "min"
    assert calls["grid"]["param_grid_source"] == "default"
    assert calls["grid"]["data"] is data
    assert len(read_calls) == 1
    assert calls["final_params"] == {"fit_intercept": True, "alpha": 10.0}
    assert calls["final_train_samples"] == ["s1", "s2", "s3"]
    assert calls["final_valid"] is None
    assert summary["metrics"] == {"rmse": 0.25}

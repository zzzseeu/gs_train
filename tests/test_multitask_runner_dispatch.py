from pathlib import Path

import numpy as np
import pandas as pd

from biotrainkit.data import MultitaskGXEDataBundle, MultitaskGXEDataset
from biotrainkit.runners import run_from_config


def make_multitask_dataset(sample_ids: list[str]) -> MultitaskGXEDataset:
    frame = pd.DataFrame(
        {
            "sample": sample_ids,
            "loc_A": [1.0] * len(sample_ids),
            "ETN": [1.0] * len(sample_ids),
            "SPY": [2.0] * len(sample_ids),
            "mask_ETN": [1.0] * len(sample_ids),
            "mask_SPY": [1.0] * len(sample_ids),
        }
    )
    return MultitaskGXEDataset(
        samples=np.asarray(sample_ids, dtype=str),
        genotype_feature_names=["snp1", "snp2"],
        environment_feature_names=["loc_A"],
        traits=["ETN", "SPY"],
        genotype_X=np.ones((len(sample_ids), 2), dtype=np.float32),
        environment_X=np.ones((len(sample_ids), 1), dtype=np.float32),
        y=np.ones((len(sample_ids), 2), dtype=np.float32),
        mask=np.ones((len(sample_ids), 2), dtype=np.float32),
        frame=frame,
        original_genotype_sample_count=len(sample_ids),
        matched_genotype_sample_count=len(sample_ids),
        filtered_genotype_sample_count=0,
    )


def test_multitask_regression_uses_reader_dispatch(monkeypatch, tmp_path: Path) -> None:
    calls = []
    data = MultitaskGXEDataBundle(
        train=make_multitask_dataset(["s1", "s2"]),
        valid=make_multitask_dataset(["s3"]),
        test=make_multitask_dataset(["s4"]),
    )

    def fake_read_data_bundle(data_config: dict) -> MultitaskGXEDataBundle:
        calls.append(data_config)
        return data

    class FakeTrainer:
        def __init__(self, output_dir: str | Path, seed: int, params: dict) -> None:
            self.output_dir = Path(output_dir)
            self.seed = seed
            self.params = params

        def fit(self, bundle: MultitaskGXEDataBundle) -> dict:
            assert bundle is data
            return {"macro_rmse": 0.0}

    def fake_trainer_factory(task_type: str, model_name: str):
        assert task_type == "dl"
        assert model_name == "gxe_cross_attention"
        return lambda output_dir, seed, params: FakeTrainer(output_dir, seed, params)

    monkeypatch.setattr("biotrainkit.readers.read_data_bundle", fake_read_data_bundle)
    monkeypatch.setattr("biotrainkit.runners.trainer_factory_by_task", fake_trainer_factory)

    data_config = {
        "format": "multitask_gxe_prebuilt",
        "genotype_features": "genotype.csv",
        "phenotype_table": "multitask.csv",
        "splits": "sample_splits.csv",
        "heldout_cv_fold": 1,
        "traits": ["ETN", "SPY"],
        "environment_columns": ["loc_A"],
    }
    summary = run_from_config(
        {
            "task": {"type": "dl", "model": "gxe_cross_attention", "objective": "multitask_regression"},
            "data": data_config,
            "model": {"params": {"hidden_dim": 8}},
            "runtime": {"seed": 7},
            "output": {"dir": str(tmp_path / "run")},
            "tuning": {"enabled": False},
        }
    )

    assert calls == [data_config]
    assert summary["model"] == "gxe_cross_attention"
    assert summary["metrics"] == {"macro_rmse": 0.0}
    assert summary["train_size"] == 2
    assert summary["valid_size"] == 1
    assert summary["test_size"] == 1
    assert summary["genotype_feature_dim"] == 2
    assert summary["environment_feature_dim"] == 1
    assert summary["trait_count"] == 2


def test_multitask_tuning_uses_valid_and_final_train_valid(monkeypatch, tmp_path: Path) -> None:
    calls = {}
    data = MultitaskGXEDataBundle(
        train=make_multitask_dataset(["s1", "s2"]),
        valid=make_multitask_dataset(["s3"]),
        test=make_multitask_dataset(["s4"]),
    )
    monkeypatch.setattr("biotrainkit.readers.read_data_bundle", lambda config: data)

    def fake_grid_search(**kwargs):
        calls["grid"] = kwargs
        return {"best_config": {"hidden_dim": 64}, "best_metrics": {"valid_masked_rmse": 0.5}}

    monkeypatch.setattr("biotrainkit.tune.run_grid_search_with_data", fake_grid_search)

    class FakeTrainer:
        def __init__(self, output_dir, seed, params) -> None:
            calls["params"] = params

        def fit_final(self, final_data):
            calls["final_train_samples"] = final_data.train.samples.tolist()
            calls["final_valid"] = final_data.valid
            return {"masked_rmse": 0.4}

    monkeypatch.setattr("biotrainkit.runners.trainer_factory_by_task", lambda task_type, model_name: FakeTrainer)

    summary = run_from_config(
        {
            "task": {"type": "dl", "model": "gxe_cross_attention", "objective": "multitask_regression"},
            "data": {
                "format": "multitask_gxe_prebuilt",
                "genotype_features": "genotype.csv",
                "phenotype_table": "phenotype.csv",
                "splits": "splits.csv",
                "heldout_cv_fold": 1,
                "traits": ["ETN", "SPY"],
                "environment_columns": ["loc_A"],
            },
            "model": {"params": {}},
            "tuning": {"enabled": True},
            "runtime": {"seed": 7},
            "output": {"dir": str(tmp_path / "run")},
        }
    )

    assert calls["grid"]["data"] is data
    assert calls["grid"]["selection_metric"] == "valid_masked_rmse"
    assert calls["grid"]["selection_mode"] == "min"
    assert calls["params"] == {"hidden_dim": 64}
    assert calls["final_train_samples"] == ["s1", "s2", "s3"]
    assert calls["final_valid"] is None
    assert summary["metrics"] == {"masked_rmse": 0.4}
    assert summary["tuning"]["best_metrics"] == {"valid_masked_rmse": 0.5}

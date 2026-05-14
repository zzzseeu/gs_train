from pathlib import Path

from gs_train.tune import run_grid_search, run_grid_search_from_config


def test_run_grid_search_from_config_uses_reader_dispatch(monkeypatch, tmp_path: Path) -> None:
    calls = {}
    data_config = {"format": "legacy_feature_label", "train_features": "train.csv"}
    sentinel_data = object()

    def fake_read_data_bundle(config: dict):
        calls["data_config"] = config
        return sentinel_data

    def fake_run_grid_search_with_data(**kwargs):
        calls["grid_kwargs"] = kwargs
        return {"best_config": {"alpha": 1}, "best_metrics": {"rmse": 0.0}}

    monkeypatch.setattr("gs_train.readers.read_data_bundle", fake_read_data_bundle)
    monkeypatch.setattr("gs_train.tune._run_grid_search_with_data", fake_run_grid_search_with_data)

    result = run_grid_search_from_config(
        model_name="fake_model",
        data_config=data_config,
        output_dir=tmp_path,
        param_grid={"alpha": [1]},
        trainer_factory=lambda output_dir, seed, params: None,
        random_state=11,
    )

    assert calls["data_config"] is data_config
    assert calls["grid_kwargs"]["data"] is sentinel_data
    assert calls["grid_kwargs"]["model_name"] == "fake_model"
    assert result["best_config"] == {"alpha": 1}


def test_legacy_run_grid_search_wraps_paths_as_legacy_config(monkeypatch, tmp_path: Path) -> None:
    calls = {}

    def fake_run_grid_search_from_config(**kwargs):
        calls.update(kwargs)
        return {"best_config": {}, "best_metrics": {}}

    monkeypatch.setattr("gs_train.tune.run_grid_search_from_config", fake_run_grid_search_from_config)

    result = run_grid_search(
        model_name="fake_model",
        train_feature_path="train.csv",
        test_feature_path="test.csv",
        label_path="labels.csv",
        output_dir=tmp_path,
        param_grid={},
        trainer_factory=lambda output_dir, seed, params: None,
        random_state=3,
    )

    assert calls["data_config"] == {
        "format": "legacy_feature_label",
        "train_features": "train.csv",
        "test_features": "test.csv",
        "labels": "labels.csv",
    }
    assert result == {"best_config": {}, "best_metrics": {}}

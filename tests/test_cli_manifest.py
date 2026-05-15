import sys
from pathlib import Path

import pytest

from gs_train.cli import build_parser
from gs_train.cli import main


@pytest.mark.parametrize("model_name", ["rrblup", "gblup", "ridge", "elasticnet", "random_forest"])
def test_cli_model_override_accepts_tuning_models(model_name: str) -> None:
    parser = build_parser()

    parsed = parser.parse_args(
        [
            "--config",
            "config.yaml",
            "--model",
            model_name,
        ]
    )

    assert parsed.model == model_name


def test_cli_routes_manifest_runs(monkeypatch, tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("task:\n  type: ml\n  model: lightgbm\n", encoding="utf-8")
    manifest_path = tmp_path / "task_manifest.csv"
    manifest_path.write_text("task_id,model\njob_1,lightgbm\n", encoding="utf-8")
    calls = {}

    def fake_run_manifest_from_config(**kwargs):
        calls.update(kwargs)
        return {"task_count": 1, "succeeded": 1, "failed": 0}

    monkeypatch.setattr("gs_train.runners.run_manifest_from_config", fake_run_manifest_from_config)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gs-train",
            "--config",
            str(config_path),
            "--manifest",
            str(manifest_path),
            "--task-id",
            "job_1",
            "--output-dir",
            str(tmp_path / "batch"),
        ],
    )

    main()

    assert calls["manifest_path"] == str(manifest_path)
    assert calls["task_ids"] == ["job_1"]
    assert calls["output_dir"] == str(tmp_path / "batch")
    assert calls["base_config"]["config_path"] == str(config_path)

import sys
import importlib.util
from pathlib import Path

import pytest

from biotrainkit.cli import build_parser
from biotrainkit.cli import main
from biotrainkit.runners import merge_config_overrides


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


@pytest.mark.parametrize("flag", ["--generate-report", "--no-generate-report", "--report-format", "--report-output-dir"])
def test_cli_does_not_expose_report_options(flag: str) -> None:
    parser = build_parser()
    args = ["--config", "config.yaml", flag]
    if flag in {"--report-format", "--report-output-dir"}:
        args.append("html")

    with pytest.raises(SystemExit):
        parser.parse_args(args)


def test_reporting_module_is_removed() -> None:
    assert importlib.util.find_spec("biotrainkit.reporting") is None


def test_merge_config_overrides_does_not_add_reporting_config() -> None:
    merged = merge_config_overrides({"task": {"type": "ml"}}, {})

    assert "reporting" not in merged


def test_cli_routes_manifest_runs(monkeypatch, tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("task:\n  type: ml\n  model: lightgbm\n", encoding="utf-8")
    manifest_path = tmp_path / "task_manifest.csv"
    manifest_path.write_text("task_id,model\njob_1,lightgbm\n", encoding="utf-8")
    calls = {}

    def fake_run_manifest_from_config(**kwargs):
        calls.update(kwargs)
        return {"task_count": 1, "succeeded": 1, "failed": 0}

    monkeypatch.setattr("biotrainkit.runners.run_manifest_from_config", fake_run_manifest_from_config)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "biotrainkit",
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

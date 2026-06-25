from pathlib import Path

import pandas as pd

from biotrainkit.runners import run_manifest_from_config


def test_run_manifest_from_config_maps_rows_to_training_configs(monkeypatch, tmp_path: Path) -> None:
    manifest_path = tmp_path / "task_manifest.csv"
    pd.DataFrame(
        [
            {
                "task_id": "task_a",
                "trait": "ETN",
                "label_method": "blue",
                "feature_set": "ld_pruned",
                "model": "rrblup",
                "fold": 1,
                "label_path": "labels/etn.csv",
                "genotype_path": "features/ld.csv",
                "random_seed": 101,
            },
            {
                "task_id": "task_b",
                "trait": "ETN",
                "label_method": "blue",
                "feature_set": "gwas_qtl",
                "model": "mlp",
                "heldout_cv_fold": 2,
                "label_path": "labels/etn.csv",
                "features": "features/gwas.csv",
                "random_seed": 202,
                "output_dir": str(tmp_path / "explicit_task_b"),
            },
        ]
    ).to_csv(manifest_path, index=False)

    base_config = {
        "task": {"type": "ml", "model": "lightgbm"},
        "data": {
            "format": "single_task_feature_label",
            "features": "base_features.csv",
            "labels": "base_labels.csv",
            "splits": "splits.csv",
            "validation": {"method": "random", "fraction": 0.2, "seed": 42},
        },
        "model": {"params": {"cv_folds": 5}},
        "runtime": {"seed": 7},
        "output": {"dir": str(tmp_path / "base_run")},
        "tuning": {"enabled": False},
    }
    calls = []

    def fake_run_from_config(config: dict) -> dict:
        calls.append(config)
        output_dir = Path(config["output"]["dir"])
        output_dir.mkdir(parents=True, exist_ok=True)
        return {
            "model": config["task"]["model"],
            "metrics": {"rmse": float(config["data"]["heldout_cv_fold"])},
            "train_size": 10,
            "test_size": 2,
        }

    monkeypatch.setattr("biotrainkit.runners.run_from_config", fake_run_from_config)

    result = run_manifest_from_config(
        base_config=base_config,
        manifest_path=manifest_path,
        output_dir=tmp_path / "batch",
    )

    assert [call["manifest_task"]["task_id"] for call in calls] == ["task_a", "task_b"]
    assert calls[0]["task"]["type"] == "ml"
    assert calls[0]["task"]["model"] == "rrblup"
    assert calls[0]["data"]["features"] == "features/ld.csv"
    assert calls[0]["data"]["labels"] == "labels/etn.csv"
    assert calls[0]["data"]["heldout_cv_fold"] == 1
    assert calls[0]["data"]["validation"] == {"method": "random", "fraction": 0.2, "seed": 42}
    assert calls[0]["runtime"]["seed"] == 101
    assert Path(calls[0]["output"]["dir"]) == tmp_path / "batch" / "task_a"

    assert calls[1]["task"]["type"] == "dl"
    assert calls[1]["task"]["model"] == "mlp"
    assert calls[1]["data"]["features"] == "features/gwas.csv"
    assert calls[1]["data"]["heldout_cv_fold"] == 2
    assert calls[1]["runtime"]["seed"] == 202
    assert Path(calls[1]["output"]["dir"]) == tmp_path / "explicit_task_b"

    assert result["task_count"] == 2
    assert result["succeeded"] == 2
    assert result["failed"] == 0
    assert (tmp_path / "batch" / "manifest_run_summary.json").exists()
    summary_csv = pd.read_csv(tmp_path / "batch" / "manifest_run_summary.csv")
    assert summary_csv["task_id"].tolist() == ["task_a", "task_b"]
    assert summary_csv["status"].tolist() == ["succeeded", "succeeded"]


def test_run_manifest_from_config_can_select_task_ids(monkeypatch, tmp_path: Path) -> None:
    manifest_path = tmp_path / "task_manifest.csv"
    pd.DataFrame(
        [
            {"task_id": "task_a", "model": "lightgbm", "fold": 1, "label_path": "a.csv", "genotype_path": "a.csv"},
            {"task_id": "task_b", "model": "rrblup", "fold": 2, "label_path": "b.csv", "genotype_path": "b.csv"},
        ]
    ).to_csv(manifest_path, index=False)
    calls = []

    def fake_run_from_config(config: dict) -> dict:
        calls.append(config["manifest_task"]["task_id"])
        return {"metrics": {}}

    monkeypatch.setattr("biotrainkit.runners.run_from_config", fake_run_from_config)

    run_manifest_from_config(
        base_config={
            "task": {"type": "ml", "model": "lightgbm"},
            "data": {"format": "single_task_feature_label", "splits": "splits.csv"},
            "output": {"dir": str(tmp_path / "base")},
        },
        manifest_path=manifest_path,
        task_ids=["task_b,task_a"],
        output_dir=tmp_path / "batch",
    )

    assert calls == ["task_a", "task_b"]


def test_run_manifest_from_config_manifest_paths_override_base_data_keys(monkeypatch, tmp_path: Path) -> None:
    manifest_path = tmp_path / "task_manifest.csv"
    pd.DataFrame(
        [
            {
                "task_id": "task_a",
                "model": "lightgbm",
                "fold": 1,
                "label_path": "labels.csv",
                "genotype_path": "features.csv",
            }
        ]
    ).to_csv(manifest_path, index=False)
    calls = []

    def fake_run_from_config(config: dict) -> dict:
        calls.append(config)
        return {"metrics": {}}

    monkeypatch.setattr("biotrainkit.runners.run_from_config", fake_run_from_config)

    run_manifest_from_config(
        base_config={
            "task": {"type": "ml", "model": "lightgbm"},
            "data": {
                "format": "single_task_feature_label",
                "features": "old_features.csv",
                "labels": "old_labels.csv",
                "splits": "splits.csv",
            },
            "output": {"dir": str(tmp_path / "base")},
        },
        manifest_path=manifest_path,
        output_dir=tmp_path / "batch",
    )

    assert calls[0]["data"]["format"] == "single_task_feature_label"
    assert calls[0]["data"]["features"] == "features.csv"
    assert calls[0]["data"]["labels"] == "labels.csv"


def test_run_manifest_from_config_maps_multitask_rows(monkeypatch, tmp_path: Path) -> None:
    manifest_path = tmp_path / "task_manifest.csv"
    pd.DataFrame(
        [
            {
                "task_id": "gxe_a",
                "model": "gxe_cross_attention",
                "heldout_cv_fold": 1,
                "genotype_path": "features/gxe.csv",
                "phenotype_table": "phenotypes/multitask.csv",
                "random_seed": 303,
            }
        ]
    ).to_csv(manifest_path, index=False)
    calls = []

    def fake_run_from_config(config: dict) -> dict:
        calls.append(config)
        return {"metrics": {}}

    monkeypatch.setattr("biotrainkit.runners.run_from_config", fake_run_from_config)

    run_manifest_from_config(
        base_config={
            "task": {"type": "dl", "model": "gxe_cross_attention", "objective": "multitask_regression"},
            "data": {
                "format": "multitask_gxe_prebuilt",
                "genotype_features": "base_genotype.csv",
                "phenotype_table": "base_multitask.csv",
                "splits": "splits.csv",
                "traits": ["ETN", "SPY"],
                "environment_columns": ["loc_A"],
            },
            "output": {"dir": str(tmp_path / "base")},
        },
        manifest_path=manifest_path,
        output_dir=tmp_path / "batch",
    )

    assert calls[0]["task"]["type"] == "dl"
    assert calls[0]["task"]["model"] == "gxe_cross_attention"
    assert calls[0]["task"]["objective"] == "multitask_regression"
    assert calls[0]["data"]["format"] == "multitask_gxe_prebuilt"
    assert calls[0]["data"]["genotype_features"] == "features/gxe.csv"
    assert calls[0]["data"]["phenotype_table"] == "phenotypes/multitask.csv"
    assert calls[0]["data"]["heldout_cv_fold"] == 1
    assert calls[0]["runtime"]["seed"] == 303

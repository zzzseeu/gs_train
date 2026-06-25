from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import yaml


@dataclass
class LoadedRunArtifacts:
    run_dir: Path
    summary: dict
    metrics: dict
    config: dict | None
    test_predictions: pd.DataFrame
    cv_fold_metrics: pd.DataFrame
    cv_summary: pd.DataFrame
    manifest: dict
    artifact_images: list[dict]
    feature_importance_df: pd.DataFrame
    warnings: list[str] = field(default_factory=list)


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _read_csv_if_present(path: Path) -> tuple[pd.DataFrame, str | None]:
    if not path.exists():
        return pd.DataFrame(), f"Optional artifact missing: {path.name}"
    return pd.read_csv(path), None


def _discover_artifact_images(run_path: Path) -> list[dict]:
    image_suffixes = {".png", ".jpg", ".jpeg", ".svg"}
    artifacts: list[dict] = []
    for path in sorted(run_path.iterdir()):
        if path.is_file() and path.suffix.lower() in image_suffixes:
            artifacts.append({"name": path.name, "path": path, "suffix": path.suffix.lower()})
    return artifacts


def _read_feature_importance_if_present(path: Path) -> tuple[pd.DataFrame, str | None]:
    if not path.exists():
        return pd.DataFrame(), None
    try:
        return pd.read_csv(path), None
    except Exception as exc:
        return pd.DataFrame(), f"Failed to parse feature_importance.csv: {exc}"


def load_run_artifacts(run_dir: str | Path, config_path: str | Path | None = None) -> LoadedRunArtifacts:
    run_path = Path(run_dir)
    if not run_path.exists():
        raise FileNotFoundError(f"Run directory not found: {run_path}")

    summary_path = run_path / "run_summary.json"
    metrics_path = run_path / "metrics.json"
    predictions_path = run_path / "test_predictions.csv"
    if not summary_path.exists() or not metrics_path.exists() or not predictions_path.exists():
        raise FileNotFoundError(
            "Run directory is missing one of: run_summary.json, metrics.json, test_predictions.csv"
        )

    warnings: list[str] = []
    cv_fold_metrics, fold_warning = _read_csv_if_present(run_path / "cv_fold_metrics.csv")
    if fold_warning:
        warnings.append(fold_warning)
    cv_summary, summary_warning = _read_csv_if_present(run_path / "cv_summary.csv")
    if summary_warning:
        warnings.append(summary_warning)

    manifest_path = run_path / "model_manifest.json"
    manifest = _read_json(manifest_path) if manifest_path.exists() else {}
    if not manifest:
        warnings.append("Optional artifact missing: model_manifest.json")

    config = None
    if config_path is not None:
        with Path(config_path).open("r", encoding="utf-8") as fh:
            config = yaml.safe_load(fh)

    artifact_images = _discover_artifact_images(run_path)
    feature_importance_df, feature_warning = _read_feature_importance_if_present(run_path / "feature_importance.csv")
    if feature_warning:
        warnings.append(feature_warning)

    return LoadedRunArtifacts(
        run_dir=run_path,
        summary=_read_json(summary_path),
        metrics=_read_json(metrics_path),
        config=config,
        test_predictions=pd.read_csv(predictions_path),
        cv_fold_metrics=cv_fold_metrics,
        cv_summary=cv_summary,
        manifest=manifest,
        artifact_images=artifact_images,
        feature_importance_df=feature_importance_df,
        warnings=warnings,
    )

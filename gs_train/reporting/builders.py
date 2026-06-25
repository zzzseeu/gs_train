from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from gs_train.reporting.loaders import LoadedRunArtifacts


@dataclass
class TrainingReport:
    meta: dict
    input_data: dict
    training_config: dict
    metrics_table: list[dict]
    cv_summary_rows: list[dict]
    prediction_analysis: dict
    predictions_df: pd.DataFrame
    artifacts: list[dict]
    generated_figures: list[dict]
    artifact_gallery: list[dict]
    feature_importance_columns: list[str]
    feature_importance_rows: list[dict]
    feature_importance_available: bool
    warnings: list[str] = field(default_factory=list)


def _metrics_table(metrics: dict) -> list[dict]:
    return [
        {"metric": key, "value": value}
        for key, value in metrics.items()
        if isinstance(value, (int, float))
    ]


def _largest_errors(predictions: pd.DataFrame, top_n: int = 10) -> list[dict]:
    if predictions.empty or not {"observed", "predicted"}.issubset(predictions.columns):
        return []

    frame = predictions.copy()
    frame["abs_error"] = (frame["observed"] - frame["predicted"]).abs()
    return frame.sort_values("abs_error", ascending=False).head(top_n).to_dict(orient="records")


def _feature_importance_sort_column(frame: pd.DataFrame) -> str | None:
    for candidate in ("importance_gain", "importance_split"):
        if candidate in frame.columns and pd.api.types.is_numeric_dtype(frame[candidate]):
            return candidate

    for column in frame.columns:
        if pd.api.types.is_numeric_dtype(frame[column]):
            return column

    return None


def _build_feature_importance_table(frame: pd.DataFrame) -> tuple[list[str], list[dict], str | None]:
    if frame.empty:
        return [], [], None

    table = frame.copy()
    sort_column = _feature_importance_sort_column(table)
    if sort_column is not None:
        table = table.sort_values(sort_column, ascending=False, kind="mergesort")

    return list(table.columns), table.to_dict(orient="records"), sort_column


def build_training_report(loaded: LoadedRunArtifacts) -> TrainingReport:
    config = loaded.config or {}
    input_data = {
        "features_path": config.get("data", {}).get("features"),
        "label_path": config.get("data", {}).get("labels"),
        "splits_path": config.get("data", {}).get("splits"),
        "heldout_cv_fold": config.get("data", {}).get("heldout_cv_fold"),
    }
    training_config = {
        "task": config.get("task", {}),
        "model": config.get("model", {}),
        "runtime": config.get("runtime", {}),
        "output": config.get("output", {}),
    }
    artifacts = [
        {"name": path.name, "path": str(path)}
        for path in sorted(loaded.run_dir.iterdir())
        if path.is_file()
    ]
    feature_importance_columns, feature_importance_rows, sort_column = _build_feature_importance_table(
        loaded.feature_importance_df
    )
    artifact_gallery = [
        {
            "title": artifact["name"],
            "name": artifact["name"],
            "source_path": str(artifact["path"]),
        }
        for artifact in loaded.artifact_images
    ]

    warnings = list(loaded.warnings)
    if not loaded.feature_importance_df.empty and sort_column is None:
        warnings.append("Feature importance table loaded, but no numeric column was available for chart generation.")

    return TrainingReport(
        meta={
            "run_dir": str(loaded.run_dir),
            "model": loaded.summary.get("model"),
            "task_type": loaded.summary.get("task_type"),
            "train_size": loaded.summary.get("train_size"),
            "test_size": loaded.summary.get("test_size"),
            "feature_dim": loaded.summary.get("feature_dim"),
        },
        input_data=input_data,
        training_config=training_config,
        metrics_table=_metrics_table(loaded.metrics),
        cv_summary_rows=loaded.cv_summary.to_dict(orient="records"),
        prediction_analysis={
            "row_count": int(len(loaded.test_predictions)),
            "largest_errors": _largest_errors(loaded.test_predictions),
            "feature_importance_sort_column": sort_column,
        },
        predictions_df=loaded.test_predictions.copy(),
        artifacts=artifacts,
        generated_figures=[],
        artifact_gallery=artifact_gallery,
        feature_importance_columns=feature_importance_columns,
        feature_importance_rows=feature_importance_rows,
        feature_importance_available=not loaded.feature_importance_df.empty,
        warnings=warnings,
    )

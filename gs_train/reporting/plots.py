from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def write_prediction_scatter(predictions_df: pd.DataFrame, output_path: Path) -> Path | None:
    required = {"observed", "predicted"}
    if predictions_df.empty or not required.issubset(predictions_df.columns):
        return None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 6), dpi=200)
    plt.scatter(
        predictions_df["predicted"],
        predictions_df["observed"],
        alpha=0.7,
        edgecolors="black",
        linewidths=0.4,
    )
    low = min(predictions_df["observed"].min(), predictions_df["predicted"].min())
    high = max(predictions_df["observed"].max(), predictions_df["predicted"].max())
    plt.plot([low, high], [low, high], "r--", linewidth=1.0)
    plt.xlabel("Predicted")
    plt.ylabel("Observed")
    plt.title("Observed vs Predicted")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    return output_path


def write_feature_importance_bar(feature_importance_df: pd.DataFrame, output_path: Path, top_n: int = 30) -> Path | None:
    if feature_importance_df.empty:
        return None

    metric_column = None
    for candidate in ("importance_gain", "importance_split"):
        if candidate in feature_importance_df.columns and pd.api.types.is_numeric_dtype(feature_importance_df[candidate]):
            metric_column = candidate
            break

    if metric_column is None:
        for column in feature_importance_df.columns:
            if pd.api.types.is_numeric_dtype(feature_importance_df[column]):
                metric_column = column
                break

    if metric_column is None:
        return None

    label_column = "feature" if "feature" in feature_importance_df.columns else feature_importance_df.columns[0]
    frame = feature_importance_df[[label_column, metric_column]].copy()
    frame = frame.sort_values(metric_column, ascending=False, kind="mergesort").head(top_n)
    frame = frame.iloc[::-1]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    height = max(6, min(12, 0.38 * len(frame) + 1.5))
    plt.figure(figsize=(10, height), dpi=200)
    plt.barh(frame[label_column].astype(str), frame[metric_column], color="#2563eb")
    plt.xlabel(metric_column)
    plt.ylabel(label_column)
    plt.title(f"Feature Importance Top {min(top_n, len(frame))}")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    return output_path

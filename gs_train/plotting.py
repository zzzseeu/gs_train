from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_loss_curves(history: pd.DataFrame, output_path: str | Path, title: str) -> None:
    if history.empty:
        return

    plt.figure(figsize=(8, 5), dpi=200)
    for column in history.columns:
        if column == "epoch":
            continue
        plt.plot(history["epoch"], history[column], label=column)
    plt.xlabel("Epoch / iteration")
    plt.ylabel("Loss")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metrics: dict[str, float],
    output_path: str | Path,
    title: str,
) -> None:
    plt.figure(figsize=(7, 7), dpi=200)
    plt.scatter(y_pred, y_true, alpha=0.7, edgecolors="black", linewidths=0.5)

    xy_min = float(min(np.min(y_true), np.min(y_pred)))
    xy_max = float(max(np.max(y_true), np.max(y_pred)))
    plt.plot([xy_min, xy_max], [xy_min, xy_max], "r--", linewidth=1.5)

    plt.xlabel("Predicted")
    plt.ylabel("Observed")
    plt.title(
        f"{title}\nR2={metrics['r2']:.4f}  Pearson={metrics['pearson']:.4f}  RMSE={metrics['rmse']:.4f}"
    )
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_metric_bars(metrics: dict[str, float], output_path: str | Path, title: str) -> None:
    scalar_metrics = {
        key: value
        for key, value in metrics.items()
        if isinstance(value, (int, float)) and not np.isnan(value)
    }
    if not scalar_metrics:
        return

    names = list(scalar_metrics.keys())
    values = [scalar_metrics[name] for name in names]

    plt.figure(figsize=(10, 5), dpi=200)
    bars = plt.bar(names, values, color="#4C78A8")
    plt.xticks(rotation=30, ha="right")
    plt.title(title)
    plt.ylabel("Metric value")

    for bar, value in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.4f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_cv_metric_summary(
    summary_df: pd.DataFrame,
    output_path: str | Path,
    title: str,
) -> None:
    if summary_df.empty:
        return

    plot_df = summary_df.copy()
    plot_df = plot_df.replace([np.inf, -np.inf], np.nan)
    plot_df = plot_df.dropna(subset=["mean"])
    if plot_df.empty:
        return

    plt.figure(figsize=(10, 5), dpi=200)
    positions = np.arange(len(plot_df))
    means = plot_df["mean"].to_numpy(dtype=float)
    stds = plot_df["std"].fillna(0.0).to_numpy(dtype=float)
    plt.bar(positions, means, yerr=stds, capsize=5, color="#4C78A8", alpha=0.85)
    plt.xticks(positions, plot_df["metric"], rotation=30, ha="right")
    plt.ylabel("Cross-validation score")
    plt.title(title)

    for idx, value in enumerate(means):
        plt.text(idx, value, f"{value:.4f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_fold_variability(
    fold_metrics_df: pd.DataFrame,
    metric_names: list[str],
    output_path: str | Path,
    title: str,
) -> None:
    if fold_metrics_df.empty or not metric_names:
        return

    available_metrics = [name for name in metric_names if name in fold_metrics_df.columns]
    if not available_metrics:
        return

    plt.figure(figsize=(10, 5), dpi=200)
    fold_ids = fold_metrics_df["fold"].to_numpy(dtype=int)
    for metric_name in available_metrics:
        values = pd.to_numeric(fold_metrics_df[metric_name], errors="coerce").to_numpy(dtype=float)
        plt.plot(fold_ids, values, marker="o", linewidth=1.5, label=metric_name)

    plt.xlabel("Fold")
    plt.ylabel("Metric value")
    plt.title(title)
    plt.xticks(fold_ids)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

from __future__ import annotations

import math

import numpy as np
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def sharpe_ratio(values: np.ndarray, eps: float = 1e-12) -> float:
    """Sharpe-style ratio on a numeric series.

    This is meaningful when labels/predictions represent returns or profit-like signals.
    For generic regression targets, treat it as an auxiliary dispersion-adjusted score.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return float("nan")

    std = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
    if abs(std) <= eps:
        return float("nan")
    return float(np.mean(values) / std)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    pearson = float("nan")
    if len(y_true) > 1 and np.std(y_true) > 0 and np.std(y_pred) > 0:
        pearson = float(stats.pearsonr(y_true, y_pred).statistic)

    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": float(rmse),
        "mse": float(mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "pearson": pearson,
        "sharpe_observed": sharpe_ratio(y_true),
        "sharpe_predicted": sharpe_ratio(y_pred),
        "sharpe_residual": sharpe_ratio(y_pred - y_true),
    }

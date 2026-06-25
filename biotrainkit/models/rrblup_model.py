from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import ModuleType

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from biotrainkit.data import DataBundle, build_prediction_frame
from biotrainkit.interfaces import MachineLearningTrainer
from biotrainkit.metrics import regression_metrics
from biotrainkit.plotting import (
    plot_cv_metric_summary,
    plot_fold_variability,
    plot_metric_bars,
    plot_predictions,
)


def _load_pyrrblup() -> ModuleType:
    try:
        return importlib.import_module("pyrrblup")
    except ImportError as exc:  # pragma: no cover - exercised via runtime environment
        raise ImportError(
            "pyrrBLUP is required for the rrBLUP trainer. Install it with `pip install pyrrBLUP`."
        ) from exc


class _RRBLUPRegressor:
    """Thin wrapper around pyrrBLUP mixed_solve with a trainer-compatible interface."""

    def __init__(self, tol: float = 1e-8, max_iter: int = 200):
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.beta_: np.ndarray | None = None
        self.u_: np.ndarray | None = None
        self.lambda_: float | None = None
        self.sigma_u2_: float | None = None
        self.sigma_e2_: float | None = None
        self.result_: object | None = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        lambda_bounds_log10: tuple[float, float] = (-8.0, 8.0),
    ) -> _RRBLUPRegressor:
        Z = np.asarray(X, dtype=np.float64)
        y_vec = np.asarray(y, dtype=np.float64).reshape(-1)
        if Z.ndim != 2:
            raise ValueError(f"rrBLUP expects a 2D feature matrix, got shape {Z.shape}")
        if y_vec.shape[0] != Z.shape[0]:
            raise ValueError(
                f"rrBLUP requires matching sample counts for y and X, got {y_vec.shape[0]} and {Z.shape[0]}"
            )

        pyrrblup = _load_pyrrblup()
        result = pyrrblup.mixed_solve(y_vec, Z=Z)

        beta = np.asarray(result.beta, dtype=np.float64).reshape(-1)
        u = np.asarray(result.u, dtype=np.float64).reshape(-1)
        sigma_u2 = float(getattr(result, "Vu", np.nan))
        sigma_e2 = float(getattr(result, "Ve", np.nan))
        if np.isfinite(sigma_u2) and sigma_u2 > 0:
            lam = sigma_e2 / sigma_u2
        else:
            lam = float("nan")

        self.beta_ = beta
        self.u_ = u
        self.lambda_ = lam
        self.sigma_u2_ = sigma_u2
        self.sigma_e2_ = sigma_e2
        self.result_ = result
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.beta_ is None or self.u_ is None:
            raise ValueError("rrBLUP model has not been trained.")
        Z = np.asarray(X, dtype=np.float64)
        intercept = float(self.beta_[0]) if self.beta_.size else 0.0
        return intercept + Z @ self.u_


class RRBLUPRegressorTrainer(MachineLearningTrainer):
    def __init__(
        self,
        output_dir: str | Path,
        random_state: int = 42,
        params: dict | None = None,
    ) -> None:
        super().__init__(output_dir=output_dir, random_state=random_state, params=params)
        default_params = {
            "cv_folds": 5,
            "tol": 1e-8,
            "max_iter": 200,
            "lambda_min_log10": -8.0,
            "lambda_max_log10": 8.0,
        }
        default_params.update(self.params)
        self.params = default_params

        self.cv_folds = int(self.params.get("cv_folds", 5))
        self.tol = float(self.params.get("tol", 1e-8))
        self.max_iter = int(self.params.get("max_iter", 200))
        self.lambda_bounds_log10 = (
            float(self.params.get("lambda_min_log10", -8.0)),
            float(self.params.get("lambda_max_log10", 8.0)),
        )

        self.model: _RRBLUPRegressor | None = None
        self.fold_metrics = pd.DataFrame()
        self.cv_summary = pd.DataFrame()
        self.fold_predictions = pd.DataFrame()
        self.marker_effects = pd.DataFrame()
        self.final_model_summary: dict[str, float] = {}

    def fit(self, data: DataBundle) -> dict:
        cv_result = self.cross_validate(data, persist_artifacts=True)
        self._fit_final_model(data)
        test_metrics = self.evaluate(data)
        metrics = {
            **test_metrics,
            "cv_mean_rmse": float(cv_result["summary"]["rmse"]["mean"]),
            "cv_std_rmse": float(cv_result["summary"]["rmse"]["std"]),
            "cv_mean_r2": float(cv_result["summary"]["r2"]["mean"]),
            "cv_std_r2": float(cv_result["summary"]["r2"]["std"]),
            "cv_mean_pearson": float(cv_result["summary"]["pearson"]["mean"]),
            "cv_std_pearson": float(cv_result["summary"]["pearson"]["std"]),
            "cv_mean_lambda": float(cv_result["summary"]["lambda"]["mean"]),
            "cv_std_lambda": float(cv_result["summary"]["lambda"]["std"]),
        }
        self._save_artifacts(data, metrics)
        return metrics

    def cross_validate(self, data: DataBundle, persist_artifacts: bool = True) -> dict:
        fold_payload = self._run_group_kfold_cv(data)
        if persist_artifacts:
            self._save_cv_artifacts()
        return fold_payload

    def fit_train(self, data: DataBundle) -> None:
        self._fit_final_model(data)

    def evaluate_valid(self, data: DataBundle) -> dict:
        if data.valid is None:
            raise ValueError("rrBLUP validation evaluation requires data.valid.")
        y_pred = self.predict(data.valid.X)
        metrics = regression_metrics(data.valid.y, y_pred)
        metrics.update(self.final_model_summary)
        return metrics

    def fit_final(self, data: DataBundle) -> dict:
        self._fit_final_model(data)
        metrics = self.evaluate(data)
        self._save_artifacts(data, metrics)
        return metrics

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise ValueError("Model has not been trained.")
        return self.model.predict(X)

    def evaluate(self, data: DataBundle) -> dict:
        y_pred = self.predict(data.test.X)
        metrics = regression_metrics(data.test.y, y_pred)
        metrics.update(self.final_model_summary)

        predictions = build_prediction_frame(data.test, y_pred)
        predictions.to_csv(self.output_dir / "test_predictions.csv", index=False)
        plot_predictions(
            data.test.y,
            y_pred,
            metrics,
            self.output_dir / "test_predictions.png",
            title="rrBLUP Test Set",
        )
        plot_metric_bars(metrics, self.output_dir / "metrics_overview.png", "rrBLUP Test Metrics")
        return metrics

    def _new_model(self) -> _RRBLUPRegressor:
        return _RRBLUPRegressor(tol=self.tol, max_iter=self.max_iter)

    def _fit_rrblup(self, X: np.ndarray, y: np.ndarray) -> _RRBLUPRegressor:
        model = self._new_model()
        model.fit(X, y, lambda_bounds_log10=self.lambda_bounds_log10)
        return model

    def _run_group_kfold_cv(self, data: DataBundle) -> dict:
        groups = np.asarray(data.train.samples, dtype=str)
        unique_groups = np.unique(groups)
        if unique_groups.size < 2:
            raise ValueError("rrBLUP GroupKFold requires at least 2 unique training samples.")

        n_splits = max(2, min(self.cv_folds, unique_groups.size))
        splitter = GroupKFold(n_splits=n_splits)

        fold_metrics_rows: list[dict[str, float | int]] = []
        fold_predictions: list[pd.DataFrame] = []
        for fold_idx, (train_idx, val_idx) in enumerate(
            splitter.split(data.train.X, data.train.y, groups=groups),
            start=1,
        ):
            model = self._fit_rrblup(data.train.X[train_idx], data.train.y[train_idx])
            y_val_pred = model.predict(data.train.X[val_idx])
            fold_metrics = regression_metrics(data.train.y[val_idx], y_val_pred)
            fold_metrics["fold"] = fold_idx
            fold_metrics["lambda"] = float(model.lambda_)
            fold_metrics["sigma_u2"] = float(model.sigma_u2_)
            fold_metrics["sigma_e2"] = float(model.sigma_e2_)
            fold_metrics["train_size"] = int(len(train_idx))
            fold_metrics["val_size"] = int(len(val_idx))
            fold_metrics_rows.append(fold_metrics)
            fold_predictions.append(
                pd.DataFrame(
                    {
                        "fold": fold_idx,
                        "sample": data.train.samples[val_idx],
                        "observed": data.train.y[val_idx],
                        "predicted": y_val_pred,
                    }
                )
            )

        self.fold_metrics = pd.DataFrame(fold_metrics_rows)
        self.fold_predictions = pd.concat(fold_predictions, ignore_index=True)
        self.cv_summary = self._summarize_fold_metrics(self.fold_metrics)
        return {
            "fold_metrics": self.fold_metrics.copy(),
            "summary": self.cv_summary.set_index("metric")[["mean", "std"]].to_dict(orient="index"),
        }

    def _summarize_fold_metrics(self, fold_metrics_df: pd.DataFrame) -> pd.DataFrame:
        metric_names = [
            "r2",
            "rmse",
            "mse",
            "mae",
            "pearson",
            "sharpe_observed",
            "sharpe_predicted",
            "sharpe_residual",
            "lambda",
            "sigma_u2",
            "sigma_e2",
        ]
        rows: list[dict[str, float | str]] = []
        for metric_name in metric_names:
            if metric_name not in fold_metrics_df.columns:
                continue
            metric_values = pd.to_numeric(fold_metrics_df[metric_name], errors="coerce")
            rows.append(
                {
                    "metric": metric_name,
                    "mean": float(metric_values.mean()),
                    "std": float(metric_values.std(ddof=0)),
                }
            )
        return pd.DataFrame(rows)

    def _save_cv_artifacts(self) -> None:
        if not self.fold_metrics.empty:
            self.fold_metrics.to_csv(self.output_dir / "cv_fold_metrics.csv", index=False)
            plot_fold_variability(
                self.fold_metrics,
                metric_names=["rmse", "r2", "pearson", "lambda"],
                output_path=self.output_dir / "cv_fold_variability.png",
                title="rrBLUP Cross-Validation Fold Variability",
            )
        if not self.fold_predictions.empty:
            self.fold_predictions.to_csv(self.output_dir / "cv_fold_predictions.csv", index=False)
        if not self.cv_summary.empty:
            self.cv_summary.to_csv(self.output_dir / "cv_summary.csv", index=False)
            plot_cv_metric_summary(
                self.cv_summary[self.cv_summary["metric"].isin(["rmse", "r2", "pearson", "mae", "lambda"])],
                self.output_dir / "cv_metrics_overview.png",
                title="rrBLUP Cross-Validation Metrics",
            )

    def _fit_final_model(self, data: DataBundle) -> None:
        self.model = self._fit_rrblup(data.train.X, data.train.y)
        self.final_model_summary = {
            "lambda": float(self.model.lambda_),
            "sigma_u2": float(self.model.sigma_u2_),
            "sigma_e2": float(self.model.sigma_e2_),
            "intercept": float(self.model.beta_[0]),
        }
        self.marker_effects = pd.DataFrame(
            {
                "feature": data.train.feature_names,
                "effect": self.model.u_,
                "abs_effect": np.abs(self.model.u_),
            }
        ).sort_values("abs_effect", ascending=False)

    def _save_artifacts(self, data: DataBundle, metrics: dict[str, float]) -> None:
        if self.model is None:
            raise ValueError("Model has not been trained.")

        joblib.dump(self.model, self.output_dir / "model.joblib")
        self.marker_effects.to_csv(self.output_dir / "marker_effects.csv", index=False)
        self.marker_effects.rename(columns={"effect": "importance_gain", "abs_effect": "importance_split"}).to_csv(
            self.output_dir / "feature_importance.csv",
            index=False,
        )

        with (self.output_dir / "metrics.json").open("w", encoding="utf-8") as fp:
            json.dump(metrics, fp, indent=2, ensure_ascii=False)
        saved_file_candidates = [
            "model.joblib",
            "marker_effects.csv",
            "feature_importance.csv",
            "metrics.json",
            "metrics_overview.png",
            "test_predictions.csv",
            "test_predictions.png",
            "cv_fold_metrics.csv",
            "cv_summary.csv",
            "cv_metrics_overview.png",
            "cv_fold_variability.png",
            "cv_fold_predictions.csv",
        ]
        saved_files = [name for name in saved_file_candidates if (self.output_dir / name).exists()]
        with (self.output_dir / "model_manifest.json").open("w", encoding="utf-8") as fp:
            json.dump(
                {
                    "model_type": "rrblup",
                    "feature_names": data.train.feature_names,
                    "cv_folds": self.cv_folds,
                    "params": self.params,
                    "saved_files": saved_files,
                },
                fp,
                indent=2,
                ensure_ascii=False,
            )

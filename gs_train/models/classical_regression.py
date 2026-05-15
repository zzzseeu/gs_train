from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import ModuleType

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.model_selection import GroupKFold

from gs_train.data import DataBundle, build_prediction_frame
from gs_train.interfaces import MachineLearningTrainer
from gs_train.metrics import regression_metrics
from gs_train.plotting import (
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
            "pyrrBLUP is required for the GBLUP trainer. Use the dl_train environment or install `pyrrBLUP`."
        ) from exc


def _json_ready(value):
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    if isinstance(value, tuple):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


class _GBLUPRegressor:
    """GBLUP wrapper using pyrrBLUP mixed_solve on a genomic relationship matrix."""

    def __init__(self, standardize: bool = True, jitter: float = 1e-8) -> None:
        self.standardize = bool(standardize)
        self.jitter = float(jitter)
        self.feature_mean_: np.ndarray | None = None
        self.feature_scale_: np.ndarray | None = None
        self.X_train_scaled_: np.ndarray | None = None
        self.beta_: np.ndarray | None = None
        self.alpha_: np.ndarray | None = None
        self.lambda_: float | None = None
        self.sigma_u2_: float | None = None
        self.sigma_e2_: float | None = None
        self.result_: object | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> _GBLUPRegressor:
        X_matrix = np.asarray(X, dtype=np.float64)
        y_vec = np.asarray(y, dtype=np.float64).reshape(-1)
        if X_matrix.ndim != 2:
            raise ValueError(f"GBLUP expects a 2D feature matrix, got shape {X_matrix.shape}")
        if y_vec.shape[0] != X_matrix.shape[0]:
            raise ValueError(
                f"GBLUP requires matching sample counts for y and X, got {y_vec.shape[0]} and {X_matrix.shape[0]}"
            )
        if X_matrix.shape[1] == 0:
            raise ValueError("GBLUP requires at least one genotype feature.")

        X_scaled = self._fit_transform_features(X_matrix)
        K = self._relationship_matrix(X_scaled, X_scaled)
        if self.jitter > 0:
            K = K + np.eye(K.shape[0], dtype=np.float64) * self.jitter

        pyrrblup = _load_pyrrblup()
        result = pyrrblup.mixed_solve(y_vec, K=K)

        beta = np.asarray(result.beta, dtype=np.float64).reshape(-1)
        intercept = float(beta[0]) if beta.size else float(np.mean(y_vec))
        sigma_u2 = float(getattr(result, "Vu", np.nan))
        sigma_e2 = float(getattr(result, "Ve", np.nan))
        if np.isfinite(sigma_u2) and sigma_u2 > 0:
            lam = max(sigma_e2 / sigma_u2, 0.0)
        else:
            lam = float("nan")

        lhs = K.copy()
        if np.isfinite(lam):
            lhs = lhs + np.eye(lhs.shape[0], dtype=np.float64) * lam
        rhs = y_vec - intercept
        try:
            alpha = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            alpha = np.linalg.pinv(lhs) @ rhs

        self.X_train_scaled_ = X_scaled
        self.beta_ = beta
        self.alpha_ = np.asarray(alpha, dtype=np.float64).reshape(-1)
        self.lambda_ = lam
        self.sigma_u2_ = sigma_u2
        self.sigma_e2_ = sigma_e2
        self.result_ = result
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.X_train_scaled_ is None or self.beta_ is None or self.alpha_ is None:
            raise ValueError("GBLUP model has not been trained.")
        X_scaled = self._transform_features(np.asarray(X, dtype=np.float64))
        K_new = self._relationship_matrix(X_scaled, self.X_train_scaled_)
        intercept = float(self.beta_[0]) if self.beta_.size else 0.0
        return intercept + K_new @ self.alpha_

    def _fit_transform_features(self, X: np.ndarray) -> np.ndarray:
        if not self.standardize:
            self.feature_mean_ = np.zeros(X.shape[1], dtype=np.float64)
            self.feature_scale_ = np.ones(X.shape[1], dtype=np.float64)
            return X
        self.feature_mean_ = np.nanmean(X, axis=0)
        scale = np.nanstd(X, axis=0)
        scale[~np.isfinite(scale) | (scale == 0)] = 1.0
        self.feature_scale_ = scale
        return self._transform_features(X)

    def _transform_features(self, X: np.ndarray) -> np.ndarray:
        if self.feature_mean_ is None or self.feature_scale_ is None:
            raise ValueError("GBLUP feature transformer has not been fitted.")
        return (X - self.feature_mean_) / self.feature_scale_

    def _relationship_matrix(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        return (left @ right.T) / float(left.shape[1])


class ClassicalRegressorTrainer(MachineLearningTrainer):
    model_type = "classical_regressor"
    plot_label = "Classical Regressor"
    default_params: dict[str, object] = {"cv_folds": 5}
    extra_summary_metrics: tuple[str, ...] = ()

    def __init__(
        self,
        output_dir: str | Path,
        random_state: int = 42,
        params: dict | None = None,
    ) -> None:
        super().__init__(output_dir=output_dir, random_state=random_state, params=params)
        merged_params = dict(self.default_params)
        merged_params.update(self.params)
        self.params = merged_params
        self.cv_folds = int(self.params.get("cv_folds", 5))
        self.model = None
        self.fold_metrics = pd.DataFrame()
        self.cv_summary = pd.DataFrame()
        self.fold_predictions = pd.DataFrame()
        self.feature_importance = pd.DataFrame()
        self.final_model_summary: dict[str, float] = {}

    def fit(self, data: DataBundle) -> dict:
        cv_result = self.cross_validate(data, persist_artifacts=True)
        self._fit_final_model(data)
        test_metrics = self.evaluate(data)

        metrics = dict(test_metrics)
        for metric_name in ["rmse", "r2", "pearson", *self.extra_summary_metrics]:
            if metric_name in cv_result["summary"]:
                metrics[f"cv_mean_{metric_name}"] = float(cv_result["summary"][metric_name]["mean"])
                metrics[f"cv_std_{metric_name}"] = float(cv_result["summary"][metric_name]["std"])
        self._save_artifacts(data, metrics)
        return metrics

    def cross_validate(self, data: DataBundle, persist_artifacts: bool = True) -> dict:
        fold_payload = self._run_group_kfold_cv(data)
        if persist_artifacts:
            self._save_cv_artifacts()
        return fold_payload

    def fit_train(self, data: DataBundle) -> None:
        self.model = self._fit_model(data.train.X, data.train.y)
        self.final_model_summary = self._model_summary(self.model)
        self.feature_importance = self._feature_importance(data)

    def evaluate_valid(self, data: DataBundle) -> dict:
        if data.valid is None:
            raise ValueError(f"{self.plot_label} validation evaluation requires data.valid.")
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
        return np.asarray(self.model.predict(X), dtype=np.float64)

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
            title=f"{self.plot_label} Test Set",
        )
        plot_metric_bars(
            metrics,
            self.output_dir / "metrics_overview.png",
            f"{self.plot_label} Test Metrics",
        )
        return metrics

    def _new_model(self):
        raise NotImplementedError

    def _model_params(self) -> dict:
        return {key: value for key, value in self.params.items() if key != "cv_folds"}

    def _fit_model(self, X: np.ndarray, y: np.ndarray):
        model = self._new_model()
        model.fit(X, y)
        return model

    def _run_group_kfold_cv(self, data: DataBundle) -> dict:
        groups = np.asarray(data.train.samples, dtype=str)
        unique_groups = np.unique(groups)
        if unique_groups.size < 2:
            raise ValueError(f"{self.plot_label} GroupKFold requires at least 2 unique training samples.")

        n_splits = max(2, min(self.cv_folds, unique_groups.size))
        splitter = GroupKFold(n_splits=n_splits)

        fold_metrics_rows: list[dict[str, float | int]] = []
        fold_predictions: list[pd.DataFrame] = []
        for fold_idx, (train_idx, val_idx) in enumerate(
            splitter.split(data.train.X, data.train.y, groups=groups),
            start=1,
        ):
            model = self._fit_model(data.train.X[train_idx], data.train.y[train_idx])
            y_val_pred = model.predict(data.train.X[val_idx])
            fold_metrics = regression_metrics(data.train.y[val_idx], y_val_pred)
            fold_metrics["fold"] = fold_idx
            fold_metrics["train_size"] = int(len(train_idx))
            fold_metrics["val_size"] = int(len(val_idx))
            fold_metrics.update(self._model_summary(model))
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
            *self.extra_summary_metrics,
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
                metric_names=["rmse", "r2", "pearson"],
                output_path=self.output_dir / "cv_fold_variability.png",
                title=f"{self.plot_label} Cross-Validation Fold Variability",
            )
        if not self.fold_predictions.empty:
            self.fold_predictions.to_csv(self.output_dir / "cv_fold_predictions.csv", index=False)
        if not self.cv_summary.empty:
            self.cv_summary.to_csv(self.output_dir / "cv_summary.csv", index=False)
            plot_cv_metric_summary(
                self.cv_summary[self.cv_summary["metric"].isin(["rmse", "r2", "pearson", "mae"])],
                self.output_dir / "cv_metrics_overview.png",
                title=f"{self.plot_label} Cross-Validation Metrics",
            )

    def _fit_final_model(self, data: DataBundle) -> None:
        self.model = self._fit_model(data.train.X, data.train.y)
        self.final_model_summary = self._model_summary(self.model)
        self.feature_importance = self._feature_importance(data)

    def _model_summary(self, model) -> dict[str, float]:
        return {}

    def _feature_importance(self, data: DataBundle) -> pd.DataFrame:
        if self.model is None:
            return pd.DataFrame()
        if hasattr(self.model, "feature_importances_"):
            values = np.asarray(self.model.feature_importances_, dtype=np.float64)
        elif hasattr(self.model, "coef_"):
            values = np.abs(np.asarray(self.model.coef_, dtype=np.float64).reshape(-1))
        elif hasattr(self.model, "alpha_"):
            values = np.zeros(len(data.train.feature_names), dtype=np.float64)
        else:
            return pd.DataFrame()
        return pd.DataFrame(
            {
                "feature": data.train.feature_names,
                "importance_gain": values,
                "importance_split": values,
            }
        ).sort_values("importance_gain", ascending=False)

    def _save_artifacts(self, data: DataBundle, metrics: dict[str, float]) -> None:
        if self.model is None:
            raise ValueError("Model has not been trained.")

        joblib.dump(self.model, self.output_dir / "model.joblib")
        if not self.feature_importance.empty:
            self.feature_importance.to_csv(self.output_dir / "feature_importance.csv", index=False)

        with (self.output_dir / "metrics.json").open("w", encoding="utf-8") as fp:
            json.dump(_json_ready(metrics), fp, indent=2, ensure_ascii=False, allow_nan=False)
        with (self.output_dir / "model_manifest.json").open("w", encoding="utf-8") as fp:
            json.dump(
                _json_ready(
                    {
                        "model_type": self.model_type,
                        "feature_names": data.train.feature_names,
                        "cv_folds": self.cv_folds,
                        "params": self.params,
                        "saved_files": [
                            "model.joblib",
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
                        ],
                    }
                ),
                fp,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )


class GBLUPRegressorTrainer(ClassicalRegressorTrainer):
    model_type = "gblup"
    plot_label = "GBLUP"
    default_params = {
        "cv_folds": 5,
        "standardize": True,
        "jitter": 1e-8,
    }
    extra_summary_metrics = ("lambda", "sigma_u2", "sigma_e2")

    def _new_model(self) -> _GBLUPRegressor:
        params = self._model_params()
        return _GBLUPRegressor(
            standardize=bool(params.get("standardize", True)),
            jitter=float(params.get("jitter", 1e-8)),
        )

    def _model_summary(self, model: _GBLUPRegressor) -> dict[str, float]:
        return {
            "lambda": float(model.lambda_),
            "sigma_u2": float(model.sigma_u2_),
            "sigma_e2": float(model.sigma_e2_),
        }


class RidgeRegressorTrainer(ClassicalRegressorTrainer):
    model_type = "ridge"
    plot_label = "Ridge"
    default_params = {"cv_folds": 5, "alpha": 1.0, "fit_intercept": True}

    def _new_model(self) -> Ridge:
        return Ridge(**self._model_params())


class ElasticNetRegressorTrainer(ClassicalRegressorTrainer):
    model_type = "elasticnet"
    plot_label = "ElasticNet"
    default_params = {
        "cv_folds": 5,
        "alpha": 1.0,
        "l1_ratio": 0.5,
        "fit_intercept": True,
        "max_iter": 10000,
    }

    def _new_model(self) -> ElasticNet:
        params = self._model_params()
        params.setdefault("random_state", self.random_state)
        return ElasticNet(**params)


class RandomForestRegressorTrainer(ClassicalRegressorTrainer):
    model_type = "random_forest"
    plot_label = "RandomForest"
    default_params = {
        "cv_folds": 5,
        "n_estimators": 300,
        "max_features": "sqrt",
        "min_samples_leaf": 1,
        "n_jobs": -1,
    }

    def _new_model(self) -> RandomForestRegressor:
        params = self._model_params()
        params.setdefault("random_state", self.random_state)
        return RandomForestRegressor(**params)

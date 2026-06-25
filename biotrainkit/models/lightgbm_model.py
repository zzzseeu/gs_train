from __future__ import annotations

import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from biotrainkit.data import DataBundle, build_prediction_frame
from biotrainkit.interfaces import MachineLearningTrainer
from biotrainkit.metrics import regression_metrics
from biotrainkit.plotting import (
    plot_cv_metric_summary,
    plot_fold_variability,
    plot_loss_curves,
    plot_metric_bars,
    plot_predictions,
)


class LightGBMRegressorTrainer(MachineLearningTrainer):
    def __init__(
        self,
        output_dir: str | Path,
        random_state: int = 42,
        params: dict | None = None,
        val_size: float = 0.2,
    ) -> None:
        super().__init__(output_dir=output_dir, random_state=random_state, params=params)
        self.val_size = val_size
        default_params = {
            "objective": "regression",
            "metric": "l2",
            "boosting_type": "gbdt",
            "num_leaves": 63,
            "learning_rate": 0.03,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "lambda_l1": 0.0,
            "lambda_l2": 0.0,
            "device_type": "cpu",
            "verbosity": -1,
            "num_threads": -1,
        }
        default_params.update(self.params)
        self.params = default_params

        self.num_boost_round = int(self.params.pop("num_boost_round", 800))
        self.early_stopping_rounds = int(self.params.pop("early_stopping_rounds", 50))
        self.cv_folds = int(self.params.pop("cv_folds", 5))
        self.final_num_boost_round: int | None = None
        self.model: lgb.Booster | None = None
        self.loss_history = pd.DataFrame()
        self.fold_metrics = pd.DataFrame()
        self.cv_summary = pd.DataFrame()
        self.fold_predictions = pd.DataFrame()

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
            "cv_mean_best_iteration": float(cv_result["best_iteration"]["mean"]),
            "cv_std_best_iteration": float(cv_result["best_iteration"]["std"]),
        }
        self._save_artifacts(data, metrics)
        return metrics

    def cross_validate(self, data: DataBundle, persist_artifacts: bool = True) -> dict:
        fold_payload = self._run_group_kfold_cv(data)
        if persist_artifacts:
            self._save_cv_artifacts()
        return fold_payload

    def fit_train(self, data: DataBundle) -> None:
        self._fit_with_explicit_valid(data)

    def evaluate_valid(self, data: DataBundle) -> dict:
        if data.valid is None:
            raise ValueError("LightGBM validation evaluation requires data.valid.")
        y_pred = self.predict(data.valid.X)
        return regression_metrics(data.valid.y, y_pred)

    def fit_final(self, data: DataBundle) -> dict:
        self._fit_final_model(data)
        metrics = self.evaluate(data)
        self._save_artifacts(data, metrics)
        return metrics

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise ValueError("Model has not been trained.")
        best_iteration = self.model.best_iteration or self.final_num_boost_round or self.num_boost_round
        return self.model.predict(X, num_iteration=best_iteration)

    def evaluate(self, data: DataBundle) -> dict:
        y_pred = self.predict(data.test.X)
        metrics = regression_metrics(data.test.y, y_pred)

        predictions = build_prediction_frame(data.test, y_pred)
        predictions.to_csv(self.output_dir / "test_predictions.csv", index=False)
        plot_predictions(
            data.test.y,
            y_pred,
            metrics,
            self.output_dir / "test_predictions.png",
            title="LightGBM Test Set",
        )
        plot_metric_bars(metrics, self.output_dir / "metrics_overview.png", "LightGBM Test Metrics")
        return metrics

    def _run_group_kfold_cv(self, data: DataBundle) -> dict:
        groups = np.asarray(data.train.samples, dtype=str)
        unique_groups = np.unique(groups)
        if unique_groups.size < 2:
            raise ValueError("LightGBM GroupKFold requires at least 2 unique training samples.")

        n_splits = max(2, min(self.cv_folds, unique_groups.size))
        splitter = GroupKFold(n_splits=n_splits)

        fold_metrics_rows: list[dict[str, float | int]] = []
        fold_predictions: list[pd.DataFrame] = []
        loss_frames: list[pd.DataFrame] = []
        best_iterations: list[int] = []

        for fold_idx, (train_idx, val_idx) in enumerate(
            splitter.split(data.train.X, data.train.y, groups=groups),
            start=1,
        ):
            X_train = data.train.X[train_idx]
            y_train = data.train.y[train_idx]
            X_val = data.train.X[val_idx]
            y_val = data.train.y[val_idx]

            train_dataset = lgb.Dataset(X_train, label=y_train)
            val_dataset = lgb.Dataset(X_val, label=y_val)

            evals_result: dict = {}
            model = lgb.train(
                self.params,
                train_dataset,
                num_boost_round=self.num_boost_round,
                valid_sets=[train_dataset, val_dataset],
                valid_names=["train", "val"],
                callbacks=[
                    lgb.early_stopping(self.early_stopping_rounds, verbose=False),
                    lgb.record_evaluation(evals_result),
                ],
            )

            best_iteration = int(model.best_iteration or self.num_boost_round)
            best_iterations.append(best_iteration)

            train_curve = evals_result.get("train", {}).get("l2", [])
            val_curve = evals_result.get("val", {}).get("l2", [])
            fold_history = pd.DataFrame(
                {"iteration": np.arange(1, max(len(train_curve), len(val_curve)) + 1), "fold": fold_idx}
            )
            if train_curve:
                fold_history["train_loss"] = pd.Series(train_curve)
            if val_curve:
                fold_history["val_loss"] = pd.Series(val_curve)
            loss_frames.append(fold_history)

            y_val_pred = model.predict(X_val, num_iteration=best_iteration)
            fold_metrics = regression_metrics(y_val, y_val_pred)
            fold_metrics["fold"] = fold_idx
            fold_metrics["best_iteration"] = best_iteration
            fold_metrics["train_size"] = int(len(train_idx))
            fold_metrics["val_size"] = int(len(val_idx))
            fold_metrics_rows.append(fold_metrics)

            fold_predictions.append(
                pd.DataFrame(
                    {
                        "fold": fold_idx,
                        "sample": data.train.samples[val_idx],
                        "observed": y_val,
                        "predicted": y_val_pred,
                    }
                )
            )

        self.fold_metrics = pd.DataFrame(fold_metrics_rows)
        self.fold_predictions = pd.concat(fold_predictions, ignore_index=True)
        self.loss_history = self._aggregate_loss_history(loss_frames)
        self.cv_summary = self._summarize_fold_metrics(self.fold_metrics)

        best_iteration_summary = {
            "mean": float(self.fold_metrics["best_iteration"].mean()),
            "std": float(self.fold_metrics["best_iteration"].std(ddof=0)),
        }
        return {
            "fold_metrics": self.fold_metrics.copy(),
            "summary": self.cv_summary.set_index("metric")[["mean", "std"]].to_dict(orient="index"),
            "best_iteration": best_iteration_summary,
        }

    def _fit_with_explicit_valid(self, data: DataBundle) -> None:
        train_dataset = lgb.Dataset(data.train.X, label=data.train.y)
        callbacks = []
        valid_sets = None
        valid_names = None
        evals_result: dict = {}
        if data.valid is not None:
            valid_dataset = lgb.Dataset(data.valid.X, label=data.valid.y)
            valid_sets = [train_dataset, valid_dataset]
            valid_names = ["train", "valid"]
            callbacks = [
                lgb.early_stopping(self.early_stopping_rounds, verbose=False),
                lgb.record_evaluation(evals_result),
            ]

        self.model = lgb.train(
            self.params,
            train_dataset,
            num_boost_round=self.num_boost_round,
            valid_sets=valid_sets,
            valid_names=valid_names,
            callbacks=callbacks or None,
        )
        self.final_num_boost_round = int(self.model.best_iteration or self.num_boost_round)

    def _aggregate_loss_history(self, loss_frames: list[pd.DataFrame]) -> pd.DataFrame:
        if not loss_frames:
            return pd.DataFrame()

        history = pd.concat(loss_frames, ignore_index=True)
        agg_spec: dict[str, tuple[str, str]] = {}
        if "train_loss" in history.columns:
            agg_spec["train_loss"] = ("train_loss", "mean")
        if "val_loss" in history.columns:
            agg_spec["val_loss"] = ("val_loss", "mean")
        if not agg_spec:
            return pd.DataFrame()

        aggregated = history.groupby("iteration", as_index=False).agg(**agg_spec)
        aggregated = aggregated.rename(columns={"iteration": "epoch"})
        return aggregated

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
            "best_iteration",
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
                title="LightGBM Cross-Validation Fold Variability",
            )

        if not self.fold_predictions.empty:
            self.fold_predictions.to_csv(self.output_dir / "cv_fold_predictions.csv", index=False)

        if not self.cv_summary.empty:
            self.cv_summary.to_csv(self.output_dir / "cv_summary.csv", index=False)
            plot_cv_metric_summary(
                self.cv_summary[self.cv_summary["metric"].isin(["rmse", "r2", "pearson", "mae"])],
                self.output_dir / "cv_metrics_overview.png",
                title="LightGBM Cross-Validation Metrics",
            )

        if not self.loss_history.empty:
            plot_loss_curves(
                self.loss_history,
                self.output_dir / "loss_curve.png",
                title="LightGBM Cross-Validation Mean Loss",
            )
            self.loss_history.to_csv(self.output_dir / "loss_history.csv", index=False)

    def _fit_final_model(self, data: DataBundle) -> None:
        selected_rounds = self.num_boost_round
        if not self.fold_metrics.empty:
            selected_rounds = int(round(float(self.fold_metrics["best_iteration"].mean())))
        self.final_num_boost_round = max(1, selected_rounds)

        train_dataset = lgb.Dataset(data.train.X, label=data.train.y)
        self.model = lgb.train(
            self.params,
            train_dataset,
            num_boost_round=self.final_num_boost_round,
        )

    def _save_artifacts(self, data: DataBundle, metrics: dict[str, float]) -> None:
        if self.model is None:
            raise ValueError("Model has not been trained.")

        self.model.save_model(str(self.output_dir / "model.lgb"))
        joblib.dump(self.model, self.output_dir / "model.joblib")
        importance = pd.DataFrame(
            {
                "feature": data.train.feature_names,
                "importance_gain": self.model.feature_importance(importance_type="gain"),
                "importance_split": self.model.feature_importance(importance_type="split"),
            }
        ).sort_values("importance_gain", ascending=False)
        importance.to_csv(self.output_dir / "feature_importance.csv", index=False)

        with open(self.output_dir / "metrics.json", "w", encoding="utf-8") as fp:
            json.dump(metrics, fp, indent=2, ensure_ascii=False)
        with open(self.output_dir / "model_manifest.json", "w", encoding="utf-8") as fp:
            saved_files = [
                "model.lgb",
                "model.joblib",
                "feature_importance.csv",
                "metrics.json",
                "metrics_overview.png",
                "test_predictions.csv",
                "test_predictions.png",
            ]
            for optional_file in [
                "cv_fold_metrics.csv",
                "cv_summary.csv",
                "cv_metrics_overview.png",
                "cv_fold_variability.png",
                "cv_fold_predictions.csv",
                "loss_history.csv",
                "loss_curve.png",
            ]:
                if (self.output_dir / optional_file).exists():
                    saved_files.append(optional_file)
            json.dump(
                {
                    "model_type": "lightgbm",
                    "feature_names": data.train.feature_names,
                    "num_boost_round": self.num_boost_round,
                    "final_num_boost_round": self.final_num_boost_round,
                    "early_stopping_rounds": self.early_stopping_rounds,
                    "cv_folds": self.cv_folds,
                    "params": self.params,
                    "saved_files": saved_files,
                },
                fp,
                indent=2,
                ensure_ascii=False,
            )

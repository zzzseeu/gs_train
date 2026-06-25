from __future__ import annotations

import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold

try:
    from sklearn.model_selection import StratifiedGroupKFold
except ImportError:  # pragma: no cover - compatibility with older scikit-learn
    StratifiedGroupKFold = None
from sklearn.preprocessing import LabelEncoder

from biotrainkit.data import DataBundle
from biotrainkit.interfaces import MachineLearningTrainer
from biotrainkit.plotting import (
    plot_cv_metric_summary,
    plot_fold_variability,
    plot_loss_curves,
    plot_metric_bars,
)


class _LightGBMClassifierTrainerBase(MachineLearningTrainer):
    objective: str
    metric_name: str
    model_type: str
    display_name: str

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
            "objective": self.objective,
            "metric": self.metric_name,
            "boosting_type": "gbdt",
            "num_leaves": 63,
            "learning_rate": 0.03,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "lambda_l1": 0.0,
            "lambda_l2": 0.0,
            "verbosity": -1,
            "num_threads": -1,
            "seed": self.random_state,
        }
        default_params.update(self.params)
        self.params = default_params

        self.num_boost_round = int(self.params.pop("num_boost_round", 800))
        self.early_stopping_rounds = int(self.params.pop("early_stopping_rounds", 50))
        self.cv_folds = int(self.params.pop("cv_folds", 5))
        self.final_num_boost_round: int | None = None
        self.model: lgb.Booster | None = None
        self.label_encoder = LabelEncoder()
        self.classes_: np.ndarray | None = None
        self.loss_history = pd.DataFrame()
        self.fold_metrics = pd.DataFrame()
        self.cv_summary = pd.DataFrame()
        self.fold_predictions = pd.DataFrame()

    @property
    def expected_num_classes(self) -> int | None:
        return None

    def fit(self, data: DataBundle) -> dict:
        self._fit_label_encoder(data.train.y)
        cv_result = self.cross_validate(data, persist_artifacts=True)
        self._fit_final_model(data)
        test_metrics = self.evaluate(data)

        primary_metric = self._primary_metric_name()
        metrics = {
            **test_metrics,
            f"cv_mean_{primary_metric}": float(cv_result["summary"][primary_metric]["mean"]),
            f"cv_std_{primary_metric}": float(cv_result["summary"][primary_metric]["std"]),
            "cv_mean_accuracy": float(cv_result["summary"]["accuracy"]["mean"]),
            "cv_std_accuracy": float(cv_result["summary"]["accuracy"]["std"]),
            "cv_mean_log_loss": float(cv_result["summary"]["log_loss"]["mean"]),
            "cv_std_log_loss": float(cv_result["summary"]["log_loss"]["std"]),
            "cv_mean_best_iteration": float(cv_result["best_iteration"]["mean"]),
            "cv_std_best_iteration": float(cv_result["best_iteration"]["std"]),
        }
        self._save_artifacts(data, metrics)
        return metrics

    def cross_validate(self, data: DataBundle, persist_artifacts: bool = True) -> dict:
        self._fit_label_encoder(data.train.y)
        fold_payload = self._run_group_kfold_cv(data)
        if persist_artifacts:
            self._save_cv_artifacts()
        return fold_payload

    def fit_train(self, data: DataBundle) -> None:
        self._fit_label_encoder(data.train.y)
        self._fit_with_explicit_valid(data)

    def evaluate_valid(self, data: DataBundle) -> dict:
        if data.valid is None:
            raise ValueError(f"{self.display_name} validation evaluation requires data.valid.")
        y_true = self._encode_labels(data.valid.y)
        y_proba = self.predict_proba(data.valid.X)
        y_pred = np.argmax(y_proba, axis=1)
        return self._classification_metrics(y_true, y_pred, y_proba)

    def fit_final(self, data: DataBundle) -> dict:
        self._fit_label_encoder(data.train.y)
        self._fit_final_model(data)
        metrics = self.evaluate(data)
        self._save_artifacts(data, metrics)
        return metrics

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise ValueError("Model has not been trained.")
        best_iteration = self.model.best_iteration or self.final_num_boost_round or self.num_boost_round
        raw = self.model.predict(X, num_iteration=best_iteration)
        return self._normalize_probability(raw)

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        encoded_pred = np.argmax(proba, axis=1)
        return self._decode_labels(encoded_pred)

    def evaluate(self, data: DataBundle) -> dict:
        y_true = self._encode_labels(data.test.y)
        y_proba = self.predict_proba(data.test.X)
        y_pred = np.argmax(y_proba, axis=1)
        metrics = self._classification_metrics(y_true, y_pred, y_proba)

        predictions = self._build_prediction_frame(data.test, y_true, y_pred, y_proba)
        predictions.to_csv(self.output_dir / "test_predictions.csv", index=False)
        self._save_confusion_matrix(y_true, y_pred, self.output_dir / "test_confusion_matrix.csv")
        plot_metric_bars(metrics, self.output_dir / "metrics_overview.png", f"{self.display_name} Test Metrics")
        return metrics

    def _run_group_kfold_cv(self, data: DataBundle) -> dict:
        groups = np.asarray(data.train.samples, dtype=str)
        unique_groups = np.unique(groups)
        if unique_groups.size < 2:
            raise ValueError(f"{self.display_name} GroupKFold requires at least 2 unique training samples.")

        X = data.train.X
        y = self._encode_labels(data.train.y)
        self._validate_encoded_labels(y)

        n_splits = self._effective_n_splits(y, unique_groups.size)
        splitter = self._build_cv_splitter(n_splits, y)

        fold_metrics_rows: list[dict[str, float | int]] = []
        fold_predictions: list[pd.DataFrame] = []
        loss_frames: list[pd.DataFrame] = []

        for fold_idx, (train_idx, val_idx) in enumerate(
            splitter.split(X, y, groups=groups),
            start=1,
        ):
            X_train = X[train_idx]
            y_train = y[train_idx]
            X_val = X[val_idx]
            y_val = y[val_idx]
            self._validate_fold_labels(y_train, fold_idx)

            train_dataset = lgb.Dataset(X_train, label=y_train)
            val_dataset = lgb.Dataset(X_val, label=y_val)

            evals_result: dict = {}
            model = lgb.train(
                self._training_params(),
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

            train_curve = evals_result.get("train", {}).get(self.metric_name, [])
            val_curve = evals_result.get("val", {}).get(self.metric_name, [])
            fold_history = pd.DataFrame(
                {"iteration": np.arange(1, max(len(train_curve), len(val_curve)) + 1), "fold": fold_idx}
            )
            if train_curve:
                fold_history["train_loss"] = pd.Series(train_curve)
            if val_curve:
                fold_history["val_loss"] = pd.Series(val_curve)
            loss_frames.append(fold_history)

            y_val_proba = self._normalize_probability(model.predict(X_val, num_iteration=best_iteration))
            y_val_pred = np.argmax(y_val_proba, axis=1)
            fold_metrics = self._classification_metrics(y_val, y_val_pred, y_val_proba)
            fold_metrics["fold"] = fold_idx
            fold_metrics["best_iteration"] = best_iteration
            fold_metrics["train_size"] = int(len(train_idx))
            fold_metrics["val_size"] = int(len(val_idx))
            fold_metrics_rows.append(fold_metrics)

            fold_predictions.append(
                self._build_prediction_frame(data.train, y_val, y_val_pred, y_val_proba, fold_idx, val_idx)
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
        train_dataset = lgb.Dataset(data.train.X, label=self._encode_labels(data.train.y))
        callbacks = []
        valid_sets = None
        valid_names = None
        evals_result: dict = {}
        if data.valid is not None:
            valid_dataset = lgb.Dataset(data.valid.X, label=self._encode_labels(data.valid.y))
            valid_sets = [train_dataset, valid_dataset]
            valid_names = ["train", "valid"]
            callbacks = [
                lgb.early_stopping(self.early_stopping_rounds, verbose=False),
                lgb.record_evaluation(evals_result),
            ]

        self.model = lgb.train(
            self._training_params(),
            train_dataset,
            num_boost_round=self.num_boost_round,
            valid_sets=valid_sets,
            valid_names=valid_names,
            callbacks=callbacks or None,
        )
        self.final_num_boost_round = int(self.model.best_iteration or self.num_boost_round)

    def _fit_label_encoder(self, y: np.ndarray) -> None:
        self.label_encoder.fit(np.asarray(y))
        self.classes_ = self.label_encoder.classes_
        if self.expected_num_classes is not None and len(self.classes_) != self.expected_num_classes:
            raise ValueError(
                f"{self.display_name} requires exactly {self.expected_num_classes} classes, "
                f"got {len(self.classes_)}: {self.classes_.tolist()}"
            )
        if len(self.classes_) < 2:
            raise ValueError(f"{self.display_name} requires at least 2 classes.")

    def _encode_labels(self, y: np.ndarray) -> np.ndarray:
        if self.classes_ is None:
            self._fit_label_encoder(y)
        return self.label_encoder.transform(np.asarray(y))

    def _decode_labels(self, y: np.ndarray) -> np.ndarray:
        return self.label_encoder.inverse_transform(np.asarray(y, dtype=int))

    def _validate_encoded_labels(self, y: np.ndarray) -> None:
        observed_classes = np.unique(y)
        if observed_classes.size != self.num_classes:
            raise ValueError(
                f"{self.display_name} expected {self.num_classes} encoded classes, "
                f"got {observed_classes.tolist()}"
            )

    def _effective_n_splits(self, y: np.ndarray, unique_group_count: int) -> int:
        n_splits = max(2, min(self.cv_folds, unique_group_count))
        _, class_counts = np.unique(y, return_counts=True)
        min_class_count = int(class_counts.min())
        if 1 < min_class_count < n_splits:
            n_splits = min_class_count
        return n_splits

    def _build_cv_splitter(self, n_splits: int, y: np.ndarray):
        _, class_counts = np.unique(y, return_counts=True)
        min_class_count = int(class_counts.min())
        if StratifiedGroupKFold is None or min_class_count < n_splits:
            return GroupKFold(n_splits=n_splits)
        return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)

    @property
    def num_classes(self) -> int:
        if self.classes_ is None:
            raise ValueError("Labels have not been encoded.")
        return int(len(self.classes_))

    def _training_params(self) -> dict:
        params = dict(self.params)
        params["objective"] = self.objective
        params["metric"] = self.metric_name
        if self.objective == "multiclass":
            params["num_class"] = self.num_classes
        return params

    def _normalize_probability(self, raw: np.ndarray) -> np.ndarray:
        raw = np.asarray(raw)
        if self.objective == "binary":
            positive = raw.reshape(-1)
            return np.column_stack([1.0 - positive, positive])
        if raw.ndim == 1:
            raw = raw.reshape(-1, self.num_classes)
        return raw

    def _classification_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> dict[str, float]:
        labels = list(range(self.num_classes))
        metrics = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "log_loss": self._safe_log_loss(y_true, y_proba, labels),
        }
        metrics.update(self._averaged_metrics(y_true, y_pred, y_proba, labels))
        return metrics

    def _validate_fold_labels(self, y_train: np.ndarray, fold_idx: int) -> None:
        observed_classes = np.unique(y_train)
        if observed_classes.size < 2:
            raise ValueError(
                f"Fold {fold_idx} training split for {self.display_name} has fewer than 2 classes. "
                "Reduce cv_folds or rebalance grouped samples."
            )

    def _averaged_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: np.ndarray,
        labels: list[int],
    ) -> dict[str, float]:
        raise NotImplementedError

    def _safe_log_loss(self, y_true: np.ndarray, y_proba: np.ndarray, labels: list[int]) -> float:
        try:
            return float(log_loss(y_true, y_proba, labels=labels))
        except ValueError:
            return float("nan")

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
            "accuracy",
            "precision",
            "recall",
            "f1",
            "precision_macro",
            "recall_macro",
            "f1_macro",
            "precision_weighted",
            "recall_weighted",
            "f1_weighted",
            "roc_auc",
            "roc_auc_ovr",
            "log_loss",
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
                metric_names=self._cv_plot_metrics(),
                output_path=self.output_dir / "cv_fold_variability.png",
                title=f"{self.display_name} Cross-Validation Fold Variability",
            )

        if not self.fold_predictions.empty:
            self.fold_predictions.to_csv(self.output_dir / "cv_fold_predictions.csv", index=False)

        if not self.cv_summary.empty:
            self.cv_summary.to_csv(self.output_dir / "cv_summary.csv", index=False)
            plot_cv_metric_summary(
                self.cv_summary[self.cv_summary["metric"].isin(self._cv_plot_metrics())],
                self.output_dir / "cv_metrics_overview.png",
                title=f"{self.display_name} Cross-Validation Metrics",
            )

        if not self.loss_history.empty:
            plot_loss_curves(
                self.loss_history,
                self.output_dir / "loss_curve.png",
                title=f"{self.display_name} Cross-Validation Mean Loss",
            )
            self.loss_history.to_csv(self.output_dir / "loss_history.csv", index=False)

    def _fit_final_model(self, data: DataBundle) -> None:
        selected_rounds = self.num_boost_round
        if not self.fold_metrics.empty:
            selected_rounds = int(round(float(self.fold_metrics["best_iteration"].mean())))
        self.final_num_boost_round = max(1, selected_rounds)

        train_dataset = lgb.Dataset(data.train.X, label=self._encode_labels(data.train.y))
        self.model = lgb.train(
            self._training_params(),
            train_dataset,
            num_boost_round=self.final_num_boost_round,
        )

    def _build_prediction_frame(
        self,
        dataset,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: np.ndarray,
        fold_idx: int | None = None,
        row_idx: np.ndarray | None = None,
    ) -> pd.DataFrame:
        frame = dataset.frame.iloc[row_idx].copy() if row_idx is not None else dataset.frame.copy()
        predictions = frame.drop(columns=["value"]).copy()
        if fold_idx is not None:
            predictions.insert(0, "fold", fold_idx)
        predictions["observed"] = self._decode_labels(y_true)
        predictions["predicted"] = self._decode_labels(y_pred)
        for class_idx, class_label in enumerate(self.classes_):
            predictions[f"probability_{class_label}"] = y_proba[:, class_idx]
        return predictions

    def _save_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray, output_path: Path) -> None:
        matrix = confusion_matrix(y_true, y_pred, labels=list(range(self.num_classes)))
        matrix_df = pd.DataFrame(
            matrix,
            index=[f"observed_{label}" for label in self.classes_],
            columns=[f"predicted_{label}" for label in self.classes_],
        )
        matrix_df.to_csv(output_path)

    def _save_artifacts(self, data: DataBundle, metrics: dict[str, float]) -> None:
        if self.model is None:
            raise ValueError("Model has not been trained.")

        self.model.save_model(str(self.output_dir / "model.lgb"))
        joblib.dump(self.model, self.output_dir / "model.joblib")
        joblib.dump(self.label_encoder, self.output_dir / "label_encoder.joblib")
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
                "label_encoder.joblib",
                "feature_importance.csv",
                "metrics.json",
                "metrics_overview.png",
                "test_predictions.csv",
                "test_confusion_matrix.csv",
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
                    "model_type": self.model_type,
                    "feature_names": data.train.feature_names,
                    "classes": self.classes_.tolist(),
                    "num_boost_round": self.num_boost_round,
                    "final_num_boost_round": self.final_num_boost_round,
                    "early_stopping_rounds": self.early_stopping_rounds,
                    "cv_folds": self.cv_folds,
                    "params": self._training_params(),
                    "saved_files": saved_files,
                },
                fp,
                indent=2,
                ensure_ascii=False,
            )

    def _primary_metric_name(self) -> str:
        raise NotImplementedError

    def _cv_plot_metrics(self) -> list[str]:
        raise NotImplementedError


class LightGBMBinaryClassifierTrainer(_LightGBMClassifierTrainerBase):
    objective = "binary"
    metric_name = "binary_logloss"
    model_type = "lightgbm_binary"
    display_name = "LightGBM Binary Classifier"

    @property
    def expected_num_classes(self) -> int | None:
        return 2

    def _averaged_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: np.ndarray,
        labels: list[int],
    ) -> dict[str, float]:
        metrics = {
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        }
        if np.unique(y_true).size == 2:
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba[:, 1]))
        else:
            metrics["roc_auc"] = float("nan")
        return metrics

    def _primary_metric_name(self) -> str:
        return "f1"

    def _cv_plot_metrics(self) -> list[str]:
        return ["accuracy", "f1", "roc_auc", "log_loss"]


class LightGBMMulticlassClassifierTrainer(_LightGBMClassifierTrainerBase):
    objective = "multiclass"
    metric_name = "multi_logloss"
    model_type = "lightgbm_multiclass"
    display_name = "LightGBM Multiclass Classifier"

    def _fit_label_encoder(self, y: np.ndarray) -> None:
        super()._fit_label_encoder(y)
        if self.num_classes < 3:
            raise ValueError(
                f"{self.display_name} requires at least 3 classes, got {self.num_classes}: {self.classes_.tolist()}"
            )

    def _averaged_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: np.ndarray,
        labels: list[int],
    ) -> dict[str, float]:
        metrics = {
            "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
            "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
            "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        }
        if np.unique(y_true).size == self.num_classes:
            metrics["roc_auc_ovr"] = float(roc_auc_score(y_true, y_proba, labels=labels, multi_class="ovr"))
        else:
            metrics["roc_auc_ovr"] = float("nan")
        return metrics

    def _primary_metric_name(self) -> str:
        return "f1_macro"

    def _cv_plot_metrics(self) -> list[str]:
        return ["accuracy", "f1_macro", "f1_weighted", "log_loss"]

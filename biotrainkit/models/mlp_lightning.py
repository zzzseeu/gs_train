from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from biotrainkit.data import DataBundle, build_prediction_frame
from biotrainkit.interfaces import DeepLearningTrainer
from biotrainkit.metrics import regression_metrics
from biotrainkit.plotting import (
    plot_cv_metric_summary,
    plot_fold_variability,
    plot_loss_curves,
    plot_metric_bars,
    plot_predictions,
)


def _iter_group_kfold_indices(samples: np.ndarray, cv_folds: int):
    groups = np.asarray(samples, dtype=str)
    unique_groups = np.unique(groups)
    if unique_groups.size < 2:
        raise ValueError("GroupKFold requires at least 2 unique training samples.")
    n_splits = max(2, min(int(cv_folds), unique_groups.size))
    splitter = GroupKFold(n_splits=n_splits)
    dummy_y = np.zeros(groups.shape[0], dtype=np.float32)
    yield from splitter.split(np.zeros((groups.shape[0], 1)), dummy_y, groups=groups)


def _best_epoch_from_history(history: pd.DataFrame, monitor: str = "val_loss") -> int:
    if history.empty:
        return 1
    if monitor in history.columns and history[monitor].notna().any():
        best_idx = pd.to_numeric(history[monitor], errors="coerce").idxmin()
        return int(history.loc[best_idx, "epoch"])
    return int(history["epoch"].max())


def _summarize_numeric_metrics(fold_metrics_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in fold_metrics_df.columns:
        if column in {"fold", "train_size", "val_size"}:
            continue
        values = pd.to_numeric(fold_metrics_df[column], errors="coerce").dropna()
        if values.empty:
            continue
        rows.append(
            {
                "metric": column,
                "mean": float(values.mean()),
                "std": float(values.std(ddof=0)),
                "min": float(values.min()),
                "max": float(values.max()),
            }
        )
    return pd.DataFrame(rows)


class LossHistoryCallback:
    def __init__(self) -> None:
        self.rows: list[dict[str, float]] = []

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        metrics = trainer.callback_metrics
        row = {"epoch": float(trainer.current_epoch)}
        if "train_loss" in metrics:
            row["train_loss"] = float(metrics["train_loss"].detach().cpu())
        if "val_loss" in metrics:
            row["val_loss"] = float(metrics["val_loss"].detach().cpu())
        self.rows.append(row)


class MLPRegressorModule:
    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int],
        dropout: float,
        lr: float,
        weight_decay: float,
    ) -> None:
        import lightning as L

        class _Module(L.LightningModule):
            def __init__(self) -> None:
                super().__init__()
                self.save_hyperparameters()
                layers: list[nn.Module] = []
                prev_dim = input_dim
                for hidden_dim in hidden_dims:
                    layers.extend(
                        [
                            nn.Linear(prev_dim, hidden_dim),
                            nn.ReLU(),
                            nn.Dropout(dropout),
                        ]
                    )
                    prev_dim = hidden_dim
                layers.append(nn.Linear(prev_dim, 1))
                self.network = nn.Sequential(*layers)
                self.loss_fn = nn.MSELoss()

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.network(x).squeeze(-1)

            def training_step(self, batch, batch_idx):
                x, y = batch
                preds = self(x)
                loss = self.loss_fn(preds, y)
                self.log("train_loss", loss, prog_bar=True, on_epoch=True, on_step=False)
                return loss

            def validation_step(self, batch, batch_idx):
                x, y = batch
                preds = self(x)
                loss = self.loss_fn(preds, y)
                self.log("val_loss", loss, prog_bar=True, on_epoch=True, on_step=False)
                return loss

            def predict_step(self, batch, batch_idx, dataloader_idx=0):
                x, _ = batch
                return self(x)

            def configure_optimizers(self):
                return torch.optim.Adam(self.parameters(), lr=lr, weight_decay=weight_decay)

        self.module_cls = _Module

    def build(self):
        return self.module_cls()


class LightningMLPTrainer(DeepLearningTrainer):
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
            "hidden_dims": [256, 128],
            "dropout": 0.15,
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "batch_size": 64,
            "max_epochs": 100,
            "patience": 12,
            "cv_folds": 5,
        }
        default_params.update(self.params)
        self.params = default_params

        self.scaler = StandardScaler()
        self.model = None
        self.trainer = None
        self.history = pd.DataFrame()
        self.fold_metrics = pd.DataFrame()
        self.cv_summary = pd.DataFrame()
        self.fold_predictions = pd.DataFrame()

    def fit(self, data: DataBundle) -> dict:
        cv_result = self.cross_validate(data, persist_artifacts=True)
        final_epochs = max(1, int(round(cv_result["best_epoch"]["mean"])))
        self._fit_final_model(data, max_epochs=final_epochs)

        X_test_scaled = self.scaler.transform(data.test.X)
        test_loader = self._build_loader(X_test_scaled, data.test.y, shuffle=False)
        metrics = self.evaluate(data, test_loader)
        for metric in ("rmse", "r2", "pearson"):
            if metric in cv_result["summary"]:
                metrics[f"cv_mean_{metric}"] = float(cv_result["summary"][metric]["mean"])
                metrics[f"cv_std_{metric}"] = float(cv_result["summary"][metric]["std"])
        metrics["cv_mean_best_epoch"] = float(cv_result["best_epoch"]["mean"])
        metrics["cv_std_best_epoch"] = float(cv_result["best_epoch"]["std"])
        metrics["final_max_epochs"] = float(final_epochs)
        self._save_artifacts(data, metrics)
        return metrics

    def fit_train(self, data: DataBundle) -> None:
        if data.valid is None:
            raise ValueError("Lightning MLP tuning requires data.valid.")
        self._fit_with_explicit_valid(data.train, data.valid)

    def evaluate_valid(self, data: DataBundle) -> dict:
        if data.valid is None:
            raise ValueError("Lightning MLP validation evaluation requires data.valid.")
        if not hasattr(self.scaler, "mean_"):
            self.scaler.fit(data.train.X)
        X_valid_scaled = self.scaler.transform(data.valid.X)
        valid_loader = self._build_loader(X_valid_scaled, data.valid.y, shuffle=False)
        y_pred = self.predict(valid_loader)
        return regression_metrics(data.valid.y, y_pred)

    def fit_final(self, data: DataBundle) -> dict:
        self._fit_final_model(data, max_epochs=int(self.params["max_epochs"]))
        X_test_scaled = self.scaler.transform(data.test.X)
        test_loader = self._build_loader(X_test_scaled, data.test.y, shuffle=False)
        metrics = self.evaluate(data, test_loader)
        self._save_artifacts(data, metrics)
        return metrics

    def cross_validate(self, data: DataBundle, persist_artifacts: bool = True) -> dict:
        import lightning as L
        from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint

        class _LossHistoryCallback(Callback, LossHistoryCallback):
            def __init__(self) -> None:
                Callback.__init__(self)
                LossHistoryCallback.__init__(self)

            def on_train_epoch_end(self, trainer, pl_module) -> None:
                LossHistoryCallback.on_train_epoch_end(self, trainer, pl_module)

        fold_metric_rows: list[dict[str, float | int]] = []
        fold_prediction_frames: list[pd.DataFrame] = []
        fold_history_frames: list[pd.DataFrame] = []
        best_epochs: list[int] = []

        for fold_idx, (train_idx, val_idx) in enumerate(
            _iter_group_kfold_indices(data.train.samples, int(self.params["cv_folds"])),
            start=1,
        ):
            L.seed_everything(self.random_state + fold_idx, workers=True)
            fold_scaler = StandardScaler()
            X_train_scaled = fold_scaler.fit_transform(data.train.X[train_idx])
            X_val_scaled = fold_scaler.transform(data.train.X[val_idx])

            train_loader = self._build_loader(X_train_scaled, data.train.y[train_idx], shuffle=True)
            val_loader = self._build_loader(X_val_scaled, data.train.y[val_idx], shuffle=False)

            model = self._build_model(input_dim=X_train_scaled.shape[1])
            loss_callback = _LossHistoryCallback()
            checkpoint = ModelCheckpoint(
                dirpath=self.output_dir / "cv_checkpoints" / f"fold_{fold_idx}",
                filename="best",
                monitor="val_loss",
                mode="min",
                save_top_k=1,
            )
            trainer = self._build_trainer(
                max_epochs=int(self.params["max_epochs"]),
                callbacks=[
                    EarlyStopping(
                        monitor="val_loss",
                        patience=int(self.params["patience"]),
                        mode="min",
                    ),
                    checkpoint,
                    loss_callback,
                ],
            )
            trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)

            if checkpoint.best_model_path:
                model = type(model).load_from_checkpoint(checkpoint.best_model_path)

            history = pd.DataFrame(loss_callback.rows)
            if not history.empty:
                history["epoch"] = history["epoch"].astype(int) + 1
                history["fold"] = fold_idx
                fold_history_frames.append(history)
            best_epoch = _best_epoch_from_history(history)
            best_epochs.append(best_epoch)

            y_val_pred = self._predict_with(model, trainer, val_loader)
            fold_metrics = regression_metrics(data.train.y[val_idx], y_val_pred)
            fold_metrics["fold"] = fold_idx
            fold_metrics["best_epoch"] = best_epoch
            fold_metrics["train_size"] = int(len(train_idx))
            fold_metrics["val_size"] = int(len(val_idx))
            fold_metric_rows.append(fold_metrics)
            fold_prediction_frames.append(
                pd.DataFrame(
                    {
                        "fold": fold_idx,
                        "sample": data.train.samples[val_idx],
                        "observed": data.train.y[val_idx],
                        "predicted": y_val_pred,
                    }
                )
            )

        self.fold_metrics = pd.DataFrame(fold_metric_rows)
        self.fold_predictions = pd.concat(fold_prediction_frames, ignore_index=True)
        self.history = self._aggregate_loss_history(fold_history_frames)
        self.cv_summary = _summarize_numeric_metrics(self.fold_metrics)

        if persist_artifacts:
            self._save_cv_artifacts()

        return {
            "fold_metrics": self.fold_metrics.copy(),
            "summary": self.cv_summary.set_index("metric")[["mean", "std"]].to_dict(orient="index"),
            "best_epoch": {
                "mean": float(np.mean(best_epochs)),
                "std": float(np.std(best_epochs)),
            },
        }

    def _fit_with_explicit_valid(self, train_dataset, valid_dataset) -> None:
        import lightning as L
        from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint

        class _LossHistoryCallback(Callback, LossHistoryCallback):
            def __init__(self) -> None:
                Callback.__init__(self)
                LossHistoryCallback.__init__(self)

            def on_train_epoch_end(self, trainer, pl_module) -> None:
                LossHistoryCallback.on_train_epoch_end(self, trainer, pl_module)

        L.seed_everything(self.random_state, workers=True)
        X_train_scaled = self.scaler.fit_transform(train_dataset.X)
        X_valid_scaled = self.scaler.transform(valid_dataset.X)
        train_loader = self._build_loader(X_train_scaled, train_dataset.y, shuffle=True)
        valid_loader = self._build_loader(X_valid_scaled, valid_dataset.y, shuffle=False)
        self.model = self._build_model(input_dim=X_train_scaled.shape[1])

        loss_callback = _LossHistoryCallback()
        checkpoint = ModelCheckpoint(
            dirpath=self.output_dir / "checkpoints",
            filename="best",
            monitor="val_loss",
            mode="min",
            save_top_k=1,
        )
        self.trainer = self._build_trainer(
            max_epochs=int(self.params["max_epochs"]),
            callbacks=[
                EarlyStopping(
                    monitor="val_loss",
                    patience=int(self.params["patience"]),
                    mode="min",
                ),
                checkpoint,
                loss_callback,
            ],
        )
        self.trainer.fit(self.model, train_dataloaders=train_loader, val_dataloaders=valid_loader)
        if checkpoint.best_model_path:
            self.model = type(self.model).load_from_checkpoint(checkpoint.best_model_path)

        self.history = pd.DataFrame(loss_callback.rows)
        if not self.history.empty:
            self.history["epoch"] = self.history["epoch"].astype(int) + 1
        self.history.to_csv(self.output_dir / "loss_history.csv", index=False)
        plot_loss_curves(self.history, self.output_dir / "loss_curve.png", "MLP Tuning Training Loss")

    def _fit_final_model(self, data: DataBundle, max_epochs: int) -> None:
        import lightning as L
        from lightning.pytorch.callbacks import Callback

        class _LossHistoryCallback(Callback, LossHistoryCallback):
            def __init__(self) -> None:
                Callback.__init__(self)
                LossHistoryCallback.__init__(self)

            def on_train_epoch_end(self, trainer, pl_module) -> None:
                LossHistoryCallback.on_train_epoch_end(self, trainer, pl_module)

        L.seed_everything(self.random_state, workers=True)
        X_train_scaled = self.scaler.fit_transform(data.train.X)

        train_loader = self._build_loader(X_train_scaled, data.train.y, shuffle=True)
        self.model = self._build_model(input_dim=X_train_scaled.shape[1])

        loss_callback = _LossHistoryCallback()
        self.trainer = self._build_trainer(max_epochs=max_epochs, callbacks=[loss_callback])
        self.trainer.fit(self.model, train_dataloaders=train_loader)

        self.history = pd.DataFrame(loss_callback.rows)
        if not self.history.empty:
            self.history["epoch"] = self.history["epoch"].astype(int) + 1
        self.history.to_csv(self.output_dir / "loss_history.csv", index=False)
        plot_loss_curves(self.history, self.output_dir / "loss_curve.png", "MLP Final Training Loss")

    def _build_model(self, input_dim: int):
        module_factory = MLPRegressorModule(
            input_dim=input_dim,
            hidden_dims=list(self.params["hidden_dims"]),
            dropout=float(self.params["dropout"]),
            lr=float(self.params["lr"]),
            weight_decay=float(self.params["weight_decay"]),
        )
        return module_factory.build()

    def _build_trainer(self, *, max_epochs: int, callbacks: list) -> object:
        import lightning as L

        return L.Trainer(
            default_root_dir=str(self.output_dir),
            max_epochs=int(max_epochs),
            accelerator="auto",
            devices=1,
            log_every_n_steps=1,
            callbacks=callbacks,
            enable_progress_bar=False,
            enable_model_summary=False,
        )

    def _build_loader(self, X: np.ndarray, y: np.ndarray, shuffle: bool) -> DataLoader:
        dataset = TensorDataset(
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32),
        )
        return DataLoader(
            dataset,
            batch_size=int(self.params["batch_size"]),
            shuffle=shuffle,
            num_workers=0,
        )

    def _predict_with(self, model, trainer, test_loader: DataLoader) -> np.ndarray:
        preds = trainer.predict(model, dataloaders=test_loader)
        return torch.cat(preds).detach().cpu().numpy().reshape(-1)

    def predict(self, test_loader: DataLoader) -> np.ndarray:
        if self.model is None or self.trainer is None:
            raise ValueError("Model has not been trained.")

        return self._predict_with(self.model, self.trainer, test_loader)

    def evaluate(self, data: DataBundle, test_loader: DataLoader) -> dict:
        y_pred = self.predict(test_loader)
        metrics = regression_metrics(data.test.y, y_pred)

        predictions = build_prediction_frame(data.test, y_pred)
        predictions.to_csv(self.output_dir / "test_predictions.csv", index=False)
        plot_predictions(
            data.test.y,
            y_pred,
            metrics,
            self.output_dir / "test_predictions.png",
            title="Lightning MLP Test Set",
        )
        plot_metric_bars(metrics, self.output_dir / "metrics_overview.png", "MLP Metrics")
        return metrics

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
        return history.groupby("epoch", as_index=False).agg(**agg_spec)

    def _save_cv_artifacts(self) -> None:
        self.fold_metrics.to_csv(self.output_dir / "cv_fold_metrics.csv", index=False)
        self.fold_predictions.to_csv(self.output_dir / "cv_fold_predictions.csv", index=False)
        self.cv_summary.to_csv(self.output_dir / "cv_summary.csv", index=False)
        plot_loss_curves(self.history, self.output_dir / "cv_loss_curve.png", "MLP CV Mean Loss")
        plot_fold_variability(
            self.fold_metrics,
            ["rmse", "r2", "pearson"],
            self.output_dir / "cv_fold_variability.png",
            "MLP CV Fold Metrics",
        )
        plot_cv_metric_summary(
            self.cv_summary,
            self.output_dir / "cv_metrics_overview.png",
            "MLP CV Metrics",
        )

    def _save_artifacts(self, data: DataBundle, metrics: dict[str, float]) -> None:
        torch.save(
            {
                "state_dict": self.model.state_dict() if self.model else None,
                "feature_names": data.train.feature_names,
                "scaler_mean": self.scaler.mean_.tolist(),
                "scaler_scale": self.scaler.scale_.tolist(),
                "params": self.params,
            },
            self.output_dir / "model.pt",
        )
        with open(self.output_dir / "metrics.json", "w", encoding="utf-8") as fp:
            json.dump(metrics, fp, indent=2, ensure_ascii=False)
        saved_file_candidates = [
            "model.pt",
            "metrics.json",
            "metrics_overview.png",
            "test_predictions.csv",
            "test_predictions.png",
            "loss_history.csv",
            "loss_curve.png",
            "cv_fold_metrics.csv",
            "cv_fold_predictions.csv",
            "cv_summary.csv",
            "cv_loss_curve.png",
            "cv_fold_variability.png",
            "cv_metrics_overview.png",
        ]
        saved_files = [name for name in saved_file_candidates if (self.output_dir / name).exists()]
        with open(self.output_dir / "model_manifest.json", "w", encoding="utf-8") as fp:
            json.dump(
                {
                    "model_type": "mlp",
                    "feature_names": data.train.feature_names,
                    "params": self.params,
                    "saved_files": saved_files,
                },
                fp,
                indent=2,
                ensure_ascii=False,
            )

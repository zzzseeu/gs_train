from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from biotrainkit.data import MultitaskGXEDataBundle
from biotrainkit.interfaces import DeepLearningTrainer
from biotrainkit.plotting import (
    plot_cv_metric_summary,
    plot_fold_variability,
    plot_loss_curves,
    plot_metric_bars,
)


def masked_mse_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    trait_weights: torch.Tensor | None = None,
    balancing: str = "sample_mean",
) -> torch.Tensor:
    weights = mask
    if trait_weights is not None:
        weights = weights * trait_weights.view(1, -1)
    if balancing == "equal_trait_mean":
        per_trait_denom = weights.sum(dim=0)
        valid_traits = per_trait_denom > 0
        if not valid_traits.any():
            return (pred * 0.0).sum()
        per_trait_loss = (((pred - target) ** 2) * weights).sum(dim=0)[valid_traits] / per_trait_denom[valid_traits]
        return per_trait_loss.mean()
    if balancing != "sample_mean":
        raise ValueError(f"Unsupported loss balancing mode: {balancing}")
    denom = weights.sum()
    if denom <= 0:
        return (pred * 0.0).sum()
    return (((pred - target) ** 2) * weights).sum() / denom


def _optional_float(value: float) -> float | None:
    if not math.isfinite(value):
        return None
    return float(value)


def multitask_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mask: np.ndarray,
    traits: list[str],
) -> dict[str, float | None]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    mask = np.asarray(mask, dtype=np.float64)

    metrics: dict[str, float | None] = {}
    observed_mask = mask > 0
    if observed_mask.any():
        observed_errors = y_pred[observed_mask] - y_true[observed_mask]
        metrics["masked_rmse"] = float(np.sqrt(np.mean(observed_errors**2)))
    else:
        metrics["masked_rmse"] = None
    macro_values: dict[str, list[float]] = {"rmse": [], "mae": [], "r2": [], "pearson": []}
    for idx, trait in enumerate(traits):
        observed = mask[:, idx] > 0
        count = int(observed.sum())
        metrics[f"{trait}_count"] = float(count)
        if count == 0:
            for name in ("rmse", "mae", "r2", "pearson"):
                metrics[f"{trait}_{name}"] = None
            continue

        trait_true = y_true[observed, idx]
        trait_pred = y_pred[observed, idx]
        rmse = math.sqrt(mean_squared_error(trait_true, trait_pred))
        mae = float(mean_absolute_error(trait_true, trait_pred))
        r2 = None
        pearson = None
        if count > 1:
            r2 = _optional_float(float(r2_score(trait_true, trait_pred)))
            if np.std(trait_true) > 0 and np.std(trait_pred) > 0:
                pearson = _optional_float(float(stats.pearsonr(trait_true, trait_pred).statistic))

        metrics[f"{trait}_rmse"] = float(rmse)
        metrics[f"{trait}_mae"] = mae
        metrics[f"{trait}_r2"] = r2
        metrics[f"{trait}_pearson"] = pearson
        macro_values["rmse"].append(float(rmse))
        macro_values["mae"].append(mae)
        if r2 is not None:
            macro_values["r2"].append(r2)
        if pearson is not None:
            macro_values["pearson"].append(pearson)

    for name, values in macro_values.items():
        metrics[f"macro_{name}"] = float(np.mean(values)) if values else None
    return metrics


def _fit_masked_label_scaler(y: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=np.float32)
    mask = np.asarray(mask, dtype=np.float32)
    means = np.zeros(y.shape[1], dtype=np.float32)
    scales = np.ones(y.shape[1], dtype=np.float32)
    for idx in range(y.shape[1]):
        observed = mask[:, idx] > 0
        if not observed.any():
            continue
        values = y[observed, idx].astype(np.float32)
        means[idx] = float(values.mean())
        scale = float(values.std())
        scales[idx] = scale if scale > 1e-8 else 1.0
    return means, scales


def _transform_labels(y: np.ndarray, means: np.ndarray, scales: np.ndarray) -> np.ndarray:
    return ((np.asarray(y, dtype=np.float32) - means.reshape(1, -1)) / scales.reshape(1, -1)).astype(np.float32)


def _inverse_transform_labels(y: np.ndarray, means: np.ndarray, scales: np.ndarray) -> np.ndarray:
    return (np.asarray(y, dtype=np.float32) * scales.reshape(1, -1) + means.reshape(1, -1)).astype(np.float32)


def _iter_group_kfold_indices(samples: np.ndarray, cv_folds: int):
    groups = np.asarray(samples, dtype=str)
    unique_groups = np.unique(groups)
    if unique_groups.size < 2:
        raise ValueError("GroupKFold requires at least 2 unique training samples.")
    n_splits = max(2, min(int(cv_folds), unique_groups.size))
    splitter = GroupKFold(n_splits=n_splits)
    dummy_y = np.zeros(groups.shape[0], dtype=np.float32)
    yield from splitter.split(np.zeros((groups.shape[0], 1)), dummy_y, groups=groups)


def _best_epoch_from_history(history: pd.DataFrame, monitor: str = "val_masked_mse") -> int:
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


class GXECrossAttentionModule(nn.Module):
    def __init__(
        self,
        genotype_dim: int,
        environment_dim: int,
        trait_count: int,
        hidden_dim: int = 128,
        genotype_token_count: int = 8,
        environment_token_count: int = 2,
        attention_heads: int = 4,
        trunk_hidden_dims: list[int] | None = None,
        trait_head_hidden_dims: list[int] | None = None,
        fusion_mode: str = "cross_attention",
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        supported_fusion_modes = {"cross_attention", "genotype_only", "concat"}
        if fusion_mode not in supported_fusion_modes:
            raise ValueError(f"Unsupported fusion mode: {fusion_mode}")
        self.fusion_mode = fusion_mode
        self.hidden_dim = int(hidden_dim)
        self.genotype_token_count = int(genotype_token_count)
        self.environment_token_count = int(environment_token_count)
        self.genotype_encoder: nn.Linear | None = None
        self.environment_encoder: nn.Linear | None = None
        self.cross_attention: nn.MultiheadAttention | None = None

        if self.fusion_mode == "cross_attention":
            self.genotype_encoder = nn.Linear(genotype_dim, self.hidden_dim * self.genotype_token_count)
            self.environment_encoder = nn.Linear(environment_dim, self.hidden_dim * self.environment_token_count)
            self.cross_attention = nn.MultiheadAttention(
                embed_dim=self.hidden_dim,
                num_heads=int(attention_heads),
                dropout=float(dropout),
                batch_first=True,
            )
            prev_dim = self.hidden_dim * 3
        elif self.fusion_mode == "genotype_only":
            prev_dim = genotype_dim
        else:
            prev_dim = genotype_dim + environment_dim

        trunk_layers: list[nn.Module] = []
        for hidden in trunk_hidden_dims or [128, 64]:
            trunk_layers.extend([nn.Linear(prev_dim, int(hidden)), nn.ReLU(), nn.Dropout(float(dropout))])
            prev_dim = int(hidden)
        self.trunk = nn.Sequential(*trunk_layers) if trunk_layers else nn.Identity()
        self.output_layer: nn.Module | None = None
        self.trait_heads = nn.ModuleList()
        if trait_head_hidden_dims is None:
            self.output_layer = nn.Linear(prev_dim, trait_count)
        else:
            for _ in range(trait_count):
                head_layers: list[nn.Module] = []
                head_prev_dim = prev_dim
                for hidden in trait_head_hidden_dims:
                    head_layers.extend([nn.Linear(head_prev_dim, int(hidden)), nn.ReLU(), nn.Dropout(float(dropout))])
                    head_prev_dim = int(hidden)
                head_layers.append(nn.Linear(head_prev_dim, 1))
                self.trait_heads.append(nn.Sequential(*head_layers))

    def forward(self, genotype_x: torch.Tensor, environment_x: torch.Tensor) -> torch.Tensor:
        if self.fusion_mode == "genotype_only":
            fused = genotype_x
        elif self.fusion_mode == "concat":
            fused = torch.cat([genotype_x, environment_x], dim=1)
        else:
            if self.genotype_encoder is None or self.environment_encoder is None or self.cross_attention is None:
                raise ValueError("Cross-attention layers are not initialized.")
            genotype_tokens = self.genotype_encoder(genotype_x).reshape(
                genotype_x.shape[0],
                self.genotype_token_count,
                self.hidden_dim,
            )
            environment_tokens = self.environment_encoder(environment_x).reshape(
                environment_x.shape[0],
                self.environment_token_count,
                self.hidden_dim,
            )
            attended_env, _ = self.cross_attention(
                query=environment_tokens,
                key=genotype_tokens,
                value=genotype_tokens,
                need_weights=False,
            )
            fused = torch.cat(
                [
                    genotype_tokens.mean(dim=1),
                    environment_tokens.mean(dim=1),
                    attended_env.mean(dim=1),
                ],
                dim=1,
            )
        shared = self.trunk(fused)
        if self.output_layer is not None:
            return self.output_layer(shared)
        return torch.cat([head(shared) for head in self.trait_heads], dim=1)


class _LightningGXEModule:
    def __init__(
        self,
        genotype_dim: int,
        environment_dim: int,
        trait_count: int,
        params: dict,
    ) -> None:
        import lightning as L

        class _Module(L.LightningModule):
            def __init__(self) -> None:
                super().__init__()
                self.save_hyperparameters()
                self.network = GXECrossAttentionModule(
                    genotype_dim=genotype_dim,
                    environment_dim=environment_dim,
                    trait_count=trait_count,
                    hidden_dim=int(params["hidden_dim"]),
                    genotype_token_count=int(params["genotype_token_count"]),
                    environment_token_count=int(params["environment_token_count"]),
                    attention_heads=int(params["attention_heads"]),
                    trunk_hidden_dims=list(params["trunk_hidden_dims"]),
                    trait_head_hidden_dims=(
                        list(params["trait_head_hidden_dims"])
                        if params.get("trait_head_hidden_dims") is not None
                        else None
                    ),
                    fusion_mode=str(params["fusion_mode"]),
                    dropout=float(params["dropout"]),
                )
                trait_weights = torch.tensor(params.get("trait_weights", [1.0] * trait_count), dtype=torch.float32)
                self.register_buffer("trait_weights", trait_weights)
                self.loss_balancing = str(params.get("loss_balancing", "sample_mean"))

            def forward(self, genotype_x: torch.Tensor, environment_x: torch.Tensor) -> torch.Tensor:
                return self.network(genotype_x, environment_x)

            def training_step(self, batch, batch_idx):
                genotype_x, environment_x, y, mask = batch
                preds = self(genotype_x, environment_x)
                loss = masked_mse_loss(preds, y, mask, self.trait_weights, balancing=self.loss_balancing)
                self.log("train_loss", loss, prog_bar=True, on_epoch=True, on_step=False)
                return loss

            def validation_step(self, batch, batch_idx):
                genotype_x, environment_x, y, mask = batch
                preds = self(genotype_x, environment_x)
                loss = masked_mse_loss(preds, y, mask, self.trait_weights, balancing=self.loss_balancing)
                self.log("val_loss", loss, prog_bar=True, on_epoch=True, on_step=False)
                self.log("val_masked_mse", loss, prog_bar=True, on_epoch=True, on_step=False)
                return loss

            def predict_step(self, batch, batch_idx, dataloader_idx=0):
                genotype_x, environment_x, _, _ = batch
                return self(genotype_x, environment_x)

            def configure_optimizers(self):
                return torch.optim.Adam(
                    self.parameters(),
                    lr=float(params["lr"]),
                    weight_decay=float(params["weight_decay"]),
                )

        self.module_cls = _Module

    def build(self):
        return self.module_cls()


class LossHistoryCallback:
    def __init__(self) -> None:
        self.rows: list[dict[str, float]] = []

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        metrics = trainer.callback_metrics
        row = {"epoch": float(trainer.current_epoch)}
        for name in ("train_loss", "val_loss", "val_masked_mse"):
            if name in metrics:
                row[name] = float(metrics[name].detach().cpu())
        self.rows.append(row)


class LightningGXECrossAttentionTrainer(DeepLearningTrainer):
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
            "hidden_dim": 128,
            "genotype_token_count": 8,
            "environment_token_count": 2,
            "attention_heads": 4,
            "trunk_hidden_dims": [128, 64],
            "dropout": 0.15,
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "batch_size": 64,
            "max_epochs": 150,
            "patience": 20,
            "trait_head_hidden_dims": None,
            "loss_balancing": "sample_mean",
            "fusion_mode": "cross_attention",
            "cv_folds": 5,
        }
        default_params.update(self.params)
        self.params = default_params
        self.scaler = StandardScaler()
        self.model = None
        self.trainer = None
        self.history = pd.DataFrame()
        self.label_means: np.ndarray | None = None
        self.label_scales: np.ndarray | None = None
        self.fold_metrics = pd.DataFrame()
        self.cv_summary = pd.DataFrame()
        self.fold_predictions = pd.DataFrame()

    def fit(self, data: MultitaskGXEDataBundle) -> dict:
        cv_result = self.cross_validate(data, persist_artifacts=True)
        final_epochs = max(1, int(round(cv_result["best_epoch"]["mean"])))
        self._fit_final_model(data, max_epochs=final_epochs)

        test_genotype = self.scaler.transform(data.test.genotype_X)
        if self.label_means is None or self.label_scales is None:
            raise ValueError("Label scaler has not been fitted.")
        test_y = _transform_labels(data.test.y, self.label_means, self.label_scales)
        test_loader = self._build_loader(
            test_genotype,
            data.test.environment_X,
            test_y,
            data.test.mask,
            shuffle=False,
        )
        metrics = self.evaluate(data, test_loader)
        for metric in ("macro_rmse", "macro_r2", "macro_pearson"):
            if metric in cv_result["summary"]:
                metrics[f"cv_mean_{metric}"] = float(cv_result["summary"][metric]["mean"])
                metrics[f"cv_std_{metric}"] = float(cv_result["summary"][metric]["std"])
        metrics["cv_mean_best_epoch"] = float(cv_result["best_epoch"]["mean"])
        metrics["cv_std_best_epoch"] = float(cv_result["best_epoch"]["std"])
        metrics["final_max_epochs"] = float(final_epochs)
        self._save_artifacts(data, metrics)
        return metrics

    def fit_train(self, data: MultitaskGXEDataBundle) -> None:
        if data.valid is None:
            raise ValueError("GXE cross-attention tuning requires data.valid.")
        self._fit_with_explicit_valid(data.train, data.valid)

    def evaluate_valid(self, data: MultitaskGXEDataBundle) -> dict:
        if data.valid is None:
            raise ValueError("GXE cross-attention validation evaluation requires data.valid.")
        valid_genotype = self.scaler.transform(data.valid.genotype_X)
        if self.label_means is None or self.label_scales is None:
            raise ValueError("Label scaler has not been fitted.")
        valid_y = _transform_labels(data.valid.y, self.label_means, self.label_scales)
        valid_loader = self._build_loader(
            valid_genotype,
            data.valid.environment_X,
            valid_y,
            data.valid.mask,
            shuffle=False,
        )
        valid_pred_scaled = self.predict(valid_loader)
        valid_pred = _inverse_transform_labels(valid_pred_scaled, self.label_means, self.label_scales)
        return multitask_regression_metrics(data.valid.y, valid_pred, data.valid.mask, data.valid.traits)

    def fit_final(self, data: MultitaskGXEDataBundle) -> dict:
        self._fit_final_model(data, max_epochs=int(self.params["max_epochs"]))
        test_genotype = self.scaler.transform(data.test.genotype_X)
        if self.label_means is None or self.label_scales is None:
            raise ValueError("Label scaler has not been fitted.")
        test_y = _transform_labels(data.test.y, self.label_means, self.label_scales)
        test_loader = self._build_loader(
            test_genotype,
            data.test.environment_X,
            test_y,
            data.test.mask,
            shuffle=False,
        )
        metrics = self.evaluate(data, test_loader)
        self._save_artifacts(data, metrics)
        return metrics

    def cross_validate(self, data: MultitaskGXEDataBundle, persist_artifacts: bool = True) -> dict:
        import lightning as L
        from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint

        class _LossHistoryCallback(Callback, LossHistoryCallback):
            def __init__(self) -> None:
                Callback.__init__(self)
                LossHistoryCallback.__init__(self)

            def on_train_epoch_end(self, trainer, pl_module) -> None:
                LossHistoryCallback.on_train_epoch_end(self, trainer, pl_module)

        fold_metric_rows: list[dict[str, float | int | None]] = []
        fold_prediction_frames: list[pd.DataFrame] = []
        fold_history_frames: list[pd.DataFrame] = []
        best_epochs: list[int] = []

        for fold_idx, (train_idx, val_idx) in enumerate(
            _iter_group_kfold_indices(data.train.samples, int(self.params["cv_folds"])),
            start=1,
        ):
            L.seed_everything(self.random_state + fold_idx, workers=True)
            fold_scaler = StandardScaler()
            train_genotype = fold_scaler.fit_transform(data.train.genotype_X[train_idx])
            val_genotype = fold_scaler.transform(data.train.genotype_X[val_idx])
            label_means, label_scales = _fit_masked_label_scaler(
                data.train.y[train_idx],
                data.train.mask[train_idx],
            )
            train_y = _transform_labels(data.train.y[train_idx], label_means, label_scales)
            val_y = _transform_labels(data.train.y[val_idx], label_means, label_scales)

            train_loader = self._build_loader(
                train_genotype,
                data.train.environment_X[train_idx],
                train_y,
                data.train.mask[train_idx],
                shuffle=True,
            )
            val_loader = self._build_loader(
                val_genotype,
                data.train.environment_X[val_idx],
                val_y,
                data.train.mask[val_idx],
                shuffle=False,
            )

            model = self._build_model(data)

            loss_callback = _LossHistoryCallback()
            checkpoint = ModelCheckpoint(
                dirpath=self.output_dir / "cv_checkpoints" / f"fold_{fold_idx}",
                filename="best",
                monitor="val_masked_mse",
                mode="min",
                save_top_k=1,
            )
            trainer = self._build_trainer(
                max_epochs=int(self.params["max_epochs"]),
                callbacks=[
                    EarlyStopping(
                        monitor="val_masked_mse",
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

            val_pred_scaled = self._predict_with(model, trainer, val_loader)
            val_pred = _inverse_transform_labels(val_pred_scaled, label_means, label_scales)
            fold_metrics = multitask_regression_metrics(
                data.train.y[val_idx],
                val_pred,
                data.train.mask[val_idx],
                data.train.traits,
            )
            fold_metrics["fold"] = fold_idx
            fold_metrics["best_epoch"] = best_epoch
            fold_metrics["train_size"] = int(len(train_idx))
            fold_metrics["val_size"] = int(len(val_idx))
            fold_metric_rows.append(fold_metrics)

            predictions = data.train.frame.iloc[val_idx][["sample", *data.train.environment_feature_names]].copy()
            predictions.insert(0, "fold", fold_idx)
            for trait_idx, trait in enumerate(data.train.traits):
                predictions[f"observed_{trait}"] = data.train.y[val_idx, trait_idx]
                predictions[f"predicted_{trait}"] = val_pred[:, trait_idx]
                predictions[f"mask_{trait}"] = data.train.mask[val_idx, trait_idx]
            fold_prediction_frames.append(predictions)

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
        train_genotype = self.scaler.fit_transform(train_dataset.genotype_X)
        valid_genotype = self.scaler.transform(valid_dataset.genotype_X)
        self.label_means, self.label_scales = _fit_masked_label_scaler(train_dataset.y, train_dataset.mask)
        train_y = _transform_labels(train_dataset.y, self.label_means, self.label_scales)
        valid_y = _transform_labels(valid_dataset.y, self.label_means, self.label_scales)
        train_loader = self._build_loader(
            train_genotype,
            train_dataset.environment_X,
            train_y,
            train_dataset.mask,
            shuffle=True,
        )
        valid_loader = self._build_loader(
            valid_genotype,
            valid_dataset.environment_X,
            valid_y,
            valid_dataset.mask,
            shuffle=False,
        )
        model_data = MultitaskGXEDataBundle(train=train_dataset, valid=valid_dataset, test=valid_dataset)
        self.model = self._build_model(model_data)

        loss_callback = _LossHistoryCallback()
        checkpoint = ModelCheckpoint(
            dirpath=self.output_dir / "checkpoints",
            filename="best",
            monitor="val_masked_mse",
            mode="min",
            save_top_k=1,
        )
        self.trainer = self._build_trainer(
            max_epochs=int(self.params["max_epochs"]),
            callbacks=[
                EarlyStopping(
                    monitor="val_masked_mse",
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
        plot_loss_curves(self.history, self.output_dir / "loss_curve.png", "GXE Tuning Training Loss")

    def _fit_final_model(self, data: MultitaskGXEDataBundle, max_epochs: int) -> None:
        import lightning as L
        from lightning.pytorch.callbacks import Callback

        class _LossHistoryCallback(Callback, LossHistoryCallback):
            def __init__(self) -> None:
                Callback.__init__(self)
                LossHistoryCallback.__init__(self)

            def on_train_epoch_end(self, trainer, pl_module) -> None:
                LossHistoryCallback.on_train_epoch_end(self, trainer, pl_module)

        L.seed_everything(self.random_state, workers=True)
        train_genotype = self.scaler.fit_transform(data.train.genotype_X)
        self.label_means, self.label_scales = _fit_masked_label_scaler(data.train.y, data.train.mask)
        train_y = _transform_labels(data.train.y, self.label_means, self.label_scales)
        train_loader = self._build_loader(
            train_genotype,
            data.train.environment_X,
            train_y,
            data.train.mask,
            shuffle=True,
        )
        self.model = self._build_model(data)

        loss_callback = _LossHistoryCallback()
        self.trainer = self._build_trainer(max_epochs=max_epochs, callbacks=[loss_callback])
        self.trainer.fit(self.model, train_dataloaders=train_loader)

        self.history = pd.DataFrame(loss_callback.rows)
        if not self.history.empty:
            self.history["epoch"] = self.history["epoch"].astype(int) + 1
        self.history.to_csv(self.output_dir / "loss_history.csv", index=False)
        plot_loss_curves(self.history, self.output_dir / "loss_curve.png", "GXE Cross-Attention Final Training Loss")

    def _build_model(self, data: MultitaskGXEDataBundle):
        module_factory = _LightningGXEModule(
            genotype_dim=data.train.genotype_X.shape[1],
            environment_dim=data.train.environment_X.shape[1],
            trait_count=len(data.train.traits),
            params=self.params,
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

    def _build_loader(
        self,
        genotype_X: np.ndarray,
        environment_X: np.ndarray,
        y: np.ndarray,
        mask: np.ndarray,
        shuffle: bool,
    ) -> DataLoader:
        dataset = TensorDataset(
            torch.tensor(genotype_X, dtype=torch.float32),
            torch.tensor(environment_X, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32),
            torch.tensor(mask, dtype=torch.float32),
        )
        return DataLoader(
            dataset,
            batch_size=int(self.params["batch_size"]),
            shuffle=shuffle,
            num_workers=0,
        )

    def predict(self, test_loader: DataLoader) -> np.ndarray:
        if self.model is None or self.trainer is None:
            raise ValueError("Model has not been trained.")
        return self._predict_with(self.model, self.trainer, test_loader)

    def _predict_with(self, model, trainer, test_loader: DataLoader) -> np.ndarray:
        preds = trainer.predict(model, dataloaders=test_loader)
        return torch.cat(preds, dim=0).detach().cpu().numpy()

    def evaluate(self, data: MultitaskGXEDataBundle, test_loader: DataLoader) -> dict:
        y_pred_scaled = self.predict(test_loader)
        if self.label_means is None or self.label_scales is None:
            raise ValueError("Label scaler has not been fitted.")
        y_pred = _inverse_transform_labels(y_pred_scaled, self.label_means, self.label_scales)
        metrics = multitask_regression_metrics(data.test.y, y_pred, data.test.mask, data.test.traits)
        predictions = data.test.frame[["sample", *data.test.environment_feature_names]].copy()
        for idx, trait in enumerate(data.test.traits):
            predictions[f"observed_{trait}"] = data.test.y[:, idx]
            predictions[f"predicted_{trait}"] = y_pred[:, idx]
            predictions[f"mask_{trait}"] = data.test.mask[:, idx]
        predictions.to_csv(self.output_dir / "test_predictions.csv", index=False)
        plot_metric_bars(metrics, self.output_dir / "metrics_overview.png", "GXE Multitask Metrics")
        return metrics

    def _aggregate_loss_history(self, loss_frames: list[pd.DataFrame]) -> pd.DataFrame:
        if not loss_frames:
            return pd.DataFrame()
        history = pd.concat(loss_frames, ignore_index=True)
        agg_spec: dict[str, tuple[str, str]] = {}
        for column in ("train_loss", "val_loss", "val_masked_mse"):
            if column in history.columns:
                agg_spec[column] = (column, "mean")
        if not agg_spec:
            return pd.DataFrame()
        return history.groupby("epoch", as_index=False).agg(**agg_spec)

    def _save_cv_artifacts(self) -> None:
        self.fold_metrics.to_csv(self.output_dir / "cv_fold_metrics.csv", index=False)
        self.fold_predictions.to_csv(self.output_dir / "cv_fold_predictions.csv", index=False)
        self.cv_summary.to_csv(self.output_dir / "cv_summary.csv", index=False)
        plot_loss_curves(self.history, self.output_dir / "cv_loss_curve.png", "GXE CV Mean Loss")
        plot_fold_variability(
            self.fold_metrics,
            ["macro_rmse", "macro_r2", "macro_pearson"],
            self.output_dir / "cv_fold_variability.png",
            "GXE CV Fold Metrics",
        )
        plot_cv_metric_summary(
            self.cv_summary,
            self.output_dir / "cv_metrics_overview.png",
            "GXE CV Metrics",
        )

    def _save_artifacts(self, data: MultitaskGXEDataBundle, metrics: dict[str, float | None]) -> None:
        torch.save(
            {
                "state_dict": self.model.state_dict() if self.model else None,
                "genotype_feature_names": data.train.genotype_feature_names,
                "environment_feature_names": data.train.environment_feature_names,
                "traits": data.train.traits,
                "scaler_mean": self.scaler.mean_.tolist(),
                "scaler_scale": self.scaler.scale_.tolist(),
                "label_means": self.label_means.tolist() if self.label_means is not None else None,
                "label_scales": self.label_scales.tolist() if self.label_scales is not None else None,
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
                    "model_type": "gxe_cross_attention",
                    "genotype_feature_names": data.train.genotype_feature_names,
                    "environment_feature_names": data.train.environment_feature_names,
                    "traits": data.train.traits,
                    "label_scaling": "standard",
                    "label_means": self.label_means.tolist() if self.label_means is not None else None,
                    "label_scales": self.label_scales.tolist() if self.label_scales is not None else None,
                    "params": self.params,
                    "saved_files": saved_files,
                },
                fp,
                indent=2,
                ensure_ascii=False,
            )

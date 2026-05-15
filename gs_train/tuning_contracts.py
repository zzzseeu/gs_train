from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Literal


TuningMode = Literal["min", "max"]


@dataclass(frozen=True)
class TuningSpec:
    model_name: str
    default_param_grid: dict[str, list]
    default_metric: str
    default_mode: TuningMode
    supported: bool = True
    requires_valid: bool = True


TUNING_SPECS: dict[str, TuningSpec] = {
    "lightgbm": TuningSpec(
        model_name="lightgbm",
        default_param_grid={
            "num_leaves": [31, 63],
            "learning_rate": [0.03, 0.05],
            "max_depth": [6, -1],
        },
        default_metric="valid_rmse",
        default_mode="min",
    ),
    "lightgbm_binary": TuningSpec(
        model_name="lightgbm_binary",
        default_param_grid={
            "num_leaves": [31, 63],
            "learning_rate": [0.03, 0.05],
            "max_depth": [6, -1],
        },
        default_metric="valid_f1",
        default_mode="max",
    ),
    "lightgbm_multiclass": TuningSpec(
        model_name="lightgbm_multiclass",
        default_param_grid={
            "num_leaves": [31, 63],
            "learning_rate": [0.03, 0.05],
            "max_depth": [6, -1],
        },
        default_metric="valid_f1_macro",
        default_mode="max",
    ),
    "ridge": TuningSpec(
        model_name="ridge",
        default_param_grid={"alpha": [0.1, 1.0, 10.0]},
        default_metric="valid_rmse",
        default_mode="min",
    ),
    "elasticnet": TuningSpec(
        model_name="elasticnet",
        default_param_grid={
            "alpha": [0.01, 0.1, 1.0],
            "l1_ratio": [0.2, 0.5, 0.8],
        },
        default_metric="valid_rmse",
        default_mode="min",
    ),
    "random_forest": TuningSpec(
        model_name="random_forest",
        default_param_grid={
            "n_estimators": [100, 300],
            "max_features": ["sqrt", 0.5],
            "min_samples_leaf": [1, 3],
        },
        default_metric="valid_rmse",
        default_mode="min",
    ),
    "mlp": TuningSpec(
        model_name="mlp",
        default_param_grid={
            "hidden_dims": [[256, 128], [512, 256]],
            "dropout": [0.1, 0.2],
            "lr": [0.001, 0.0005],
        },
        default_metric="valid_rmse",
        default_mode="min",
    ),
    "gxe_cross_attention": TuningSpec(
        model_name="gxe_cross_attention",
        default_param_grid={
            "embed_dim": [64, 128],
            "dropout": [0.1, 0.2],
            "lr": [0.001, 0.0005],
        },
        default_metric="valid_masked_rmse",
        default_mode="min",
    ),
    "rrblup": TuningSpec(
        model_name="rrblup",
        default_param_grid={},
        default_metric="valid_rmse",
        default_mode="min",
    ),
    "gblup": TuningSpec(
        model_name="gblup",
        default_param_grid={"jitter": [1e-8]},
        default_metric="valid_rmse",
        default_mode="min",
    ),
}

SUPPORTED_TUNING_MODELS = frozenset(TUNING_SPECS)


def get_tuning_spec(model_name: str) -> TuningSpec:
    try:
        return copy.deepcopy(TUNING_SPECS[model_name])
    except KeyError as exc:
        raise ValueError(f"No tuning spec registered for model: {model_name}") from exc


def resolve_param_grid(model_name: str, tuning_config: dict) -> tuple[dict, str]:
    custom_grid = tuning_config.get("param_grid")
    if custom_grid:
        return copy.deepcopy(custom_grid), "custom"
    return copy.deepcopy(get_tuning_spec(model_name).default_param_grid), "default"


def resolve_selection_metric(model_name: str, tuning_config: dict) -> tuple[str, str]:
    spec = get_tuning_spec(model_name)
    metric = str(tuning_config.get("metric", spec.default_metric))
    mode = str(tuning_config.get("mode", spec.default_mode))
    if mode not in {"min", "max"}:
        raise ValueError(f"tuning.mode must be one of ['min', 'max'], got {mode!r}")
    return metric, mode

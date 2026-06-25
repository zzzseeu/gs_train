import pytest

from biotrainkit.tuning_contracts import (
    SUPPORTED_TUNING_MODELS,
    get_tuning_spec,
    resolve_param_grid,
    resolve_selection_metric,
)


@pytest.mark.parametrize(
    ("model_name", "metric", "mode"),
    [
        ("lightgbm", "valid_rmse", "min"),
        ("lightgbm_binary", "valid_f1", "max"),
        ("lightgbm_multiclass", "valid_f1_macro", "max"),
        ("ridge", "valid_rmse", "min"),
        ("elasticnet", "valid_rmse", "min"),
        ("random_forest", "valid_rmse", "min"),
        ("mlp", "valid_rmse", "min"),
        ("gxe_cross_attention", "valid_masked_rmse", "min"),
        ("rrblup", "valid_rmse", "min"),
        ("gblup", "valid_rmse", "min"),
    ],
)
def test_supported_models_have_tuning_specs(model_name: str, metric: str, mode: str) -> None:
    assert model_name in SUPPORTED_TUNING_MODELS

    spec = get_tuning_spec(model_name)

    assert spec.model_name == model_name
    assert spec.supported is True
    assert spec.requires_valid is True
    assert spec.default_metric == metric
    assert spec.default_mode == mode


def test_resolve_param_grid_uses_custom_grid_without_merging_defaults() -> None:
    grid, source = resolve_param_grid(
        "ridge",
        {
            "param_grid": {
                "alpha": [5.0],
                "fit_intercept": [True, False],
            }
        },
    )

    assert source == "custom"
    assert grid == {"alpha": [5.0], "fit_intercept": [True, False]}


def test_resolve_param_grid_uses_default_when_custom_grid_missing() -> None:
    grid, source = resolve_param_grid("ridge", {})

    assert source == "default"
    assert grid == {"alpha": [0.1, 1.0, 10.0]}


def test_resolve_param_grid_uses_default_when_custom_grid_empty() -> None:
    grid, source = resolve_param_grid("ridge", {"param_grid": {}})

    assert source == "default"
    assert grid == {"alpha": [0.1, 1.0, 10.0]}


def test_resolve_param_grid_returns_deep_copy_of_default_grid() -> None:
    grid, _ = resolve_param_grid("ridge", {})
    grid["alpha"].append(999.0)

    repeated, _ = resolve_param_grid("ridge", {})
    assert repeated == {"alpha": [0.1, 1.0, 10.0]}


def test_resolve_param_grid_returns_deep_copy_of_custom_grid() -> None:
    custom = {"param_grid": {"alpha": [1.0]}}
    grid, _ = resolve_param_grid("ridge", custom)
    grid["alpha"].append(2.0)

    assert custom == {"param_grid": {"alpha": [1.0]}}


def test_get_tuning_spec_returns_independent_copy() -> None:
    spec = get_tuning_spec("ridge")
    spec.default_param_grid["alpha"].append(999.0)

    repeated = get_tuning_spec("ridge")
    assert repeated.default_param_grid == {"alpha": [0.1, 1.0, 10.0]}


def test_resolve_selection_metric_accepts_user_override() -> None:
    metric, mode = resolve_selection_metric(
        "ridge",
        {
            "metric": "valid_pearson",
            "mode": "max",
        },
    )

    assert metric == "valid_pearson"
    assert mode == "max"


def test_resolve_selection_metric_rejects_invalid_mode() -> None:
    with pytest.raises(ValueError, match="tuning.mode must be one of"):
        resolve_selection_metric("ridge", {"mode": "largest"})


def test_unknown_model_has_clear_error() -> None:
    with pytest.raises(ValueError, match="No tuning spec registered"):
        get_tuning_spec("unknown_model")

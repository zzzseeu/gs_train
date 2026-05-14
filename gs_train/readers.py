from __future__ import annotations

from pathlib import Path
from typing import Any

from gs_train.data import DataBundle, MultitaskGXEDataBundle, load_data_bundle

LEGACY_FEATURE_LABEL = "legacy_feature_label"
SUPPORTED_DATA_FORMATS = {LEGACY_FEATURE_LABEL}


def infer_data_format(data_config: dict[str, Any]) -> str:
    explicit = data_config.get("format")
    if explicit:
        return str(explicit)

    legacy_keys = {"train_features", "test_features", "labels"}
    if legacy_keys.issubset(data_config):
        return LEGACY_FEATURE_LABEL

    raise ValueError(
        "Unable to infer data format. Set data.format explicitly. "
        f"Supported formats: {sorted(SUPPORTED_DATA_FORMATS)}"
    )


def _require_keys(data_config: dict[str, Any], keys: set[str], data_format: str) -> None:
    missing = sorted(key for key in keys if key not in data_config)
    if missing:
        raise ValueError(f"Missing required data keys for {data_format}: {missing}")


def read_data_bundle(data_config: dict[str, Any]) -> DataBundle | MultitaskGXEDataBundle:
    data_format = infer_data_format(data_config)
    if data_format == LEGACY_FEATURE_LABEL:
        _require_keys(data_config, {"train_features", "test_features", "labels"}, data_format)
        return load_data_bundle(
            train_feature_path=Path(data_config["train_features"]),
            test_feature_path=Path(data_config["test_features"]),
            label_path=Path(data_config["labels"]),
        )

    raise ValueError(
        f"Unsupported data format: {data_format}. "
        f"Supported formats: {sorted(SUPPORTED_DATA_FORMATS)}"
    )

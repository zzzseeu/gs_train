from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from gs_train.data import (
    DataBundle,
    MultitaskGXEDataBundle,
    build_dataset_from_frames,
    load_data_bundle,
    read_table,
    validate_feature_table,
    validate_label_table,
)

LEGACY_FEATURE_LABEL = "legacy_feature_label"
SINGLE_TASK_FEATURE_LABEL = "single_task_feature_label"
SUPPORTED_DATA_FORMATS = {LEGACY_FEATURE_LABEL, SINGLE_TASK_FEATURE_LABEL}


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


def _as_string_list(value: Any, default: list[str]) -> list[str]:
    if value is None:
        return default
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return [str(item) for item in value]


def _validate_split_table(df: pd.DataFrame, path: str | Path) -> pd.DataFrame:
    required = {"sample", "fold", "split"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{path} missing required split columns: {missing}")

    result = df.copy()
    result["sample"] = result["sample"].astype(str)
    result["fold"] = result["fold"].astype(str)
    result["split"] = result["split"].astype(str)
    return result


def _samples_for_fold(
    split_df: pd.DataFrame,
    fold: Any,
    split_names: list[str],
    split_name: str,
) -> set[str]:
    selected = split_df[
        split_df["fold"].eq(str(fold))
        & split_df["split"].isin([str(item) for item in split_names])
    ]
    samples = set(selected["sample"].astype(str))
    if not samples:
        raise ValueError(
            f"No {split_name} samples selected for fold {fold!r} with splits {split_names}"
        )
    return samples


def _read_single_task_feature_label_bundle(data_config: dict[str, Any]) -> DataBundle:
    if {"train_features", "test_features", "labels"}.issubset(data_config):
        return load_data_bundle(
            train_feature_path=Path(data_config["train_features"]),
            test_feature_path=Path(data_config["test_features"]),
            label_path=Path(data_config["labels"]),
        )

    _require_keys(data_config, {"features", "labels", "splits", "fold"}, SINGLE_TASK_FEATURE_LABEL)

    feature_path = Path(data_config["features"])
    label_path = Path(data_config["labels"])
    splits_path = Path(data_config["splits"])

    feature_df = validate_feature_table(read_table(feature_path), feature_path)
    label_df = validate_label_table(read_table(label_path), label_path)
    split_df = _validate_split_table(read_table(splits_path), splits_path)

    fold = data_config["fold"]
    train_split_names = _as_string_list(data_config.get("train_splits"), ["train"])
    test_split_names = _as_string_list(data_config.get("test_splits"), ["test"])
    train_samples = _samples_for_fold(split_df, fold, train_split_names, "train")
    test_samples = _samples_for_fold(split_df, fold, test_split_names, "test")

    train_feature_df = feature_df[feature_df["sample"].astype(str).isin(train_samples)].copy()
    test_feature_df = feature_df[feature_df["sample"].astype(str).isin(test_samples)].copy()

    train = build_dataset_from_frames(
        feature_df=train_feature_df,
        label_df=label_df,
        feature_path=feature_path,
        label_path=label_path,
        split_name=f"fold_{fold}_train",
    )
    test = build_dataset_from_frames(
        feature_df=test_feature_df,
        label_df=label_df,
        feature_path=feature_path,
        label_path=label_path,
        split_name=f"fold_{fold}_test",
    )

    if train.feature_names != test.feature_names:
        raise ValueError("Train and test feature columns are not identical after merging.")

    return DataBundle(train=train, test=test)


def read_data_bundle(data_config: dict[str, Any]) -> DataBundle | MultitaskGXEDataBundle:
    data_format = infer_data_format(data_config)
    if data_format == LEGACY_FEATURE_LABEL:
        _require_keys(data_config, {"train_features", "test_features", "labels"}, data_format)
        return load_data_bundle(
            train_feature_path=Path(data_config["train_features"]),
            test_feature_path=Path(data_config["test_features"]),
            label_path=Path(data_config["labels"]),
        )
    if data_format == SINGLE_TASK_FEATURE_LABEL:
        return _read_single_task_feature_label_bundle(data_config)

    raise ValueError(
        f"Unsupported data format: {data_format}. "
        f"Supported formats: {sorted(SUPPORTED_DATA_FORMATS)}"
    )

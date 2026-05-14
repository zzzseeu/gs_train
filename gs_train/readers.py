from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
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


def _normalize_fold_key(value: Any) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text.endswith(".0"):
        try:
            return str(int(float(text)))
        except ValueError:
            return text
    return text


def _validate_split_table(df: pd.DataFrame, path: str | Path) -> pd.DataFrame:
    required = {"sample", "fold", "split"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{path} missing required split columns: {missing}")

    result = df.copy()
    result["sample"] = result["sample"].astype(str)
    result["fold"] = result["fold"].map(_normalize_fold_key)
    result["split"] = result["split"].astype(str)
    return result


def _validate_cv_fold_table(df: pd.DataFrame, path: str | Path) -> pd.DataFrame:
    required = {"sample", "cv_fold"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{path} missing required cv fold columns: {missing}")

    result = df.copy()
    result["sample"] = result["sample"].astype(str)
    result["cv_fold"] = result["cv_fold"].map(_normalize_fold_key)
    if "split_group" not in result.columns:
        result["split_group"] = "internal_cv"
    result["split_group"] = result["split_group"].astype(str)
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


def _samples_for_cv_fold_assignment(
    split_df: pd.DataFrame,
    heldout_cv_fold: Any,
    validation_config: dict[str, Any],
) -> tuple[set[str], set[str] | None, set[str]]:
    internal = split_df[split_df["split_group"].eq("internal_cv")].copy()
    heldout_fold = _normalize_fold_key(heldout_cv_fold)
    test_samples = set(internal.loc[internal["cv_fold"].eq(heldout_fold), "sample"].astype(str))
    if not test_samples:
        raise ValueError(f"No test samples selected for heldout_cv_fold {heldout_cv_fold!r}")

    train_valid = internal.loc[~internal["cv_fold"].eq(heldout_fold)].copy()
    if train_valid.empty:
        raise ValueError(f"No train samples selected after holding out cv fold {heldout_cv_fold!r}")

    validation_method = str(validation_config.get("method", "none"))
    valid_samples: set[str] | None = None
    if validation_method == "none":
        train_samples = set(train_valid["sample"].astype(str))
    elif validation_method == "cv_fold":
        if "cv_fold" not in validation_config:
            raise ValueError("validation.method='cv_fold' requires validation.cv_fold")
        valid_fold = _normalize_fold_key(validation_config["cv_fold"])
        if valid_fold == heldout_fold:
            raise ValueError("validation.cv_fold cannot be the same as heldout_cv_fold")
        valid_samples = set(train_valid.loc[train_valid["cv_fold"].eq(valid_fold), "sample"].astype(str))
        if not valid_samples:
            raise ValueError(f"No valid samples selected for validation cv_fold {valid_fold!r}")
        train_samples = set(train_valid.loc[~train_valid["cv_fold"].eq(valid_fold), "sample"].astype(str))
    elif validation_method == "random":
        fraction = float(validation_config.get("fraction", 0.2))
        if fraction <= 0.0 or fraction >= 1.0:
            raise ValueError("validation.fraction must be greater than 0 and less than 1")
        pool = sorted(train_valid["sample"].astype(str).tolist())
        if len(pool) < 2:
            raise ValueError("Random validation requires at least 2 train_valid samples")
        valid_count = max(1, int(round(len(pool) * fraction)))
        valid_count = min(valid_count, len(pool) - 1)
        seed = int(validation_config.get("seed", 42))
        rng = np.random.default_rng(seed)
        valid_indices = set(rng.choice(len(pool), size=valid_count, replace=False).tolist())
        valid_samples = {sample for idx, sample in enumerate(pool) if idx in valid_indices}
        train_samples = {sample for idx, sample in enumerate(pool) if idx not in valid_indices}
    else:
        raise ValueError(f"Unsupported validation method: {validation_method}")

    if not train_samples:
        raise ValueError(f"No train samples selected after holding out cv fold {heldout_cv_fold!r}")
    return train_samples, valid_samples, test_samples


def _build_dataset_for_samples(
    feature_df: pd.DataFrame,
    label_df: pd.DataFrame,
    samples: set[str],
    feature_path: str | Path,
    label_path: str | Path,
    split_name: str,
):
    split_feature_df = feature_df[feature_df["sample"].astype(str).isin(samples)].copy()
    return build_dataset_from_frames(
        feature_df=split_feature_df,
        label_df=label_df,
        feature_path=feature_path,
        label_path=label_path,
        split_name=split_name,
    )


def _read_single_task_feature_label_bundle(data_config: dict[str, Any]) -> DataBundle:
    if {"train_features", "test_features", "labels"}.issubset(data_config):
        return load_data_bundle(
            train_feature_path=Path(data_config["train_features"]),
            test_feature_path=Path(data_config["test_features"]),
            label_path=Path(data_config["labels"]),
        )

    _require_keys(data_config, {"features", "labels", "splits"}, SINGLE_TASK_FEATURE_LABEL)

    feature_path = Path(data_config["features"])
    label_path = Path(data_config["labels"])
    splits_path = Path(data_config["splits"])

    feature_df = validate_feature_table(read_table(feature_path), feature_path)
    label_df = validate_label_table(read_table(label_path), label_path)

    if "heldout_cv_fold" in data_config:
        split_df = _validate_cv_fold_table(read_table(splits_path), splits_path)
        train_samples, valid_samples, test_samples = _samples_for_cv_fold_assignment(
            split_df=split_df,
            heldout_cv_fold=data_config["heldout_cv_fold"],
            validation_config=dict(data_config.get("validation", {})),
        )
        train = _build_dataset_for_samples(
            feature_df=feature_df,
            label_df=label_df,
            samples=train_samples,
            feature_path=feature_path,
            label_path=label_path,
            split_name=f"heldout_cv_fold_{data_config['heldout_cv_fold']}_train",
        )
        valid = (
            _build_dataset_for_samples(
                feature_df=feature_df,
                label_df=label_df,
                samples=valid_samples,
                feature_path=feature_path,
                label_path=label_path,
                split_name=f"heldout_cv_fold_{data_config['heldout_cv_fold']}_valid",
            )
            if valid_samples is not None
            else None
        )
        test = _build_dataset_for_samples(
            feature_df=feature_df,
            label_df=label_df,
            samples=test_samples,
            feature_path=feature_path,
            label_path=label_path,
            split_name=f"heldout_cv_fold_{data_config['heldout_cv_fold']}_test",
        )
        if train.feature_names != test.feature_names:
            raise ValueError("Train and test feature columns are not identical after merging.")
        if valid is not None and train.feature_names != valid.feature_names:
            raise ValueError("Train and valid feature columns are not identical after merging.")
        return DataBundle(train=train, valid=valid, test=test)

    _require_keys(data_config, {"fold"}, SINGLE_TASK_FEATURE_LABEL)
    split_df = _validate_split_table(read_table(splits_path), splits_path)

    fold = data_config["fold"]
    train_split_names = _as_string_list(data_config.get("train_splits"), ["train"])
    test_split_names = _as_string_list(data_config.get("test_splits"), ["test"])
    train_samples = _samples_for_fold(split_df, fold, train_split_names, "train")
    test_samples = _samples_for_fold(split_df, fold, test_split_names, "test")

    train = _build_dataset_for_samples(
        feature_df=feature_df,
        label_df=label_df,
        samples=train_samples,
        feature_path=feature_path,
        label_path=label_path,
        split_name=f"fold_{fold}_train",
    )
    test = _build_dataset_for_samples(
        feature_df=feature_df,
        label_df=label_df,
        samples=test_samples,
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

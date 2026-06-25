from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from biotrainkit.data import (
    DataBundle,
    MultitaskGXEDataBundle,
    MultitaskGXEDataset,
    build_dataset_from_frames,
    read_table,
    validate_feature_table,
    validate_label_table,
)

SINGLE_TASK_FEATURE_LABEL = "single_task_feature_label"
MULTITASK_GXE_PREBUILT = "multitask_gxe_prebuilt"
SUPPORTED_DATA_FORMATS = {SINGLE_TASK_FEATURE_LABEL, MULTITASK_GXE_PREBUILT}


def infer_data_format(data_config: dict[str, Any]) -> str:
    explicit = data_config.get("format")
    if explicit:
        return str(explicit)

    single_task_keys = {"features", "labels", "splits"}
    if single_task_keys.issubset(data_config):
        return SINGLE_TASK_FEATURE_LABEL

    multitask_keys = {"genotype_features", "phenotype_table", "splits", "traits", "environment_columns"}
    if multitask_keys.issubset(data_config):
        return MULTITASK_GXE_PREBUILT

    raise ValueError(
        "Unable to infer data format. Set data.format explicitly. "
        f"Supported formats: {sorted(SUPPORTED_DATA_FORMATS)}"
    )


def _require_keys(data_config: dict[str, Any], keys: set[str], data_format: str) -> None:
    missing = sorted(key for key in keys if key not in data_config)
    if missing:
        raise ValueError(f"Missing required data keys for {data_format}: {missing}")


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


def _validate_multitask_phenotype_table(
    df: pd.DataFrame,
    path: str | Path,
    traits: list[str],
    environment_columns: list[str],
    mask_prefix: str,
) -> pd.DataFrame:
    required = {"sample", *environment_columns, *traits, *[f"{mask_prefix}{trait}" for trait in traits]}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{path} missing required multitask phenotype columns: {missing}")

    result = df.copy()
    result["sample"] = result["sample"].astype(str)
    if "environment_signature" not in result.columns:
        result["environment_signature"] = result[environment_columns].astype(str).agg("|".join, axis=1)
    else:
        result["environment_signature"] = result["environment_signature"].astype(str)
    for column in [*environment_columns, *traits, *[f"{mask_prefix}{trait}" for trait in traits]]:
        result[column] = pd.to_numeric(result[column], errors="coerce").fillna(0.0)
    mask_cols = [f"{mask_prefix}{trait}" for trait in traits]
    result = result.loc[result[mask_cols].sum(axis=1) > 0].copy()
    if result.empty:
        raise ValueError(f"{path} has no multitask rows with at least one observed trait mask")
    return result


def _build_multitask_dataset_for_samples(
    genotype_df: pd.DataFrame,
    phenotype_df: pd.DataFrame,
    samples: set[str],
    genotype_path: str | Path,
    phenotype_path: str | Path,
    split_name: str,
    traits: list[str],
    environment_columns: list[str],
    mask_prefix: str,
) -> MultitaskGXEDataset:
    split_genotype_df = genotype_df[genotype_df["sample"].astype(str).isin(samples)].copy()
    split_phenotype_df = phenotype_df[phenotype_df["sample"].astype(str).isin(samples)].copy()
    genotype_samples = set(split_genotype_df["sample"].astype(str))
    phenotype_samples = set(split_phenotype_df["sample"].astype(str))
    shared_samples = genotype_samples & phenotype_samples
    if not shared_samples:
        raise ValueError(
            f"No matched samples found for {split_name} between genotype file {genotype_path} and phenotype file {phenotype_path}"
        )

    split_genotype_df = split_genotype_df[split_genotype_df["sample"].astype(str).isin(shared_samples)].copy()
    split_phenotype_df = split_phenotype_df[split_phenotype_df["sample"].astype(str).isin(shared_samples)].copy()
    merged = split_phenotype_df.merge(split_genotype_df, on="sample", how="inner", validate="many_to_one")
    if merged.empty:
        raise ValueError(
            f"No matched rows found for {split_name} between genotype file {genotype_path} and phenotype file {phenotype_path}"
        )

    genotype_feature_names = [column for column in genotype_df.columns if column != "sample"]
    mask_columns = [f"{mask_prefix}{trait}" for trait in traits]
    merged = merged.sort_values(["sample", "environment_signature"]).reset_index(drop=True)
    frame = merged[["sample", *environment_columns, *traits, *mask_columns]].copy()
    frame = frame.rename(columns={f"{mask_prefix}{trait}": f"mask_{trait}" for trait in traits})
    return MultitaskGXEDataset(
        samples=merged["sample"].to_numpy(dtype=str),
        genotype_feature_names=genotype_feature_names,
        environment_feature_names=environment_columns,
        traits=traits,
        genotype_X=merged[genotype_feature_names].to_numpy(dtype=np.float32),
        environment_X=merged[environment_columns].to_numpy(dtype=np.float32),
        y=merged[traits].to_numpy(dtype=np.float32),
        mask=merged[mask_columns].to_numpy(dtype=np.float32),
        frame=frame,
        original_genotype_sample_count=len(samples),
        matched_genotype_sample_count=len(shared_samples),
        filtered_genotype_sample_count=len(samples) - len(shared_samples),
    )


def _read_single_task_feature_label_bundle(data_config: dict[str, Any]) -> DataBundle:
    _require_keys(data_config, {"features", "labels", "splits", "heldout_cv_fold"}, SINGLE_TASK_FEATURE_LABEL)

    feature_path = Path(data_config["features"])
    label_path = Path(data_config["labels"])
    splits_path = Path(data_config["splits"])

    feature_df = validate_feature_table(read_table(feature_path), feature_path)
    label_df = validate_label_table(read_table(label_path), label_path)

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


def _read_multitask_gxe_prebuilt_bundle(data_config: dict[str, Any]) -> MultitaskGXEDataBundle:
    _require_keys(
        data_config,
        {"genotype_features", "phenotype_table", "splits", "heldout_cv_fold", "traits", "environment_columns"},
        MULTITASK_GXE_PREBUILT,
    )

    genotype_path = Path(data_config["genotype_features"])
    phenotype_path = Path(data_config["phenotype_table"])
    splits_path = Path(data_config["splits"])
    traits = [str(trait) for trait in data_config["traits"]]
    environment_columns = [str(column) for column in data_config["environment_columns"]]
    mask_prefix = str(data_config.get("mask_prefix", "mask_"))

    genotype_df = validate_feature_table(read_table(genotype_path), genotype_path)
    phenotype_df = _validate_multitask_phenotype_table(
        read_table(phenotype_path),
        phenotype_path,
        traits=traits,
        environment_columns=environment_columns,
        mask_prefix=mask_prefix,
    )
    split_df = _validate_cv_fold_table(read_table(splits_path), splits_path)
    train_samples, valid_samples, test_samples = _samples_for_cv_fold_assignment(
        split_df=split_df,
        heldout_cv_fold=data_config["heldout_cv_fold"],
        validation_config=dict(data_config.get("validation", {})),
    )

    train = _build_multitask_dataset_for_samples(
        genotype_df=genotype_df,
        phenotype_df=phenotype_df,
        samples=train_samples,
        genotype_path=genotype_path,
        phenotype_path=phenotype_path,
        split_name=f"heldout_cv_fold_{data_config['heldout_cv_fold']}_train",
        traits=traits,
        environment_columns=environment_columns,
        mask_prefix=mask_prefix,
    )
    valid = (
        _build_multitask_dataset_for_samples(
            genotype_df=genotype_df,
            phenotype_df=phenotype_df,
            samples=valid_samples,
            genotype_path=genotype_path,
            phenotype_path=phenotype_path,
            split_name=f"heldout_cv_fold_{data_config['heldout_cv_fold']}_valid",
            traits=traits,
            environment_columns=environment_columns,
            mask_prefix=mask_prefix,
        )
        if valid_samples is not None
        else None
    )
    test = _build_multitask_dataset_for_samples(
        genotype_df=genotype_df,
        phenotype_df=phenotype_df,
        samples=test_samples,
        genotype_path=genotype_path,
        phenotype_path=phenotype_path,
        split_name=f"heldout_cv_fold_{data_config['heldout_cv_fold']}_test",
        traits=traits,
        environment_columns=environment_columns,
        mask_prefix=mask_prefix,
    )
    return MultitaskGXEDataBundle(train=train, valid=valid, test=test)


def read_data_bundle(data_config: dict[str, Any]) -> DataBundle | MultitaskGXEDataBundle:
    data_format = infer_data_format(data_config)
    if data_format == SINGLE_TASK_FEATURE_LABEL:
        return _read_single_task_feature_label_bundle(data_config)
    if data_format == MULTITASK_GXE_PREBUILT:
        return _read_multitask_gxe_prebuilt_bundle(data_config)

    raise ValueError(
        f"Unsupported data format: {data_format}. "
        f"Supported formats: {sorted(SUPPORTED_DATA_FORMATS)}"
    )

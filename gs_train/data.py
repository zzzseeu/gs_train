from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


LOCATION_COLUMN_KEYWORDS = (
    "location",
    "loc",
    "site",
    "station",
    "region",
    "city",
    "county",
    "province",
    "state",
    "country",
    "lat",
    "latitude",
    "lon",
    "lng",
    "long",
    "longitude",
    "经度",
    "纬度",
    "地点",
)


@dataclass
class TabularDataset:
    samples: np.ndarray
    feature_names: list[str]
    X: np.ndarray
    y: np.ndarray
    frame: pd.DataFrame
    original_feature_sample_count: int
    matched_feature_sample_count: int
    filtered_feature_sample_count: int


@dataclass
class DataBundle:
    train: TabularDataset
    test: TabularDataset
    valid: TabularDataset | None = None


@dataclass
class MultitaskGXEDataset:
    samples: np.ndarray
    genotype_feature_names: list[str]
    environment_feature_names: list[str]
    traits: list[str]
    genotype_X: np.ndarray
    environment_X: np.ndarray
    y: np.ndarray
    mask: np.ndarray
    frame: pd.DataFrame
    original_genotype_sample_count: int
    matched_genotype_sample_count: int
    filtered_genotype_sample_count: int


@dataclass
class MultitaskGXEDataBundle:
    train: MultitaskGXEDataset
    test: MultitaskGXEDataset
    valid: MultitaskGXEDataset | None = None


def combine_train_valid(data: DataBundle) -> DataBundle:
    if data.valid is None:
        raise ValueError("combine_train_valid requires data.valid to be present.")
    if data.train.feature_names != data.valid.feature_names:
        raise ValueError("Train and valid feature columns are not identical.")

    train = data.train
    valid = data.valid
    merged = TabularDataset(
        samples=np.concatenate([train.samples, valid.samples]).astype(str),
        feature_names=list(train.feature_names),
        X=np.concatenate([train.X, valid.X], axis=0).astype(np.float32),
        y=np.concatenate([train.y, valid.y], axis=0).astype(np.float32),
        frame=pd.concat([train.frame, valid.frame], ignore_index=True),
        original_feature_sample_count=int(train.original_feature_sample_count + valid.original_feature_sample_count),
        matched_feature_sample_count=int(train.matched_feature_sample_count + valid.matched_feature_sample_count),
        filtered_feature_sample_count=int(train.filtered_feature_sample_count + valid.filtered_feature_sample_count),
    )
    return DataBundle(train=merged, valid=None, test=data.test)


def combine_multitask_train_valid(data: MultitaskGXEDataBundle) -> MultitaskGXEDataBundle:
    if data.valid is None:
        raise ValueError("combine_multitask_train_valid requires data.valid to be present.")
    train = data.train
    valid = data.valid
    if train.genotype_feature_names != valid.genotype_feature_names:
        raise ValueError("Train and valid genotype feature columns are not identical.")
    if train.environment_feature_names != valid.environment_feature_names:
        raise ValueError("Train and valid environment feature columns are not identical.")
    if train.traits != valid.traits:
        raise ValueError("Train and valid trait names are not identical.")

    merged = MultitaskGXEDataset(
        samples=np.concatenate([train.samples, valid.samples]).astype(str),
        genotype_feature_names=list(train.genotype_feature_names),
        environment_feature_names=list(train.environment_feature_names),
        traits=list(train.traits),
        genotype_X=np.concatenate([train.genotype_X, valid.genotype_X], axis=0).astype(np.float32),
        environment_X=np.concatenate([train.environment_X, valid.environment_X], axis=0).astype(np.float32),
        y=np.concatenate([train.y, valid.y], axis=0).astype(np.float32),
        mask=np.concatenate([train.mask, valid.mask], axis=0).astype(np.float32),
        frame=pd.concat([train.frame, valid.frame], ignore_index=True),
        original_genotype_sample_count=int(train.original_genotype_sample_count + valid.original_genotype_sample_count),
        matched_genotype_sample_count=int(train.matched_genotype_sample_count + valid.matched_genotype_sample_count),
        filtered_genotype_sample_count=int(train.filtered_genotype_sample_count + valid.filtered_genotype_sample_count),
    )
    return MultitaskGXEDataBundle(train=merged, valid=None, test=data.test)


def build_prediction_frame(dataset: TabularDataset, y_pred: np.ndarray) -> pd.DataFrame:
    frame = dataset.frame.copy()
    context_cols = [col for col in frame.columns if col not in {"sample", "value"}]
    location_cols = [
        col for col in context_cols if any(keyword in col.lower() for keyword in LOCATION_COLUMN_KEYWORDS)
    ]
    export_cols = location_cols or context_cols

    predictions = frame[["sample", *export_cols]].copy()
    predictions = predictions.rename(columns={"value": "observed"})
    predictions["observed"] = dataset.y
    predictions["predicted"] = np.asarray(y_pred, dtype=np.float32)
    return predictions


def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)

    raise ValueError(f"Unsupported file format: {path}. Only csv/parquet are supported.")


def _ensure_required_layout(df: pd.DataFrame, required: list[str], path: str | Path) -> None:
    if len(df.columns) < len(required):
        raise ValueError(
            f"{path} has {len(df.columns)} columns, but requires at least {len(required)}: {required}"
        )

    actual = list(df.columns[: len(required)])
    if actual != required:
        raise ValueError(
            f"{path} schema mismatch. Expected first columns {required}, got {actual}"
        )


def _check_no_duplicate_samples(df: pd.DataFrame, path: str | Path) -> None:
    duplicated = df["sample"].astype(str).duplicated()
    if duplicated.any():
        dup_ids = df.loc[duplicated, "sample"].astype(str).unique()[:10].tolist()
        raise ValueError(f"{path} contains duplicated sample ids: {dup_ids}")


def _coerce_feature_frame(df: pd.DataFrame, feature_cols: list[str], path: str | Path) -> pd.DataFrame:
    result = df.copy()
    result["sample"] = result["sample"].astype(str)
    for col in feature_cols:
        result[col] = pd.to_numeric(result[col], errors="coerce")

    if result[feature_cols].isna().all(axis=None):
        raise ValueError(f"{path} does not contain valid numeric features.")

    result[feature_cols] = result[feature_cols].fillna(0.0)
    return result


def validate_feature_table(df: pd.DataFrame, path: str | Path) -> pd.DataFrame:
    _ensure_required_layout(df, ["sample"], path)
    _check_no_duplicate_samples(df, path)

    feature_cols = [col for col in df.columns if col != "sample"]
    if not feature_cols:
        raise ValueError(f"{path} must contain at least one feature column after 'sample'.")

    return _coerce_feature_frame(df, feature_cols, path)


def validate_label_table(df: pd.DataFrame, path: str | Path) -> pd.DataFrame:
    _ensure_required_layout(df, ["sample", "value"], path)

    result = df.copy()
    result["sample"] = result["sample"].astype(str)
    result["value"] = pd.to_numeric(result["value"], errors="coerce")
    if result["value"].isna().any():
        bad = result.loc[result["value"].isna(), "sample"].astype(str).head(10).tolist()
        raise ValueError(f"{path} has non-numeric label values for samples: {bad}")

    extra_feature_cols = [col for col in result.columns if col not in {"sample", "value"}]
    if extra_feature_cols:
        result = _coerce_feature_frame(result, extra_feature_cols, path)

    return result


def _build_dataset_from_frames(
    feature_df: pd.DataFrame,
    label_df: pd.DataFrame,
    feature_path: str | Path,
    label_path: str | Path,
    split_name: str,
) -> TabularDataset:
    feature_df = feature_df.copy()
    label_df = label_df.copy()

    label_feature_cols = [col for col in label_df.columns if col not in {"sample", "value"}]
    base_feature_cols = [col for col in feature_df.columns if col != "sample"]
    overlap = sorted(set(base_feature_cols) & set(label_feature_cols))
    if overlap:
        raise ValueError(
            f"Feature columns overlap between {feature_path} and {label_path}: {overlap[:10]}"
        )

    feature_samples = set(feature_df["sample"].astype(str))
    label_samples = set(label_df["sample"].astype(str))
    shared_samples = feature_samples & label_samples

    if not shared_samples:
        raise ValueError(
            f"No matched samples found for {split_name} between feature file {feature_path} and label file {label_path}"
        )

    split_feature_df = feature_df[feature_df["sample"].astype(str).isin(shared_samples)].copy()
    split_label_df = label_df[label_df["sample"].astype(str).isin(shared_samples)].copy()

    merged = split_label_df.merge(split_feature_df, on="sample", how="inner", validate="many_to_one")
    if merged.empty:
        raise ValueError(
            f"No matched samples found for {split_name} between feature file {feature_path} and label file {label_path}"
        )

    feature_cols = [col for col in merged.columns if col not in {"sample", "value"}]
    merged = merged[["sample", "value", *feature_cols]].copy()
    merged[feature_cols] = merged[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)

    return TabularDataset(
        samples=merged["sample"].to_numpy(dtype=str),
        feature_names=feature_cols,
        X=merged[feature_cols].to_numpy(dtype=np.float32),
        y=merged["value"].to_numpy(dtype=np.float32),
        frame=merged,
        original_feature_sample_count=len(feature_samples),
        matched_feature_sample_count=len(shared_samples),
        filtered_feature_sample_count=len(feature_samples) - len(shared_samples),
    )


def build_dataset(feature_path: str | Path, label_path: str | Path, split_name: str = "dataset") -> TabularDataset:
    feature_df = validate_feature_table(read_table(feature_path), feature_path)
    label_df = validate_label_table(read_table(label_path), label_path)
    return _build_dataset_from_frames(
        feature_df=feature_df,
        label_df=label_df,
        feature_path=feature_path,
        label_path=label_path,
        split_name=split_name,
    )


def build_dataset_from_frames(
    feature_df: pd.DataFrame,
    label_df: pd.DataFrame,
    feature_path: str | Path,
    label_path: str | Path,
    split_name: str = "dataset",
) -> TabularDataset:
    return _build_dataset_from_frames(
        feature_df=feature_df,
        label_df=label_df,
        feature_path=feature_path,
        label_path=label_path,
        split_name=split_name,
    )


def load_data_bundle(
    train_feature_path: str | Path,
    test_feature_path: str | Path,
    label_path: str | Path,
) -> DataBundle:
    shared_label_df = validate_label_table(read_table(label_path), label_path)
    train_feature_df = validate_feature_table(read_table(train_feature_path), train_feature_path)
    test_feature_df = validate_feature_table(read_table(test_feature_path), test_feature_path)

    train = _build_dataset_from_frames(
        feature_df=train_feature_df,
        label_df=shared_label_df,
        feature_path=train_feature_path,
        label_path=label_path,
        split_name="train",
    )
    test = _build_dataset_from_frames(
        feature_df=test_feature_df,
        label_df=shared_label_df,
        feature_path=test_feature_path,
        label_path=label_path,
        split_name="test",
    )

    if train.feature_names != test.feature_names:
        raise ValueError("Train and test feature columns are not identical after merging.")

    return DataBundle(train=train, test=test)


def _environment_signature(frame: pd.DataFrame, env_cols: list[str]) -> pd.Series:
    return frame[env_cols].astype(np.int8).astype(str).agg("|".join, axis=1)


def _load_trait_records(path: str | Path, trait: str, env_prefix: str) -> tuple[pd.DataFrame, list[str]]:
    df = read_table(path).copy()
    _ensure_required_layout(df, ["sample", "value"], path)
    df["sample"] = df["sample"].astype(str)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    if df["value"].isna().any():
        bad = df.loc[df["value"].isna(), "sample"].astype(str).head(10).tolist()
        raise ValueError(f"{path} has non-numeric phenotype values for samples: {bad}")

    env_cols = [col for col in df.columns if col.startswith(env_prefix)]
    if not env_cols:
        raise ValueError(f"{path} has no environment columns with prefix {env_prefix!r}")
    for col in env_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    df["trait"] = trait
    return df[["sample", "value", "trait", *env_cols]], env_cols


def _build_multitask_record_frame(
    phenotype_paths: dict[str, str | Path],
    traits: list[str],
    env_prefix: str,
) -> tuple[pd.DataFrame, list[str]]:
    trait_frames: list[pd.DataFrame] = []
    env_union: set[str] = set()
    for trait in traits:
        if trait not in phenotype_paths:
            raise ValueError(f"Missing phenotype path for trait {trait!r}")
        trait_frame, env_cols = _load_trait_records(phenotype_paths[trait], trait, env_prefix)
        trait_frames.append(trait_frame)
        env_union.update(env_cols)

    env_cols = sorted(env_union)
    normalized_frames: list[pd.DataFrame] = []
    for trait_frame in trait_frames:
        normalized = trait_frame.copy()
        for col in env_cols:
            if col not in normalized.columns:
                normalized[col] = 0.0
        normalized[env_cols] = normalized[env_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        normalized[env_cols] = (normalized[env_cols] > 0).astype(np.int8)
        all_zero = normalized[env_cols].sum(axis=1) == 0
        if all_zero.any():
            examples = normalized.loc[all_zero, "sample"].head(10).astype(str).tolist()
            raise ValueError(f"Phenotype records contain all-zero environment rows for samples: {examples}")
        normalized["environment_signature"] = _environment_signature(normalized, env_cols)
        normalized_frames.append(normalized[["sample", "environment_signature", "trait", "value", *env_cols]])

    long_df = pd.concat(normalized_frames, ignore_index=True)
    grouped = (
        long_df.groupby(["sample", "environment_signature", "trait"], as_index=False)["value"]
        .mean()
    )
    env_lookup = long_df[["environment_signature", *env_cols]].drop_duplicates("environment_signature")
    wide = grouped.pivot_table(
        index=["sample", "environment_signature"],
        columns="trait",
        values="value",
        aggfunc="mean",
    ).reset_index()
    wide.columns.name = None
    wide = wide.merge(env_lookup, on="environment_signature", how="left", validate="many_to_one")

    for trait in traits:
        if trait not in wide.columns:
            wide[trait] = np.nan
        wide[f"mask_{trait}"] = wide[trait].notna().astype(np.float32)
        wide[trait] = pd.to_numeric(wide[trait], errors="coerce").fillna(0.0)

    mask_cols = [f"mask_{trait}" for trait in traits]
    wide = wide.loc[wide[mask_cols].sum(axis=1) > 0].copy()
    ordered_cols = ["sample", "environment_signature", *env_cols, *traits, *mask_cols]
    return wide[ordered_cols].sort_values(["sample", "environment_signature"]).reset_index(drop=True), env_cols


def _build_multitask_split_dataset(
    genotype_df: pd.DataFrame,
    records: pd.DataFrame,
    genotype_path: str | Path,
    split_name: str,
    genotype_feature_names: list[str],
    environment_feature_names: list[str],
    traits: list[str],
) -> MultitaskGXEDataset:
    genotype_samples = set(genotype_df["sample"].astype(str))
    record_samples = set(records["sample"].astype(str))
    shared_samples = genotype_samples & record_samples
    if not shared_samples:
        raise ValueError(
            f"No matched samples found for {split_name} between genotype file {genotype_path} and multitask phenotypes"
        )

    split_records = records.loc[records["sample"].astype(str).isin(shared_samples)].copy()
    merged = split_records.merge(genotype_df, on="sample", how="inner", validate="many_to_one")
    if merged.empty:
        raise ValueError(
            f"No matched records found for {split_name} between genotype file {genotype_path} and multitask phenotypes"
        )

    export_cols = [
        "sample",
        *environment_feature_names,
        *traits,
        *[f"mask_{trait}" for trait in traits],
    ]
    merged = merged.sort_values(["sample", "environment_signature"]).reset_index(drop=True)
    return MultitaskGXEDataset(
        samples=merged["sample"].to_numpy(dtype=str),
        genotype_feature_names=genotype_feature_names,
        environment_feature_names=environment_feature_names,
        traits=traits,
        genotype_X=merged[genotype_feature_names].to_numpy(dtype=np.float32),
        environment_X=merged[environment_feature_names].to_numpy(dtype=np.float32),
        y=merged[traits].to_numpy(dtype=np.float32),
        mask=merged[[f"mask_{trait}" for trait in traits]].to_numpy(dtype=np.float32),
        frame=merged[export_cols].copy(),
        original_genotype_sample_count=len(genotype_samples),
        matched_genotype_sample_count=len(shared_samples),
        filtered_genotype_sample_count=len(genotype_samples) - len(shared_samples),
    )


def load_multitask_gxe_data_bundle(data_config: dict) -> MultitaskGXEDataBundle:
    genotype_paths = data_config["genotype_features"]
    train_genotype_path = genotype_paths["train"]
    test_genotype_path = genotype_paths["test"]
    train_genotype_df = validate_feature_table(read_table(train_genotype_path), train_genotype_path)
    test_genotype_df = validate_feature_table(read_table(test_genotype_path), test_genotype_path)

    genotype_feature_names = [col for col in train_genotype_df.columns if col != "sample"]
    test_feature_names = [col for col in test_genotype_df.columns if col != "sample"]
    if genotype_feature_names != test_feature_names:
        raise ValueError("Train and test genotype feature columns are not identical.")

    traits = list(data_config["traits"])
    env_config = dict(data_config.get("environment", {}))
    if env_config.get("encoding", "one_hot_columns") != "one_hot_columns":
        raise ValueError("Only one_hot_columns environment encoding is supported.")
    env_prefix = str(env_config.get("column_prefix", "loc_"))
    records, environment_feature_names = _build_multitask_record_frame(
        phenotype_paths=dict(data_config["phenotypes"]),
        traits=traits,
        env_prefix=env_prefix,
    )

    train = _build_multitask_split_dataset(
        genotype_df=train_genotype_df,
        records=records,
        genotype_path=train_genotype_path,
        split_name="train",
        genotype_feature_names=genotype_feature_names,
        environment_feature_names=environment_feature_names,
        traits=traits,
    )
    test = _build_multitask_split_dataset(
        genotype_df=test_genotype_df,
        records=records,
        genotype_path=test_genotype_path,
        split_name="test",
        genotype_feature_names=genotype_feature_names,
        environment_feature_names=environment_feature_names,
        traits=traits,
    )
    return MultitaskGXEDataBundle(train=train, test=test)

from pathlib import Path

import pandas as pd

from biotrainkit.readers import infer_data_format, read_data_bundle


def write_csv(path: Path, rows: list[dict]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def test_infer_data_format_defaults_to_single_task_feature_label() -> None:
    config = {
        "features": "features.csv",
        "labels": "labels.csv",
        "splits": "sample_splits.csv",
    }

    assert infer_data_format(config) == "single_task_feature_label"


def test_infer_data_format_defaults_to_multitask_gxe_prebuilt() -> None:
    config = {
        "genotype_features": "genotype.csv",
        "phenotype_table": "multitask.csv",
        "splits": "sample_splits.csv",
        "traits": ["ETN", "SPY"],
        "environment_columns": ["loc_A", "loc_B"],
    }

    assert infer_data_format(config) == "multitask_gxe_prebuilt"


def test_read_data_bundle_rejects_unknown_format() -> None:
    try:
        read_data_bundle({"format": "unknown"})
    except ValueError as exc:
        assert "Unsupported data format" in str(exc)
    else:
        raise AssertionError("Expected unsupported format to raise ValueError")


def test_read_data_bundle_multitask_gxe_prebuilt_uses_cv_fold_assignment(tmp_path: Path) -> None:
    genotype = tmp_path / "genotype.csv"
    phenotypes = tmp_path / "multitask.csv"
    splits = tmp_path / "sample_folds.csv"

    write_csv(
        genotype,
        [
            {"sample": "s1", "snp1": 0.0, "snp2": 1.0},
            {"sample": "s2", "snp1": 1.0, "snp2": 1.0},
            {"sample": "s3", "snp1": 2.0, "snp2": 0.0},
            {"sample": "s4", "snp1": 1.0, "snp2": 2.0},
            {"sample": "s5", "snp1": 0.0, "snp2": 2.0},
            {"sample": "s6", "snp1": 2.0, "snp2": 2.0},
        ],
    )
    write_csv(
        phenotypes,
        [
            {"sample": "s1", "environment_signature": "A", "loc_A": 1, "loc_B": 0, "ETN": 1.0, "SPY": 2.0, "mask_ETN": 1, "mask_SPY": 1},
            {"sample": "s2", "environment_signature": "B", "loc_A": 0, "loc_B": 1, "ETN": 3.0, "SPY": 0.0, "mask_ETN": 1, "mask_SPY": 0},
            {"sample": "s3", "environment_signature": "A", "loc_A": 1, "loc_B": 0, "ETN": 4.0, "SPY": 5.0, "mask_ETN": 1, "mask_SPY": 1},
            {"sample": "s3", "environment_signature": "B", "loc_A": 0, "loc_B": 1, "ETN": 4.5, "SPY": 5.5, "mask_ETN": 1, "mask_SPY": 1},
            {"sample": "s4", "environment_signature": "B", "loc_A": 0, "loc_B": 1, "ETN": 6.0, "SPY": 7.0, "mask_ETN": 1, "mask_SPY": 1},
            {"sample": "s5", "environment_signature": "A", "loc_A": 1, "loc_B": 0, "ETN": 8.0, "SPY": 9.0, "mask_ETN": 1, "mask_SPY": 1},
            {"sample": "s6", "environment_signature": "A", "loc_A": 1, "loc_B": 0, "ETN": 10.0, "SPY": 11.0, "mask_ETN": 1, "mask_SPY": 1},
        ],
    )
    write_csv(
        splits,
        [
            {"sample": "s1", "split_group": "internal_cv", "cv_fold": 1},
            {"sample": "s2", "split_group": "internal_cv", "cv_fold": 2},
            {"sample": "s3", "split_group": "internal_cv", "cv_fold": 3},
            {"sample": "s4", "split_group": "internal_cv", "cv_fold": 4},
            {"sample": "s5", "split_group": "internal_cv", "cv_fold": 5},
            {"sample": "s6", "split_group": "external_test", "cv_fold": ""},
        ],
    )

    bundle = read_data_bundle(
        {
            "format": "multitask_gxe_prebuilt",
            "genotype_features": genotype,
            "phenotype_table": phenotypes,
            "splits": splits,
            "heldout_cv_fold": 1,
            "validation": {"method": "cv_fold", "cv_fold": 2},
            "traits": ["ETN", "SPY"],
            "environment_columns": ["loc_A", "loc_B"],
        }
    )

    assert bundle.test.samples.tolist() == ["s1"]
    assert bundle.valid is not None
    assert bundle.valid.samples.tolist() == ["s2"]
    assert bundle.train.samples.tolist() == ["s3", "s3", "s4", "s5"]
    assert bundle.train.genotype_feature_names == ["snp1", "snp2"]
    assert bundle.train.environment_feature_names == ["loc_A", "loc_B"]
    assert bundle.train.traits == ["ETN", "SPY"]
    assert bundle.valid.mask.tolist() == [[1.0, 0.0]]
    assert "s6" not in set(bundle.train.samples) | set(bundle.valid.samples) | set(bundle.test.samples)


def test_read_data_bundle_single_task_feature_label_requires_heldout_cv_fold(tmp_path: Path) -> None:
    features = tmp_path / "features.csv"
    labels = tmp_path / "labels.csv"
    splits = tmp_path / "sample_splits.csv"

    write_csv(features, [{"sample": "s1", "f1": 1.0}])
    write_csv(labels, [{"sample": "s1", "value": 10.0}])
    write_csv(splits, [{"sample": "s1", "split_group": "internal_cv", "cv_fold": 1}])

    try:
        read_data_bundle(
            {
                "format": "single_task_feature_label",
                "features": features,
                "labels": labels,
                "splits": splits,
            }
        )
    except ValueError as exc:
        assert "heldout_cv_fold" in str(exc)
    else:
        raise AssertionError("Expected missing heldout_cv_fold to raise ValueError")


def test_read_data_bundle_single_task_feature_label_uses_cv_fold_assignment(tmp_path: Path) -> None:
    features = tmp_path / "features.csv"
    labels = tmp_path / "labels.csv"
    splits = tmp_path / "sample_folds.csv"

    write_csv(
        features,
        [
            {"sample": "s1", "f1": 1.0},
            {"sample": "s2", "f1": 2.0},
            {"sample": "s3", "f1": 3.0},
            {"sample": "s4", "f1": 4.0},
            {"sample": "s5", "f1": 5.0},
            {"sample": "s6", "f1": 6.0},
        ],
    )
    write_csv(
        labels,
        [
            {"sample": "s1", "value": 10.0, "location_Hunan": 1, "location_Beijing": 0},
            {"sample": "s2", "value": 20.0, "location_Hunan": 0, "location_Beijing": 1},
            {"sample": "s3", "value": 30.0, "location_Hunan": 1, "location_Beijing": 0},
            {"sample": "s4", "value": 40.0, "location_Hunan": 0, "location_Beijing": 1},
            {"sample": "s5", "value": 50.0, "location_Hunan": 1, "location_Beijing": 0},
            {"sample": "s6", "value": 60.0, "location_Hunan": 0, "location_Beijing": 1},
        ],
    )
    write_csv(
        splits,
        [
            {"sample": "s1", "split_group": "internal_cv", "cv_fold": 1},
            {"sample": "s2", "split_group": "internal_cv", "cv_fold": 2},
            {"sample": "s3", "split_group": "internal_cv", "cv_fold": 3},
            {"sample": "s4", "split_group": "internal_cv", "cv_fold": 4},
            {"sample": "s5", "split_group": "internal_cv", "cv_fold": 5},
            {"sample": "s6", "split_group": "external_test", "cv_fold": ""},
        ],
    )

    bundle = read_data_bundle(
        {
            "format": "single_task_feature_label",
            "features": features,
            "labels": labels,
            "splits": splits,
            "heldout_cv_fold": 1,
            "validation": {"method": "cv_fold", "cv_fold": 2},
        }
    )

    assert bundle.test.samples.tolist() == ["s1"]
    assert bundle.valid is not None
    assert bundle.valid.samples.tolist() == ["s2"]
    assert bundle.train.samples.tolist() == ["s3", "s4", "s5"]
    assert "s6" not in bundle.train.samples
    assert bundle.train.feature_names == ["location_Hunan", "location_Beijing", "f1"]


def test_read_data_bundle_single_task_feature_label_rejects_missing_heldout_cv_fold(tmp_path: Path) -> None:
    features = tmp_path / "features.csv"
    labels = tmp_path / "labels.csv"
    splits = tmp_path / "sample_folds.csv"

    write_csv(features, [{"sample": "s1", "f1": 1.0}])
    write_csv(labels, [{"sample": "s1", "value": 10.0}])
    write_csv(splits, [{"sample": "s1", "split_group": "internal_cv", "cv_fold": 1}])

    try:
        read_data_bundle(
            {
                "format": "single_task_feature_label",
                "features": features,
                "labels": labels,
                "splits": splits,
                "heldout_cv_fold": 9,
            }
        )
    except ValueError as exc:
        assert "No test samples selected for heldout_cv_fold" in str(exc)
    else:
        raise AssertionError("Expected missing heldout_cv_fold to raise ValueError")


def test_read_data_bundle_single_task_feature_label_uses_random_validation(tmp_path: Path) -> None:
    features = tmp_path / "features.csv"
    labels = tmp_path / "labels.csv"
    splits = tmp_path / "sample_folds.csv"
    samples = [f"s{idx}" for idx in range(1, 11)]

    write_csv(features, [{"sample": sample, "f1": float(idx)} for idx, sample in enumerate(samples, start=1)])
    write_csv(labels, [{"sample": sample, "value": float(idx)} for idx, sample in enumerate(samples, start=1)])
    write_csv(
        splits,
        [
            {"sample": "s1", "split_group": "internal_cv", "cv_fold": 1},
            {"sample": "s2", "split_group": "internal_cv", "cv_fold": 1},
            {"sample": "s3", "split_group": "internal_cv", "cv_fold": 2},
            {"sample": "s4", "split_group": "internal_cv", "cv_fold": 2},
            {"sample": "s5", "split_group": "internal_cv", "cv_fold": 3},
            {"sample": "s6", "split_group": "internal_cv", "cv_fold": 3},
            {"sample": "s7", "split_group": "internal_cv", "cv_fold": 4},
            {"sample": "s8", "split_group": "internal_cv", "cv_fold": 4},
            {"sample": "s9", "split_group": "internal_cv", "cv_fold": 5},
            {"sample": "s10", "split_group": "external_test", "cv_fold": ""},
        ],
    )

    bundle = read_data_bundle(
        {
            "format": "single_task_feature_label",
            "features": features,
            "labels": labels,
            "splits": splits,
            "heldout_cv_fold": 1,
            "validation": {"method": "random", "fraction": 0.25, "seed": 20260514},
        }
    )

    assert bundle.test.samples.tolist() == ["s1", "s2"]
    assert bundle.valid is not None
    assert len(bundle.valid.samples) == 2
    assert len(bundle.train.samples) == 5
    assert set(bundle.train.samples).isdisjoint(set(bundle.valid.samples))
    assert set(bundle.train.samples).isdisjoint(set(bundle.test.samples))
    assert set(bundle.valid.samples).isdisjoint(set(bundle.test.samples))
    assert "s10" not in set(bundle.train.samples) | set(bundle.valid.samples) | set(bundle.test.samples)

    repeated = read_data_bundle(
        {
            "format": "single_task_feature_label",
            "features": features,
            "labels": labels,
            "splits": splits,
            "heldout_cv_fold": 1,
            "validation": {"method": "random", "fraction": 0.25, "seed": 20260514},
        }
    )
    assert repeated.valid is not None
    assert repeated.valid.samples.tolist() == bundle.valid.samples.tolist()


def test_read_data_bundle_single_task_feature_label_rejects_invalid_random_validation_fraction(
    tmp_path: Path,
) -> None:
    features = tmp_path / "features.csv"
    labels = tmp_path / "labels.csv"
    splits = tmp_path / "sample_folds.csv"

    write_csv(features, [{"sample": "s1", "f1": 1.0}, {"sample": "s2", "f1": 2.0}])
    write_csv(labels, [{"sample": "s1", "value": 1.0}, {"sample": "s2", "value": 2.0}])
    write_csv(
        splits,
        [
            {"sample": "s1", "split_group": "internal_cv", "cv_fold": 1},
            {"sample": "s2", "split_group": "internal_cv", "cv_fold": 2},
        ],
    )

    try:
        read_data_bundle(
            {
                "format": "single_task_feature_label",
                "features": features,
                "labels": labels,
                "splits": splits,
                "heldout_cv_fold": 1,
                "validation": {"method": "random", "fraction": 1.0, "seed": 1},
            }
        )
    except ValueError as exc:
        assert "validation.fraction must be greater than 0 and less than 1" in str(exc)
    else:
        raise AssertionError("Expected invalid validation fraction to raise ValueError")

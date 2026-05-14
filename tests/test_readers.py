from pathlib import Path

import pandas as pd

from gs_train.readers import infer_data_format, read_data_bundle


def write_csv(path: Path, rows: list[dict]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def test_infer_data_format_defaults_to_legacy_feature_label() -> None:
    config = {
        "train_features": "train.csv",
        "test_features": "test.csv",
        "labels": "labels.csv",
    }

    assert infer_data_format(config) == "legacy_feature_label"


def test_read_data_bundle_legacy_feature_label(tmp_path: Path) -> None:
    train_features = tmp_path / "train_features.csv"
    test_features = tmp_path / "test_features.csv"
    labels = tmp_path / "labels.csv"

    write_csv(train_features, [{"sample": "s1", "f1": 1.0}, {"sample": "s2", "f1": 2.0}])
    write_csv(test_features, [{"sample": "s3", "f1": 3.0}])
    write_csv(
        labels,
        [
            {"sample": "s1", "value": 10.0},
            {"sample": "s2", "value": 20.0},
            {"sample": "s3", "value": 30.0},
        ],
    )

    bundle = read_data_bundle(
        {
            "format": "legacy_feature_label",
            "train_features": train_features,
            "test_features": test_features,
            "labels": labels,
        }
    )

    assert bundle.train.samples.tolist() == ["s1", "s2"]
    assert bundle.test.samples.tolist() == ["s3"]
    assert bundle.train.feature_names == ["f1"]
    assert bundle.test.feature_names == ["f1"]


def test_read_data_bundle_rejects_unknown_format() -> None:
    try:
        read_data_bundle({"format": "unknown"})
    except ValueError as exc:
        assert "Unsupported data format" in str(exc)
    else:
        raise AssertionError("Expected unsupported format to raise ValueError")


def test_read_data_bundle_legacy_infers_without_format(tmp_path: Path) -> None:
    train_features = tmp_path / "train_features.csv"
    test_features = tmp_path / "test_features.csv"
    labels = tmp_path / "labels.csv"

    write_csv(train_features, [{"sample": "s1", "f1": 1.0}])
    write_csv(test_features, [{"sample": "s2", "f1": 2.0}])
    write_csv(labels, [{"sample": "s1", "value": 1.0}, {"sample": "s2", "value": 2.0}])

    bundle = read_data_bundle(
        {
            "train_features": train_features,
            "test_features": test_features,
            "labels": labels,
        }
    )

    assert bundle.train.samples.tolist() == ["s1"]
    assert bundle.test.samples.tolist() == ["s2"]


def test_read_data_bundle_single_task_feature_label_uses_predefined_fold(tmp_path: Path) -> None:
    features = tmp_path / "features.csv"
    labels = tmp_path / "labels.csv"
    splits = tmp_path / "sample_splits.csv"

    write_csv(
        features,
        [
            {"sample": "s1", "f1": 1.0},
            {"sample": "s2", "f1": 2.0},
            {"sample": "s3", "f1": 3.0},
            {"sample": "s4", "f1": 4.0},
            {"sample": "s5", "f1": 5.0},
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
        ],
    )
    write_csv(
        splits,
        [
            {"sample": "s1", "fold": 0, "split": "train", "split_group": "internal_cv"},
            {"sample": "s2", "fold": 0, "split": "valid", "split_group": "internal_cv"},
            {"sample": "s3", "fold": 0, "split": "test", "split_group": "internal_cv"},
            {"sample": "s4", "fold": 1, "split": "test", "split_group": "internal_cv"},
            {"sample": "s5", "fold": "external", "split": "test", "split_group": "external_test"},
        ],
    )

    bundle = read_data_bundle(
        {
            "format": "single_task_feature_label",
            "features": features,
            "labels": labels,
            "splits": splits,
            "fold": 0,
            "train_splits": ["train", "valid"],
            "test_splits": ["test"],
        }
    )

    assert bundle.train.samples.tolist() == ["s1", "s2"]
    assert bundle.test.samples.tolist() == ["s3"]
    assert bundle.train.feature_names == ["location_Hunan", "location_Beijing", "f1"]
    assert bundle.test.feature_names == ["location_Hunan", "location_Beijing", "f1"]
    assert bundle.train.X.tolist() == [[1.0, 0.0, 1.0], [0.0, 1.0, 2.0]]
    assert bundle.test.X.tolist() == [[1.0, 0.0, 3.0]]


def test_read_data_bundle_single_task_feature_label_rejects_empty_fold(tmp_path: Path) -> None:
    features = tmp_path / "features.csv"
    labels = tmp_path / "labels.csv"
    splits = tmp_path / "sample_splits.csv"

    write_csv(features, [{"sample": "s1", "f1": 1.0}])
    write_csv(labels, [{"sample": "s1", "value": 10.0}])
    write_csv(splits, [{"sample": "s1", "fold": 0, "split": "train", "split_group": "internal_cv"}])

    try:
        read_data_bundle(
            {
                "format": "single_task_feature_label",
                "features": features,
                "labels": labels,
                "splits": splits,
                "fold": 99,
            }
        )
    except ValueError as exc:
        assert "No train samples selected" in str(exc)
    else:
        raise AssertionError("Expected empty fold selection to raise ValueError")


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

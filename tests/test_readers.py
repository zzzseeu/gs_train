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

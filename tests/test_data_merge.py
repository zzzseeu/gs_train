import numpy as np
import pandas as pd
import pytest

from biotrainkit.data import (
    DataBundle,
    MultitaskGXEDataBundle,
    MultitaskGXEDataset,
    TabularDataset,
    combine_multitask_train_valid,
    combine_train_valid,
)


def make_tabular(samples: list[str], feature_names: list[str]) -> TabularDataset:
    X = np.arange(len(samples) * len(feature_names), dtype=np.float32).reshape(len(samples), len(feature_names))
    y = np.arange(len(samples), dtype=np.float32)
    frame = pd.DataFrame({"sample": samples, "value": y})
    for idx, name in enumerate(feature_names):
        frame[name] = X[:, idx]
    return TabularDataset(
        samples=np.asarray(samples, dtype=str),
        feature_names=feature_names,
        X=X,
        y=y,
        frame=frame,
        original_feature_sample_count=len(samples),
        matched_feature_sample_count=len(samples),
        filtered_feature_sample_count=0,
    )


def test_combine_train_valid_merges_single_task_train_and_valid() -> None:
    train = make_tabular(["s1", "s2"], ["f1", "f2"])
    valid = make_tabular(["s3"], ["f1", "f2"])
    test = make_tabular(["s4"], ["f1", "f2"])

    combined = combine_train_valid(DataBundle(train=train, valid=valid, test=test))

    assert combined.valid is None
    assert combined.test is test
    assert combined.train.samples.tolist() == ["s1", "s2", "s3"]
    assert combined.train.feature_names == ["f1", "f2"]
    assert combined.train.X.shape == (3, 2)
    np.testing.assert_array_equal(combined.train.X, np.concatenate([train.X, valid.X], axis=0))
    np.testing.assert_array_equal(combined.train.y, np.concatenate([train.y, valid.y], axis=0))
    assert combined.train.frame["sample"].tolist() == ["s1", "s2", "s3"]
    pd.testing.assert_frame_equal(
        combined.train.frame.reset_index(drop=True),
        pd.concat([train.frame, valid.frame], ignore_index=True),
    )


def test_combine_train_valid_requires_valid_dataset() -> None:
    train = make_tabular(["s1"], ["f1"])
    test = make_tabular(["s2"], ["f1"])

    with pytest.raises(ValueError, match="requires data.valid"):
        combine_train_valid(DataBundle(train=train, valid=None, test=test))


def test_combine_train_valid_rejects_feature_mismatch() -> None:
    train = make_tabular(["s1"], ["f1"])
    valid = make_tabular(["s2"], ["f2"])
    test = make_tabular(["s3"], ["f1"])

    with pytest.raises(ValueError, match="feature columns"):
        combine_train_valid(DataBundle(train=train, valid=valid, test=test))


def make_multitask(samples: list[str], traits: list[str]) -> MultitaskGXEDataset:
    n = len(samples)
    genotype_X = np.ones((n, 2), dtype=np.float32)
    environment_X = np.ones((n, 2), dtype=np.float32)
    y = np.ones((n, len(traits)), dtype=np.float32)
    mask = np.ones((n, len(traits)), dtype=np.float32)
    frame = pd.DataFrame({"sample": samples, "env_A": [1.0] * n, "env_B": [0.0] * n})
    for idx, trait in enumerate(traits):
        frame[trait] = y[:, idx]
        frame[f"mask_{trait}"] = mask[:, idx]
    return MultitaskGXEDataset(
        samples=np.asarray(samples, dtype=str),
        genotype_feature_names=["g1", "g2"],
        environment_feature_names=["env_A", "env_B"],
        traits=traits,
        genotype_X=genotype_X,
        environment_X=environment_X,
        y=y,
        mask=mask,
        frame=frame,
        original_genotype_sample_count=n,
        matched_genotype_sample_count=n,
        filtered_genotype_sample_count=0,
    )


def test_combine_multitask_train_valid_merges_multitask_train_and_valid() -> None:
    train = make_multitask(["s1", "s2"], ["ETN", "SPY"])
    valid = make_multitask(["s3"], ["ETN", "SPY"])
    test = make_multitask(["s4"], ["ETN", "SPY"])

    combined = combine_multitask_train_valid(MultitaskGXEDataBundle(train=train, valid=valid, test=test))

    assert combined.valid is None
    assert combined.test is test
    assert combined.train.samples.tolist() == ["s1", "s2", "s3"]
    assert combined.train.genotype_X.shape == (3, 2)
    assert combined.train.environment_X.shape == (3, 2)
    assert combined.train.genotype_feature_names == ["g1", "g2"]
    assert combined.train.environment_feature_names == ["env_A", "env_B"]
    assert combined.train.traits == ["ETN", "SPY"]
    np.testing.assert_array_equal(
        combined.train.genotype_X,
        np.concatenate([train.genotype_X, valid.genotype_X], axis=0),
    )
    np.testing.assert_array_equal(
        combined.train.environment_X,
        np.concatenate([train.environment_X, valid.environment_X], axis=0),
    )
    np.testing.assert_array_equal(combined.train.y, np.concatenate([train.y, valid.y], axis=0))
    np.testing.assert_array_equal(combined.train.mask, np.concatenate([train.mask, valid.mask], axis=0))
    pd.testing.assert_frame_equal(
        combined.train.frame.reset_index(drop=True),
        pd.concat([train.frame, valid.frame], ignore_index=True),
    )


def test_combine_multitask_train_valid_rejects_trait_mismatch() -> None:
    train = make_multitask(["s1"], ["ETN"])
    valid = make_multitask(["s2"], ["SPY"])
    test = make_multitask(["s3"], ["ETN"])

    with pytest.raises(ValueError, match="trait names"):
        combine_multitask_train_valid(MultitaskGXEDataBundle(train=train, valid=valid, test=test))

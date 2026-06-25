import numpy as np
import pytest

from biotrainkit.data import DataBundle, MultitaskGXEDataBundle
from tests.test_classical_sklearn_models import _dataset
from tests.test_multitask_runner_dispatch import make_multitask_dataset


def test_mlp_tuning_methods_return_raw_valid_metrics(monkeypatch, tmp_path):
    from biotrainkit.models.mlp_lightning import LightningMLPTrainer

    train = _dataset(
        ["s1", "s2"],
        np.asarray([1.0, 2.0], dtype=np.float32),
        np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
    )
    valid = _dataset(
        ["s3", "s4"],
        np.asarray([1.0, 1.0], dtype=np.float32),
        np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
    )
    test = _dataset(
        ["s5", "s6"],
        np.asarray([1.0, 1.0], dtype=np.float32),
        np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
    )
    data = DataBundle(train=train, valid=valid, test=test)
    trainer = LightningMLPTrainer(tmp_path, random_state=1, params={"max_epochs": 1})
    monkeypatch.setattr(trainer, "_fit_with_explicit_valid", lambda train_data, valid_data: None)
    monkeypatch.setattr(trainer, "predict", lambda loader: np.ones(len(valid.samples), dtype=np.float32))

    trainer.fit_train(data)
    metrics = trainer.evaluate_valid(data)

    assert "rmse" in metrics
    assert "mae" in metrics
    assert "valid_rmse" not in metrics


def test_mlp_fit_final_writes_test_artifacts(monkeypatch, tmp_path):
    from biotrainkit.models.mlp_lightning import LightningMLPTrainer

    train = _dataset(
        ["s1", "s2"],
        np.asarray([1.0, 2.0], dtype=np.float32),
        np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
    )
    test = _dataset(
        ["s5", "s6"],
        np.asarray([1.0, 1.0], dtype=np.float32),
        np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
    )
    data = DataBundle(train=train, valid=None, test=test)
    trainer = LightningMLPTrainer(tmp_path, random_state=1, params={"max_epochs": 1})
    monkeypatch.setattr(trainer, "_fit_final_model", lambda final_data, max_epochs: None)
    monkeypatch.setattr(trainer, "predict", lambda loader: np.ones(len(test.samples), dtype=np.float32))
    trainer.scaler.fit(train.X)

    metrics = trainer.fit_final(data)

    assert "rmse" in metrics
    assert (tmp_path / "test_predictions.csv").exists()
    assert (tmp_path / "metrics.json").exists()


def test_gxe_tuning_methods_return_raw_masked_valid_metrics(monkeypatch, tmp_path):
    from biotrainkit.models.gxe_cross_attention import LightningGXECrossAttentionTrainer

    data = MultitaskGXEDataBundle(
        train=make_multitask_dataset(["s1", "s2"]),
        valid=make_multitask_dataset(["s3"]),
        test=make_multitask_dataset(["s4"]),
    )
    trainer = LightningGXECrossAttentionTrainer(tmp_path, random_state=1, params={"max_epochs": 1})
    monkeypatch.setattr(trainer, "_fit_with_explicit_valid", lambda train_data, valid_data: None)
    monkeypatch.setattr(trainer, "predict", lambda loader: data.valid.y.copy())
    trainer.label_means = np.zeros(len(data.valid.traits), dtype=np.float32)
    trainer.label_scales = np.ones(len(data.valid.traits), dtype=np.float32)
    trainer.scaler.fit(data.train.genotype_X)

    trainer.fit_train(data)
    metrics = trainer.evaluate_valid(data)

    assert metrics["masked_rmse"] == pytest.approx(0.0)
    assert "macro_rmse" in metrics
    assert "valid_masked_rmse" not in metrics


def test_gxe_metrics_include_global_masked_rmse():
    from biotrainkit.models.gxe_cross_attention import multitask_regression_metrics

    metrics = multitask_regression_metrics(
        y_true=np.asarray([[0.0, 0.0], [0.0, 0.0]], dtype=np.float32),
        y_pred=np.asarray([[3.0, 0.0], [0.0, 4.0]], dtype=np.float32),
        mask=np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        traits=["ETN", "SPY"],
    )

    assert metrics["masked_rmse"] == pytest.approx(np.sqrt((9.0 + 16.0) / 2.0))
    assert metrics["macro_rmse"] == pytest.approx((3.0 + 4.0) / 2.0)


def test_gxe_fit_final_writes_test_artifacts(monkeypatch, tmp_path):
    from biotrainkit.models.gxe_cross_attention import LightningGXECrossAttentionTrainer

    data = MultitaskGXEDataBundle(
        train=make_multitask_dataset(["s1", "s2", "s3"]),
        valid=None,
        test=make_multitask_dataset(["s4"]),
    )
    trainer = LightningGXECrossAttentionTrainer(tmp_path, random_state=1, params={"max_epochs": 1})
    monkeypatch.setattr(trainer, "_fit_final_model", lambda final_data, max_epochs: None)
    monkeypatch.setattr(trainer, "predict", lambda loader: data.test.y.copy())
    trainer.label_means = np.zeros(len(data.test.traits), dtype=np.float32)
    trainer.label_scales = np.ones(len(data.test.traits), dtype=np.float32)
    trainer.scaler.fit(data.train.genotype_X)

    metrics = trainer.fit_final(data)

    assert metrics["masked_rmse"] == pytest.approx(0.0)
    assert "macro_rmse" in metrics
    assert (tmp_path / "test_predictions.csv").exists()
    assert (tmp_path / "metrics.json").exists()

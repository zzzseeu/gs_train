from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from biotrainkit.data import DataBundle, TabularDataset, combine_train_valid
from biotrainkit.models.rrblup_model import RRBLUPRegressorTrainer


class FakeRRBLUPModel:
    def __init__(self, n_features: int) -> None:
        self.beta_ = np.asarray([0.5], dtype=np.float64)
        self.u_ = np.linspace(0.25, 0.75, n_features, dtype=np.float64)
        self.lambda_ = 1.25
        self.sigma_u2_ = 2.5
        self.sigma_e2_ = 3.75

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.beta_[0] + np.asarray(X, dtype=np.float64) @ self.u_


def _dataset(sample_ids: list[str], values: np.ndarray, X: np.ndarray) -> TabularDataset:
    frame = pd.DataFrame(
        {
            "sample": sample_ids,
            "value": values,
            **{f"m{i + 1}": X[:, i] for i in range(X.shape[1])},
        }
    )
    return TabularDataset(
        samples=np.asarray(sample_ids, dtype=str),
        feature_names=[f"m{i + 1}" for i in range(X.shape[1])],
        X=X.astype(np.float32),
        y=values.astype(np.float32),
        frame=frame,
        original_feature_sample_count=len(sample_ids),
        matched_feature_sample_count=len(sample_ids),
        filtered_feature_sample_count=0,
    )


def _bundle() -> DataBundle:
    X_train = np.asarray(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [2.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    X_valid = np.asarray([[0.0, 0.0, 1.0], [1.0, 2.0, 0.0]], dtype=np.float32)
    X_test = np.asarray([[2.0, 1.0, 0.0], [0.0, 1.0, 2.0]], dtype=np.float32)
    coef = np.asarray([0.25, 0.5, 0.75], dtype=np.float32)
    return DataBundle(
        train=_dataset([f"train_{idx}" for idx in range(len(X_train))], 0.5 + X_train @ coef, X_train),
        valid=_dataset([f"valid_{idx}" for idx in range(len(X_valid))], 0.5 + X_valid @ coef, X_valid),
        test=_dataset([f"test_{idx}" for idx in range(len(X_test))], 0.5 + X_test @ coef, X_test),
    )


def test_rrblup_fit_train_uses_train_only_and_evaluate_valid_has_raw_metrics(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    data = _bundle()
    trainer = RRBLUPRegressorTrainer(tmp_path / "rrblup", params={"cv_folds": 2})
    fit_calls: list[tuple[np.ndarray, np.ndarray]] = []

    def fake_fit_rrblup(X: np.ndarray, y: np.ndarray) -> FakeRRBLUPModel:
        assert X is data.train.X
        assert y is data.train.y
        fit_calls.append((X, y))
        return FakeRRBLUPModel(X.shape[1])

    monkeypatch.setattr(trainer, "_fit_rrblup", fake_fit_rrblup)

    trainer.fit_train(data)
    metrics = trainer.evaluate_valid(data)

    assert len(fit_calls) == 1
    assert {"rmse", "mae", "r2", "pearson", "lambda", "sigma_u2", "sigma_e2", "intercept"}.issubset(metrics)
    assert all(not key.startswith("valid_") for key in metrics)
    assert np.isfinite(metrics["rmse"])
    assert not (tmp_path / "rrblup" / "test_predictions.csv").exists()
    assert not (tmp_path / "rrblup" / "metrics.json").exists()


def test_rrblup_evaluate_valid_requires_valid(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    data = _bundle()
    trainer = RRBLUPRegressorTrainer(tmp_path / "rrblup", params={"cv_folds": 2})
    monkeypatch.setattr(trainer, "_fit_rrblup", lambda X, y: FakeRRBLUPModel(X.shape[1]))
    trainer.fit_train(data)

    with pytest.raises(ValueError, match="data.valid"):
        trainer.evaluate_valid(DataBundle(train=data.train, test=data.test))


def test_rrblup_fit_final_trains_combined_train_and_writes_test_artifacts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    data = _bundle()
    final_data = combine_train_valid(data)
    trainer = RRBLUPRegressorTrainer(tmp_path / "rrblup_final", params={"cv_folds": 2})
    fit_shapes: list[tuple[int, int]] = []

    def fake_fit_rrblup(X: np.ndarray, y: np.ndarray) -> FakeRRBLUPModel:
        assert X is final_data.train.X
        assert y is final_data.train.y
        fit_shapes.append(tuple(X.shape))
        return FakeRRBLUPModel(X.shape[1])

    monkeypatch.setattr(trainer, "_fit_rrblup", fake_fit_rrblup)

    metrics = trainer.fit_final(final_data)

    assert fit_shapes == [tuple(final_data.train.X.shape)]
    assert {"rmse", "mae", "r2", "pearson"}.issubset(metrics)
    assert (tmp_path / "rrblup_final" / "test_predictions.csv").exists()
    assert (tmp_path / "rrblup_final" / "metrics.json").exists()
    assert (tmp_path / "rrblup_final" / "model.joblib").exists()

    manifest = json.loads((tmp_path / "rrblup_final" / "model_manifest.json").read_text(encoding="utf-8"))
    assert "test_predictions.csv" in manifest["saved_files"]
    assert "metrics.json" in manifest["saved_files"]
    assert "cv_fold_metrics.csv" not in manifest["saved_files"]

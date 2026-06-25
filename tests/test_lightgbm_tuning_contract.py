from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from biotrainkit.data import DataBundle
from biotrainkit.data import TabularDataset
from tests.test_classical_sklearn_models import _dataset


class _FakeBooster:
    def __init__(self, prediction, best_iteration: int = 3) -> None:
        self.prediction = prediction
        self.best_iteration = best_iteration

    def predict(self, X, num_iteration=None):
        if callable(self.prediction):
            return self.prediction(X)
        return np.asarray(self.prediction[: len(X)])

    def save_model(self, path: str) -> None:
        Path(path).write_text("fake model\n", encoding="utf-8")

    def feature_importance(self, importance_type: str):
        return np.asarray([1.0, 0.5], dtype=np.float32)

    def __getstate__(self):
        return {"best_iteration": self.best_iteration}


class _FakeLightGBM(types.SimpleNamespace):
    def __init__(self) -> None:
        super().__init__()
        self.train_calls: list[dict] = []
        self.prediction = lambda X: np.ones(len(X), dtype=np.float32)

    class Dataset:
        def __init__(self, X, label=None):
            self.X = X
            self.label = label

    def train(self, params, train_set, num_boost_round, valid_sets=None, valid_names=None, callbacks=None):
        self.train_calls.append(
            {
                "params": dict(params),
                "train_X": train_set.X,
                "train_y": train_set.label,
                "num_boost_round": num_boost_round,
                "valid_sets": valid_sets,
                "valid_names": valid_names,
                "callbacks": callbacks,
            }
        )
        return _FakeBooster(self.prediction)

    def early_stopping(self, rounds, verbose=False):
        return ("early_stopping", rounds, verbose)

    def record_evaluation(self, evals_result):
        return ("record_evaluation", evals_result)


@pytest.fixture()
def fake_lgb(monkeypatch: pytest.MonkeyPatch):
    fake = _FakeLightGBM()
    monkeypatch.setitem(sys.modules, "lightgbm", fake)
    lightgbm_modules = [
        "biotrainkit.models.lightgbm_model",
        "biotrainkit.models.lightgbm_classification_model",
    ]
    for module_name in lightgbm_modules:
        sys.modules.pop(module_name, None)
    yield fake
    for module_name in lightgbm_modules:
        sys.modules.pop(module_name, None)


def _bundle() -> DataBundle:
    train = _dataset(
        ["train_0", "train_1", "train_2"],
        np.asarray([0.0, 1.0, 2.0], dtype=np.float32),
        np.asarray([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
    )
    valid = _dataset(
        ["valid_0", "valid_1"],
        np.asarray([1.0, 1.0], dtype=np.float32),
        np.asarray([[1.0, 1.0], [2.0, 0.0]], dtype=np.float32),
    )
    test = _dataset(
        ["test_0", "test_1"],
        np.asarray([2.0, 3.0], dtype=np.float32),
        np.asarray([[2.0, 1.0], [3.0, 0.0]], dtype=np.float32),
    )
    return DataBundle(train=train, valid=valid, test=test)


def _classification_bundle(classes: list[str]) -> DataBundle:
    train_labels = np.asarray(classes, dtype=object)
    valid_labels = np.asarray(classes[:2], dtype=object)
    test_labels = np.asarray(classes[:2], dtype=object)
    return DataBundle(
        train=_label_dataset(
            [f"train_{idx}" for idx in range(len(train_labels))],
            train_labels,
            np.asarray([[idx, idx % 2] for idx in range(len(train_labels))], dtype=np.float32),
        ),
        valid=_label_dataset(
            [f"valid_{idx}" for idx in range(len(valid_labels))],
            valid_labels,
            np.asarray([[idx + 1, 1.0] for idx in range(len(valid_labels))], dtype=np.float32),
        ),
        test=_label_dataset(
            [f"test_{idx}" for idx in range(len(test_labels))],
            test_labels,
            np.asarray([[idx + 2, 0.0] for idx in range(len(test_labels))], dtype=np.float32),
        ),
    )


def _label_dataset(sample_ids: list[str], values: np.ndarray, X: np.ndarray) -> TabularDataset:
    import pandas as pd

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
        y=values,
        frame=frame,
        original_feature_sample_count=len(sample_ids),
        matched_feature_sample_count=len(sample_ids),
        filtered_feature_sample_count=0,
    )


def test_lightgbm_regressor_tuning_methods_use_valid_without_test(fake_lgb, tmp_path):
    module = importlib.import_module("biotrainkit.models.lightgbm_model")
    trainer = module.LightGBMRegressorTrainer(tmp_path, random_state=1, params={"num_boost_round": 7})
    data = _bundle()

    trainer.fit_train(data)
    metrics = trainer.evaluate_valid(data)

    assert fake_lgb.train_calls[0]["train_X"] is data.train.X
    assert fake_lgb.train_calls[0]["valid_names"] == ["train", "valid"]
    assert fake_lgb.train_calls[0]["valid_sets"][1].X is data.valid.X
    assert "rmse" in metrics
    assert "valid_rmse" not in metrics
    assert not (tmp_path / "test_predictions.csv").exists()


def test_lightgbm_regressor_fit_final_does_not_require_cv(fake_lgb, tmp_path):
    module = importlib.import_module("biotrainkit.models.lightgbm_model")
    data = DataBundle(train=_bundle().train, valid=None, test=_bundle().test)
    trainer = module.LightGBMRegressorTrainer(tmp_path, random_state=1, params={"num_boost_round": 7})

    metrics = trainer.fit_final(data)

    assert fake_lgb.train_calls[0]["num_boost_round"] == 7
    assert fake_lgb.train_calls[0]["valid_sets"] is None
    assert "rmse" in metrics
    assert (tmp_path / "test_predictions.csv").exists()
    assert (tmp_path / "metrics.json").exists()


def test_lightgbm_binary_tuning_methods_return_raw_f1(fake_lgb, tmp_path):
    module = importlib.import_module("biotrainkit.models.lightgbm_classification_model")
    fake_lgb.prediction = lambda X: np.asarray([0.9, 0.2], dtype=np.float32)[: len(X)]
    data = _classification_bundle(["no", "yes", "no", "yes"])
    trainer = module.LightGBMBinaryClassifierTrainer(tmp_path, random_state=1, params={"num_boost_round": 5})

    trainer.fit_train(data)
    metrics = trainer.evaluate_valid(data)

    assert fake_lgb.train_calls[0]["train_X"] is data.train.X
    assert fake_lgb.train_calls[0]["valid_names"] == ["train", "valid"]
    assert "f1" in metrics
    assert "valid_f1" not in metrics
    assert not (tmp_path / "test_predictions.csv").exists()


def test_lightgbm_multiclass_fit_final_does_not_require_cv(fake_lgb, tmp_path):
    module = importlib.import_module("biotrainkit.models.lightgbm_classification_model")
    fake_lgb.prediction = lambda X: np.tile(np.asarray([[0.7, 0.2, 0.1]], dtype=np.float32), (len(X), 1))
    data = DataBundle(
        train=_classification_bundle(["a", "b", "c", "a", "b", "c"]).train,
        valid=None,
        test=_classification_bundle(["a", "b", "c", "a", "b", "c"]).test,
    )
    trainer = module.LightGBMMulticlassClassifierTrainer(tmp_path, random_state=1, params={"num_boost_round": 5})

    metrics = trainer.fit_final(data)

    assert fake_lgb.train_calls[0]["num_boost_round"] == 5
    assert fake_lgb.train_calls[0]["valid_sets"] is None
    assert "f1_macro" in metrics
    assert (tmp_path / "test_predictions.csv").exists()

from pathlib import Path

import json

import numpy as np
import pandas as pd
import pytest

from biotrainkit.data import DataBundle, TabularDataset
from biotrainkit.runners import DEFAULT_PARAM_GRID, ML_MODELS, ml_trainer_factory


class FakePyrrBLUPResult:
    def __init__(self, y) -> None:
        self.beta = np.asarray([float(np.mean(y))], dtype=np.float64)
        self.Vu = 1.0
        self.Ve = 1.0


class FakePyrrBLUP:
    def __init__(self) -> None:
        self.kernel_shapes: list[tuple[int, int]] = []

    def mixed_solve(self, y, *, K=None, Z=None):
        if Z is not None:
            raise AssertionError("GBLUP must call pyrrblup.mixed_solve with K, not Z.")
        if K is None:
            raise AssertionError("GBLUP must pass a genomic relationship matrix as K.")
        self.kernel_shapes.append(tuple(K.shape))
        return FakePyrrBLUPResult(y)


MODEL_PARAMS = {
    "gblup": {"cv_folds": 2, "standardize": True},
    "ridge": {"cv_folds": 2, "alpha": 1.0},
    "elasticnet": {"cv_folds": 2, "alpha": 0.1, "l1_ratio": 0.5, "max_iter": 2000},
    "random_forest": {"cv_folds": 2, "n_estimators": 5, "max_depth": 3},
}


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


def _small_bundle() -> DataBundle:
    X_train = np.asarray(
        [
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [2.0, 1.0, 0.0],
            [2.0, 2.0, 1.0],
        ],
        dtype=np.float32,
    )
    y_train = X_train @ np.asarray([1.5, -0.5, 0.25], dtype=np.float32) + 2.0
    X_test = np.asarray([[0.5, 1.0, 1.0], [2.0, 0.5, 0.0]], dtype=np.float32)
    y_test = X_test @ np.asarray([1.5, -0.5, 0.25], dtype=np.float32) + 2.0
    return DataBundle(
        train=_dataset([f"train_{idx}" for idx in range(len(y_train))], y_train, X_train),
        test=_dataset([f"test_{idx}" for idx in range(len(y_test))], y_test, X_test),
    )


@pytest.mark.parametrize("model_name", ["gblup", "ridge", "elasticnet", "random_forest"])
def test_new_classical_regressors_are_registered(model_name: str, tmp_path: Path) -> None:
    assert model_name in ML_MODELS
    assert model_name in DEFAULT_PARAM_GRID

    trainer = ml_trainer_factory(model_name)(
        tmp_path / model_name,
        123,
        MODEL_PARAMS[model_name],
    )

    assert trainer.random_state == 123


@pytest.mark.parametrize("model_name", ["gblup", "ridge", "elasticnet", "random_forest"])
def test_new_classical_regressors_fit_and_write_standard_artifacts(
    model_name: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    fake_pyrrblup = FakePyrrBLUP()
    if model_name == "gblup":
        import biotrainkit.models.classical_regression as classical_regression

        real_import_module = classical_regression.importlib.import_module
        monkeypatch.setattr(
            classical_regression.importlib,
            "import_module",
            lambda name, package=None: (
                fake_pyrrblup if name == "pyrrblup" else real_import_module(name, package=package)
            ),
        )

    output_dir = tmp_path / model_name
    trainer = ml_trainer_factory(model_name)(
        output_dir,
        123,
        MODEL_PARAMS[model_name],
    )

    metrics = trainer.fit(_small_bundle())

    assert "rmse" in metrics
    assert "cv_mean_rmse" in metrics
    assert np.isfinite(metrics["rmse"])
    assert (output_dir / "model.joblib").exists()
    assert (output_dir / "metrics.json").exists()
    assert (output_dir / "test_predictions.csv").exists()
    assert (output_dir / "cv_fold_metrics.csv").exists()
    assert (output_dir / "cv_summary.csv").exists()
    assert "NaN" not in (output_dir / "metrics.json").read_text(encoding="utf-8")

    predictions = pd.read_csv(output_dir / "test_predictions.csv")
    assert {"sample", "observed", "predicted"}.issubset(predictions.columns)
    assert len(predictions) == 2

    manifest = json.loads((output_dir / "model_manifest.json").read_text(encoding="utf-8"))
    assert manifest["model_type"] == model_name
    if model_name == "gblup":
        assert fake_pyrrblup.kernel_shapes
        assert all(shape[0] == shape[1] for shape in fake_pyrrblup.kernel_shapes)


@pytest.mark.parametrize("model_name", ["ridge", "elasticnet", "random_forest"])
def test_classical_regressor_tuning_methods_use_valid_without_test(
    model_name: str,
    tmp_path: Path,
) -> None:
    bundle = _small_bundle()
    valid = _dataset(
        ["valid_0", "valid_1"],
        np.asarray([2.0, 3.0], dtype=np.float32),
        np.asarray([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float32),
    )
    bundle = DataBundle(train=bundle.train, valid=valid, test=bundle.test)
    trainer = ml_trainer_factory(model_name)(
        tmp_path / model_name,
        123,
        MODEL_PARAMS[model_name],
    )

    trainer.fit_train(bundle)
    valid_metrics = trainer.evaluate_valid(bundle)

    assert "rmse" in valid_metrics
    assert "mae" in valid_metrics
    assert np.isfinite(valid_metrics["rmse"])
    assert not (tmp_path / model_name / "test_predictions.csv").exists()


@pytest.mark.parametrize("model_name", ["ridge", "elasticnet", "random_forest"])
def test_classical_regressor_fit_final_writes_test_artifacts_after_train_valid_merge(
    model_name: str,
    tmp_path: Path,
) -> None:
    bundle = _small_bundle()
    valid = _dataset(
        ["valid_0", "valid_1"],
        np.asarray([2.0, 3.0], dtype=np.float32),
        np.asarray([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float32),
    )
    combined = DataBundle(train=bundle.train, valid=valid, test=bundle.test)
    from biotrainkit.data import combine_train_valid

    final_bundle = combine_train_valid(combined)
    trainer = ml_trainer_factory(model_name)(
        tmp_path / f"{model_name}_final",
        123,
        MODEL_PARAMS[model_name],
    )

    metrics = trainer.fit_final(final_bundle)

    assert "rmse" in metrics
    assert (tmp_path / f"{model_name}_final" / "test_predictions.csv").exists()
    assert (tmp_path / f"{model_name}_final" / "metrics.json").exists()

    manifest = json.loads(
        (tmp_path / f"{model_name}_final" / "model_manifest.json").read_text(encoding="utf-8")
    )
    assert "metrics.json" in manifest["saved_files"]
    assert "test_predictions.csv" in manifest["saved_files"]
    assert "cv_fold_metrics.csv" not in manifest["saved_files"]

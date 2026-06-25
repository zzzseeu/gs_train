from pathlib import Path

import pytest

from biotrainkit.interfaces import MachineLearningTrainer


class MinimalTrainer(MachineLearningTrainer):
    def fit(self, data):
        return {}

    def cross_validate(self, data):
        return {}

    def predict(self, X):
        return X

    def evaluate(self, data):
        return {}


def test_base_tuning_methods_raise_clear_not_implemented(tmp_path: Path) -> None:
    trainer = MinimalTrainer(tmp_path, random_state=1, params={})

    with pytest.raises(NotImplementedError, match="fit_train"):
        trainer.fit_train(object())
    with pytest.raises(NotImplementedError, match="evaluate_valid"):
        trainer.evaluate_valid(object())
    with pytest.raises(NotImplementedError, match="fit_final"):
        trainer.fit_final(object())

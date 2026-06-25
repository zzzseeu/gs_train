from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from biotrainkit.data import DataBundle, MultitaskGXEDataBundle


TrainingBundle = DataBundle | MultitaskGXEDataBundle


class BaseTrainer(ABC):
    def __init__(self, output_dir: str | Path, random_state: int = 42, params: dict | None = None):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.random_state = random_state
        self.params = params or {}

    @abstractmethod
    def fit(self, data: DataBundle) -> dict:
        raise NotImplementedError

    def fit_train(self, data: TrainingBundle) -> None:
        raise NotImplementedError(f"{self.__class__.__name__}.fit_train is not implemented.")

    def evaluate_valid(self, data: TrainingBundle) -> dict[str, float]:
        raise NotImplementedError(f"{self.__class__.__name__}.evaluate_valid is not implemented.")

    def fit_final(self, data: TrainingBundle) -> dict[str, float]:
        raise NotImplementedError(f"{self.__class__.__name__}.fit_final is not implemented.")


class MachineLearningTrainer(BaseTrainer):
    """Interface for classic machine learning models."""


class DeepLearningTrainer(BaseTrainer):
    """Interface for deep learning models."""

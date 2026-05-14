from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from gs_train.data import DataBundle


class BaseTrainer(ABC):
    def __init__(self, output_dir: str | Path, random_state: int = 42, params: dict | None = None):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.random_state = random_state
        self.params = params or {}

    @abstractmethod
    def fit(self, data: DataBundle) -> dict:
        raise NotImplementedError


class MachineLearningTrainer(BaseTrainer):
    """Interface for classic machine learning models."""


class DeepLearningTrainer(BaseTrainer):
    """Interface for deep learning models."""

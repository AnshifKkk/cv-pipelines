"""
Base interface for object detection backends.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np


class DetectionBackend(ABC):
    """Abstract backend for training and inference."""

    @abstractmethod
    def train(
        self,
        config: dict[str, Any],
        dataset_images: str | Path,
        dataset_labels: str | Path,
        output_dir: str | Path,
        **kwargs: Any,
    ) -> str | Path:
        """
        Train the model. Returns path to best checkpoint or final weights.
        """
        ...

    @abstractmethod
    def infer(
        self,
        weights_path: str | Path,
        images: str | Path | list[str] | list[Path] | np.ndarray,
        config: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """
        Run inference. Returns list of per-image predictions.
        Each item: {"boxes": (N,4), "scores": (N,), "labels": (N,)} in numpy.
        """
        ...

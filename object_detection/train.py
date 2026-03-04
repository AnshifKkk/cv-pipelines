"""
Training entry point: train an object detection model from a config file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from object_detection.config import load_config
from object_detection.models import get_model_backend


def train(config_path: str | Path, **overrides: Any) -> str | Path:
    """
    Train an object detection model using a config file.

    Args:
        config_path: Path to the YAML config file (model_name, dataset, hyperparameters, output).
        **overrides: Optional keys to override in the loaded config (e.g. hyperparameters).

    Returns:
        Path to the best or final checkpoint (e.g. best.pt or faster_rcnn.pt).

    Example:
        >>> path = train("configs/object_detection.yaml")
        >>> path = train("configs/object_detection.yaml", hyperparameters={"epochs": 5})
    """
    config = load_config(config_path)
    for key, value in overrides.items():
        if key in config and isinstance(config[key], dict) and isinstance(value, dict):
            config[key] = {**config[key], **value}
        else:
            config[key] = value

    dataset = config["dataset"]
    images_path = Path(dataset["images"])
    labels_path = Path(dataset["labels"])
    output_cfg = config.get("output", {})
    output_dir = Path(output_cfg.get("checkpoint_dir", "checkpoints")) / output_cfg.get("run_name", "run")

    backend = get_model_backend(config["model_name"])
    return backend.train(
        config,
        dataset_images=images_path,
        dataset_labels=labels_path,
        output_dir=output_dir,
        **config.get("hyperparameters", {}),
    )

"""
Inference entry point: run object detection from a config file and optional weights.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

import warnings

from object_detection.config import load_config, SUPPORTED_MODELS
from object_detection.models import get_model_backend
from object_detection.models.registry import _YOLO_NAMES


def infer(
    config_path: str | Path,
    images: str | Path | list[str] | list[Path] | np.ndarray,
    weights_path: str | Path | None = None,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """
    Run object detection inference using a config file and (optionally) a weights path.

    The weights file (e.g. .pt) defines the loaded architecture. model_name in config
    selects the backend and should match the architecture the checkpoint was trained with;
    if the filename suggests a different model (e.g. yolov4.pt vs model_name: yolov5n), a
    warning is emitted.

    Args:
        config_path: Path to the YAML config file (must contain model_name; optional hyperparameters for inference).
        images: Path to a single image, a directory of images, a list of paths, or a numpy image array.
        weights_path: Path to checkpoint/weights. If None, uses config.output.checkpoint_dir / config.output.run_name
                      and a default filename (e.g. best.pt for YOLO, faster_rcnn.pt for Faster R-CNN).
        **kwargs: Overrides for config (e.g. model_name) and backend infer options (e.g. conf_threshold).

    Returns:
        List of dicts, one per image: {"boxes": (N,4) xyxy, "scores": (N,), "labels": (N,)}.

    Example:
        >>> preds = infer("configs/object_detection.yaml", "path/to/image.jpg", weights_path="checkpoints/run/weights/best.pt")
    """
    config = load_config(config_path)
    # Allow overrides (e.g. model_name) for programmatic use
    overrides = {k: v for k, v in kwargs.items() if k in ("model_name", "output", "dataset", "hyperparameters")}
    for key, value in overrides.items():
        if key in config and isinstance(config[key], dict) and isinstance(value, dict):
            config[key] = {**config[key], **value}
        else:
            config[key] = value
    kwargs = {k: v for k, v in kwargs.items() if k not in overrides}

    backend = get_model_backend(config["model_name"])

    if weights_path is None:
        output_cfg = config.get("output", {})
        ckpt_dir = Path(output_cfg.get("checkpoint_dir", "checkpoints")) / output_cfg.get("run_name", "run")
        model_name = config["model_name"]
        if model_name in _YOLO_NAMES:
            weights_path = ckpt_dir / "weights" / "best.pt"
        elif model_name == "faster_rcnn":
            weights_path = ckpt_dir / "faster_rcnn.pt"
        else:
            weights_path = ckpt_dir / "ssd300.pt"
        if not Path(weights_path).exists():
            raise FileNotFoundError(
                f"Weights not found at {weights_path}. Train first or pass weights_path explicitly."
            )

    # Warn if weights filename looks like a different model than config model_name
    weights_stem = Path(weights_path).stem
    if weights_stem in SUPPORTED_MODELS and weights_stem != config["model_name"]:
        warnings.warn(
            f"weights_path suggests model '{weights_stem}' but config model_name is '{config['model_name']}'. "
            "Use the same model_name as the architecture the checkpoint was trained with.",
            UserWarning,
            stacklevel=2,
        )

    return backend.infer(
        weights_path=weights_path,
        images=images,
        config=config,
        **kwargs,
    )

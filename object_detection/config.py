"""
Config loading and validation for object detection.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

# Actual model names (YOLO = Ultralytics .pt names; faster_rcnn, ssd = torchvision)
# YOLO .pt files are loaded from object_detection/models/pretrained/ (or CV_PIPELINES_MODELS_DIR); missing files are downloaded on first use.
SUPPORTED_MODELS = frozenset({
    "yolov3-tinyu",
    "yolov4",
    "yolov5n",
    "yolov5nu",   # Ultralytics-trained YOLOv5n (often better than yolov5n)
    "yolov5s",
    "yolov5m",
    "yolov5l",
    "yolov5x",
    "faster_rcnn",
    "ssd",
})


def load_config(path: str | Path) -> dict[str, Any]:
    """Load and validate config from a YAML file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path, "r") as f:
        config = yaml.safe_load(f)

    if not config:
        raise ValueError("Config file is empty")

    return _validate_config(config)


def _validate_config(config: dict[str, Any]) -> dict[str, Any]:
    """Validate required keys and types."""
    required = {"model_name", "dataset"}
    missing = required - set(config)
    if missing:
        raise ValueError(f"Config missing required keys: {missing}")

    model = config["model_name"]
    if isinstance(model, str):
        model = model.strip().lower()
    if model not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model_name: {model}. Choose from: {sorted(SUPPORTED_MODELS)}"
        )
    config["model_name"] = model

    dataset = config["dataset"]
    if not isinstance(dataset, dict):
        raise ValueError("Config 'dataset' must be a mapping with 'images' and 'labels' paths")
    for key in ("images", "labels"):
        if key not in dataset:
            raise ValueError(f"Config dataset must specify '{key}' path")
        dataset[key] = str(Path(dataset[key]))

    config.setdefault("hyperparameters", {})
    if not isinstance(config["hyperparameters"], dict):
        raise ValueError("Config 'hyperparameters' must be a mapping")

    config.setdefault("output", {})
    if not isinstance(config["output"], dict):
        raise ValueError("Config 'output' must be a mapping")
    out = config["output"]
    out.setdefault("checkpoint_dir", "checkpoints")
    out.setdefault("run_name", "run")
    out.setdefault("save_best", True)

    return config

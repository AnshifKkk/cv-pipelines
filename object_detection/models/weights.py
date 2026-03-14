"""
Pretrained weights directory: YOLO .pt files are stored inside object_detection and reused (no re-download).
Default: object_detection/models/pretrained/
Set env CV_PIPELINES_MODELS_DIR to override.
"""

from __future__ import annotations

import os
from pathlib import Path

# Inside this package so weights live under object_detection, not repo root
_MODULE_DIR = Path(__file__).resolve().parent
_DEFAULT_PRETRAINED_DIR = _MODULE_DIR / "pretrained"


def get_models_dir() -> Path:
    """Directory where pretrained .pt files are stored (e.g. yolov5n.pt)."""
    default = _DEFAULT_PRETRAINED_DIR
    return Path(os.environ.get("CV_PIPELINES_MODELS_DIR", str(default))).resolve()


def get_yolo_weights_path(model_name: str) -> Path:
    """
    Path to a YOLO pretrained weight file. If the file does not exist,
    it will be downloaded into the models directory on first use.
    """
    models_dir = get_models_dir()
    models_dir.mkdir(parents=True, exist_ok=True)
    path = models_dir / f"{model_name}.pt"
    if not path.exists():
        # Ultralytics downloads to cwd; run from models_dir so files land there
        cwd = os.getcwd()
        try:
            os.chdir(models_dir)
            from ultralytics import YOLO
            YOLO(f"{model_name}.pt")  # downloads to current dir (models_dir)
        finally:
            os.chdir(cwd)
    return path

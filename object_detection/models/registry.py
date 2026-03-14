"""
Registry of object detection model backends.
Keys are actual model names (e.g. yolov5n, yolov3-tinyu); each maps to the backend that handles it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from object_detection.config import SUPPORTED_MODELS
from object_detection.models.faster_rcnn import FasterRCNNBackend
from object_detection.models.ssd import SSDBackend
from object_detection.models.yolov3 import YOLOv3Backend
from object_detection.models.yolov4 import YOLOv4Backend
from object_detection.models.yolov5 import YOLOv5Backend

if TYPE_CHECKING:
    from object_detection.models.base import DetectionBackend

# Map each supported model name to its backend class
_REGISTRY: dict[str, type[DetectionBackend]] = {}
for _name in ("yolov3-tinyu",):
    _REGISTRY[_name] = YOLOv3Backend
_REGISTRY["yolov4"] = YOLOv4Backend
for _name in ("yolov5n", "yolov5nu", "yolov5s", "yolov5m", "yolov5l", "yolov5x"):
    _REGISTRY[_name] = YOLOv5Backend
_REGISTRY["faster_rcnn"] = FasterRCNNBackend
_REGISTRY["ssd"] = SSDBackend

# YOLO model names (for infer default weights path)
_YOLO_NAMES = frozenset(("yolov3-tinyu", "yolov4", "yolov5n", "yolov5nu", "yolov5s", "yolov5m", "yolov5l", "yolov5x"))


def get_model_backend(model_name: str) -> DetectionBackend:
    """Return an instance of the backend for the given model name."""
    name = model_name.strip().lower()
    if name not in _REGISTRY:
        raise ValueError(
            f"Unknown model: {model_name}. Available: {sorted(SUPPORTED_MODELS)}"
        )
    return _REGISTRY[name]()

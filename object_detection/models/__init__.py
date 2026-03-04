"""
Model backends for object detection (YOLOv3, YOLOv4, YOLOv5, Faster R-CNN, SSD).
"""

from object_detection.models.registry import get_model_backend

__all__ = ["get_model_backend"]

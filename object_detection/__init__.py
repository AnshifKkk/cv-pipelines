"""
Object detection module: train and infer with YOLOv3, YOLOv4, YOLOv5, Faster R-CNN, SSD.
"""

from object_detection.train import train
from object_detection.infer import infer

__all__ = ["train", "infer"]

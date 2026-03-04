"""
Faster R-CNN backend using torchvision.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from object_detection.models.base import DetectionBackend


def _collate_fn(batch: list) -> tuple:
    """Collate batch of (image, target) dicts."""
    images = [b["image"] for b in batch]
    targets = [b["target"] for b in batch]
    return images, targets


class FasterRCNNBackend(DetectionBackend):
    """Train and infer using Faster R-CNN (ResNet-50 FPN) via torchvision."""

    def train(
        self,
        config: dict[str, Any],
        dataset_images: str | Path,
        dataset_labels: str | Path,
        output_dir: str | Path,
        **kwargs: Any,
    ) -> Path:
        from torch.utils.data import DataLoader
        from torchvision.transforms import v2 as T

        hp = config.get("hyperparameters", {})
        epochs = hp.get("epochs", 10)
        batch_size = hp.get("batch_size", 4)
        lr = hp.get("learning_rate", 0.005)
        # num_classes in config = foreground classes; torchvision expects including background
        num_foreground = config.get("dataset", {}).get("num_classes", 91)
        num_classes = num_foreground + 1  # +1 for background
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        from object_detection.data.dataset import image_only_transform
        def get_transforms(train: bool):
            t = T.Compose([T.ToImage(), T.ToDtype(torch.float32, scale=True)])
            return image_only_transform(t)

        dataset = _make_torchvision_dataset(
            config, Path(dataset_images), Path(dataset_labels), get_transforms(True)
        )
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=_collate_fn)

        model = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None)
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
        model.to(device)
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=5e-4)

        for epoch in range(epochs):
            model.train()
            for images, targets in loader:
                images = [i.to(device) for i in images]
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
                loss_dict = model(images, targets)
                losses = sum(loss_dict.values())
                optimizer.zero_grad()
                losses.backward()
                optimizer.step()

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        ckpt = out / "faster_rcnn.pt"
        torch.save({"model_state_dict": model.state_dict(), "num_classes": num_classes}, ckpt)
        return ckpt

    def infer(
        self,
        weights_path: str | Path,
        images: str | Path | list[str] | list[Path] | np.ndarray,
        config: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        from torchvision.transforms import v2 as T

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(weights_path, map_location=device, weights_only=False)
        num_classes = ckpt.get("num_classes", 92)  # 91 foreground + 1 background
        model = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None)
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device)
        model.eval()

        conf_thresh = (config or {}).get("hyperparameters", {}).get("conf_threshold", 0.5)
        transform = T.Compose([T.ToImage(), T.ToDtype(torch.float32, scale=True)])

        paths = _resolve_image_inputs(images)
        out = []
        with torch.no_grad():
            for path in paths:
                img = _load_image(path)
                img_t = transform(img).unsqueeze(0).to(device)
                preds = model(img_t)[0]
                keep = preds["scores"] >= conf_thresh
                out.append({
                    "boxes": preds["boxes"][keep].cpu().numpy(),
                    "scores": preds["scores"][keep].cpu().numpy(),
                    "labels": preds["labels"][keep].cpu().numpy().astype(np.int64),
                })
        return out


def _make_torchvision_dataset(
    config: dict[str, Any], images_dir: Path, labels_dir: Path, transforms: Any
) -> torch.utils.data.Dataset:
    from object_detection.data.dataset import YOLOStyleDetectionDataset

    num_classes = config.get("dataset", {}).get("num_classes", 91) + 1  # +1 for background
    return YOLOStyleDetectionDataset(
        images_dir, labels_dir, num_classes=num_classes, transforms=transforms
    )


def _resolve_image_inputs(images: str | Path | list | np.ndarray) -> list[Path | np.ndarray]:
    if isinstance(images, (str, Path)):
        p = Path(images)
        if p.is_dir():
            return sorted([x for x in p.iterdir() if x.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")])
        return [p]
    if isinstance(images, np.ndarray):
        return [images]
    return list(images)


def _load_image(path: Path | np.ndarray):
    from PIL import Image
    if isinstance(path, np.ndarray):
        if path.ndim == 2:
            path = np.stack([path] * 3, axis=-1)
        return Image.fromarray(path.astype(np.uint8)).convert("RGB")
    return Image.open(path).convert("RGB")

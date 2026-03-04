"""
SSD backend using torchvision (SSD300 VGG16).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torchvision.models.detection import ssd300_vgg16

from object_detection.models.base import DetectionBackend
from object_detection.models.faster_rcnn import (
    _collate_fn,
    _load_image,
    _make_torchvision_dataset,
    _resolve_image_inputs,
)


class SSDBackend(DetectionBackend):
    """Train and infer using SSD300 (VGG16) via torchvision."""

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
        lr = hp.get("learning_rate", 0.001)
        num_foreground = config.get("dataset", {}).get("num_classes", 91)
        num_classes = num_foreground + 1  # +1 for background
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        from object_detection.data.dataset import resize_with_boxes
        def get_transforms(_: bool):
            return resize_with_boxes((300, 300))

        dataset = _make_torchvision_dataset(
            config, Path(dataset_images), Path(dataset_labels), get_transforms(True)
        )
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=_collate_fn)

        model = ssd300_vgg16(weights=None, weights_backbone=None, num_classes=num_classes)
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
        ckpt = out / "ssd300.pt"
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
        num_classes = ckpt.get("num_classes", 92)
        model = ssd300_vgg16(weights=None, weights_backbone=None, num_classes=num_classes)
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device)
        model.eval()

        conf_thresh = (config or {}).get("hyperparameters", {}).get("conf_threshold", 0.5)
        transform = T.Compose([T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Resize((300, 300))])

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

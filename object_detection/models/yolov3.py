"""
YOLOv3 backend using Ultralytics.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from object_detection.models.base import DetectionBackend
from object_detection.models.yolov5 import YOLOv5Backend


class YOLOv3Backend(DetectionBackend):
    """Train and infer using YOLOv3 via Ultralytics (yolov3.pt)."""

    def train(
        self,
        config: dict[str, Any],
        dataset_images: str | Path,
        dataset_labels: str | Path,
        output_dir: str | Path,
        **kwargs: Any,
    ) -> Path:
        from ultralytics import YOLO

        hp = config.get("hyperparameters", {})
        epochs = hp.get("epochs", 100)
        batch = hp.get("batch_size", 16)
        imgsz = hp.get("image_size", 640)
        device = hp.get("device", "")
        model_name = config["model_name"]  # e.g. yolov3-tinyu

        data_yaml = self._prepare_data_yaml(
            config, Path(dataset_images), Path(dataset_labels)
        )
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        from object_detection.models.weights import get_yolo_weights_path
        weights_path = get_yolo_weights_path(model_name)
        _skip = {"epochs", "batch_size", "image_size", "device", "conf_threshold", "iou_threshold", "learning_rate"}
        train_kw = {k: v for k, v in hp.items() if k not in _skip}
        model = YOLO(str(weights_path))
        results = model.train(
            data=str(data_yaml),
            epochs=epochs,
            batch=batch,
            imgsz=imgsz,
            project=str(out),
            name=config.get("output", {}).get("run_name", "run"),
            exist_ok=True,
            device=device or None,
            **train_kw,
        )
        best = Path(results.save_dir) / "weights" / "best.pt"
        if best.exists():
            return best
        return Path(results.save_dir) / "weights" / "last.pt"

    def infer(
        self,
        weights_path: str | Path,
        images: str | Path | list[str] | list[Path] | np.ndarray,
        config: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        from ultralytics import YOLO

        model = YOLO(str(weights_path))
        conf = (config or {}).get("hyperparameters", {}).get("conf_threshold", 0.25)
        iou = (config or {}).get("hyperparameters", {}).get("iou_threshold", 0.45)

        if isinstance(images, (str, Path)):
            path = Path(images)
            if path.is_dir():
                sources = [str(p) for p in path.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")]
            else:
                sources = [str(path)]
        elif isinstance(images, np.ndarray):
            sources = [images]
        else:
            sources = [str(p) for p in images]

        results = model.predict(sources, conf=conf, iou=iou, verbose=False, **kwargs)
        return YOLOv5Backend._parse_ultralytics_results(results, sources)

    def _prepare_data_yaml(
        self, config: dict[str, Any], images_dir: Path, labels_dir: Path
    ) -> Path:
        import yaml

        out_dir = Path(config.get("output", {}).get("checkpoint_dir", "checkpoints"))
        out_dir.mkdir(parents=True, exist_ok=True)
        resolved = images_dir.resolve()
        root = resolved.parent.parent if (resolved.parent / "labels").exists() else resolved.parent
        train_name = resolved.parent.name if (resolved.parent / "labels").exists() else resolved.name
        data = {
            "path": str(root),
            "train": train_name,
            "val": train_name,
            "names": config.get("dataset", {}).get("names", {i: f"class_{i}" for i in range(100)}),
        }
        if "nc" in config.get("dataset", {}):
            data["nc"] = config["dataset"]["nc"]
        yaml_path = out_dir / "data.yaml"
        with open(yaml_path, "w") as f:
            yaml.dump(data, f, default_flow_style=False)
        return yaml_path

# CV Pipelines

Config-driven computer vision pipelines. **Object detection**: train and run inference via simple function calls and a YAML config.

## Supported models

Use **model_name** in your config exactly as below (these are the names used by the backends):

| model_name | Description |
|------------|-------------|
| **yolov3-tinyu** | YOLOv3-tiny (Ultralytics) |
| **yolov4** | YOLOv4 (Ultralytics) |
| **yolov5n**, **yolov5s**, **yolov5m**, **yolov5l**, **yolov5x** | YOLOv5 n/s/m/l/x (Ultralytics) |
| **faster_rcnn** | Faster R-CNN ResNet-50 FPN (torchvision) |
| **ssd** | SSD300 VGG16 (torchvision) |

Pretrained YOLO weights (e.g. `yolov5n.pt`) are stored in a **models** directory and reused:

- Default: `./models/` (relative to current working directory).
- Override: set env `CV_PIPELINES_MODELS_DIR` to your desired path.
- On first use, the required `.pt` file is downloaded once into that directory; later runs reuse it.

## Setup

```bash
cd cv-pipelines
pip install -r requirements.txt
pip install -e .   # optional: editable install
```

## Config file

Create a YAML config (see `configs/object_detection_example.yaml`) with:

- **model_name**: one of the supported names above.
- **dataset**: `images` and `labels` paths (and `num_classes` for faster_rcnn/ssd).
- **hyperparameters**: `epochs`, `batch_size`, `image_size`, `device`, etc.
- **output**: `checkpoint_dir`, `run_name`.

**Full list of parameters and which models use them (train vs infer):** see [docs/CONFIG_REFERENCE.md](docs/CONFIG_REFERENCE.md).

Dataset format: one folder for images, one for labels. Each image has a same-name `.txt` with YOLO lines: `class_id x_center y_center width height` (normalized 0–1). For YOLO, use a layout like `train/images` and `train/labels` under a common root.

## Training

```python
from object_detection import train

# Train with config (run from repo root or set paths accordingly)
weights_path = train("configs/object_detection_example.yaml")
# Returns path to best/last weights, e.g. checkpoints/run/weights/best.pt (YOLO) or checkpoints/run/faster_rcnn.pt

# Override options
weights_path = train(
    "configs/object_detection_example.yaml",
    hyperparameters={"epochs": 20, "batch_size": 8},
    output={"run_name": "my_run"},
)
```

Use a **different model** by changing **model_name** in the config (and paths/dataset as needed), then call `train(...)` with that config. No code change required.

## Inference

```python
from object_detection import infer

# Single image
predictions = infer("configs/object_detection_example.yaml", "path/to/image.jpg")

# Directory of images
predictions = infer("configs/object_detection_example.yaml", "path/to/images_dir/")

# Explicit weights (e.g. after training)
predictions = infer(
    "configs/object_detection_example.yaml",
    "path/to/image.jpg",
    weights_path="checkpoints/run/weights/best.pt",
)

# Each item: {"boxes": (N,4) xyxy, "scores": (N,), "labels": (N,)}
for pred in predictions:
    boxes, scores, labels = pred["boxes"], pred["scores"], pred["labels"]
```

If **weights_path** is omitted, infer uses the path implied by config: `checkpoint_dir/run_name/weights/best.pt` (YOLO) or `.../faster_rcnn.pt` / `.../ssd300.pt`. So after training with that config, you can infer without passing **weights_path**.

## Using any model

1. **Pick a model**: set `model_name` in your config to one of: `yolov3-tinyu`, `yolov4`, `yolov5n`, `yolov5s`, `yolov5m`, `yolov5l`, `yolov5x`, `faster_rcnn`, `ssd`.
2. **Point dataset** in config to your `images` and `labels` folders (and `num_classes` for faster_rcnn/ssd).
3. **Train**: `train("path/to/config.yaml")`. First time for a YOLO model, the matching `.pt` is downloaded into `models/` (or `CV_PIPELINES_MODELS_DIR`).
4. **Infer**: `infer("path/to/config.yaml", images=...)` with optional `weights_path=` to the checkpoint you want.

Same config can be used for both train and infer; only **model_name** and paths need to match your dataset and chosen model.

## Project layout

```
cv-pipelines/
├── configs/
│   └── object_detection_example.yaml
├── object_detection/
│   ├── __init__.py          # train, infer
│   ├── config.py            # load_config, SUPPORTED_MODELS
│   ├── train.py
│   ├── infer.py
│   ├── data/
│   └── models/              # backends + weights.py (pretrained .pt path)
├── models/                  # created at runtime; YOLO .pt files stored here
├── requirements.txt
└── README.md
```

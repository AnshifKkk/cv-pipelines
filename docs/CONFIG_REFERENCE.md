# Config parameters reference (train & infer)

All models use one YAML config with **model_name**, **dataset**, **hyperparameters**, and **output**. Below: what each parameter means and which models use it (Train / Infer).

---

## Top-level

| Parameter | Meaning | Train | Infer |
|-----------|---------|-------|-------|
| **model_name** | Which model to use. Must be one of: `yolov3-tinyu`, `yolov4`, `yolov5n`, `yolov5s`, `yolov5m`, `yolov5l`, `yolov5x`, `faster_rcnn`, `ssd`. | All | All (selects backend) |

---

## dataset

| Parameter | Meaning | Train | Infer |
|-----------|---------|-------|-------|
| **images** | Path to the directory of training/validation images. | All | — |
| **labels** | Path to the directory of label files (one `.txt` per image, YOLO format: `class_id x_center y_center width height` normalized 0–1). | All | — |
| **num_classes** | Number of **foreground** classes (excluding background). Used to build the detection head. | faster_rcnn, ssd | — |
| **names** | Optional. Map class index → name (e.g. `0: person`, `1: car`). Used in the generated data YAML for YOLO. | yolov3, yolov4, yolov5 | — |
| **nc** | Optional. Number of classes (for YOLO data.yaml). If omitted, names keys can imply it. | yolov3, yolov4, yolov5 | — |

---

## hyperparameters

### Common (all models)

| Parameter | Meaning | Train | Infer | Default |
|-----------|---------|-------|-------|---------|
| **epochs** | Number of training epochs. | All | — | YOLO: 100; faster_rcnn, ssd: 10 |
| **batch_size** | Training batch size. | All | — | YOLO: 16; faster_rcnn, ssd: 4 |
| **device** | Device to run on: `""` (auto), `"cuda"`, `"0"`, etc. | YOLO, faster_rcnn, ssd | — | `""` |

### YOLO (yolov3-tinyu, yolov4, yolov5n/s/m/l/x)

| Parameter | Meaning | Train | Infer | Default |
|-----------|---------|-------|-------|---------|
| **image_size** | Input size (height/width, e.g. 640). | YOLO | — | 640 |
| **conf_threshold** | Minimum confidence to keep a detection. | — | YOLO | 0.25 |
| **iou_threshold** | IoU threshold for NMS. | — | YOLO | 0.45 |
| **learning_rate** | Not used by YOLO backends (ignored). | — | — | — |

Any other keys under **hyperparameters** (e.g. `lr0`, `lrf`, `momentum`, `patience`) are passed through to Ultralytics `model.train()` for YOLO when training. See [Ultralytics train args](https://docs.ultralytics.com/usage/cfg/) for the full list.

### Faster R-CNN & SSD

| Parameter | Meaning | Train | Infer | Default |
|-----------|---------|-------|-------|---------|
| **learning_rate** | Optimizer learning rate. | faster_rcnn, ssd | — | faster_rcnn: 0.005; ssd: 0.001 |
| **conf_threshold** | Minimum confidence to keep a detection. | — | faster_rcnn, ssd | 0.5 |

---

## output

| Parameter | Meaning | Train | Infer |
|-----------|---------|-------|-------|
| **checkpoint_dir** | Directory where run folders are saved (e.g. `checkpoints`). | All | Used to resolve default **weights_path** when not provided. |
| **run_name** | Name of the current run (subfolder under checkpoint_dir). | All | Used to resolve default **weights_path** when not provided. |
| **save_best** | Whether to save best checkpoint (currently only validated as a key; backend behavior may vary). | All | — |

**Where weights are saved (train):**

- **YOLO:** `{checkpoint_dir}/{run_name}/weights/best.pt` (and `last.pt`).
- **faster_rcnn:** `{checkpoint_dir}/{run_name}/faster_rcnn.pt`.
- **ssd:** `{checkpoint_dir}/{run_name}/ssd300.pt`.

**Default weights path (infer)** when `weights_path` is not passed:

- **YOLO:** `{checkpoint_dir}/{run_name}/weights/best.pt`.
- **faster_rcnn:** `{checkpoint_dir}/{run_name}/faster_rcnn.pt`.
- **ssd:** `{checkpoint_dir}/{run_name}/ssd300.pt`.

---

## Summary by model

| Model | Train: key params | Infer: key params |
|-------|-------------------|--------------------|
| **yolov3-tinyu** | dataset (images, labels, names, nc), epochs, batch_size, image_size, device; + any Ultralytics train args | conf_threshold, iou_threshold |
| **yolov4** | Same as yolov3-tinyu | Same |
| **yolov5n/s/m/l/x** | Same as yolov3-tinyu | Same |
| **faster_rcnn** | dataset (images, labels, num_classes), epochs, batch_size, learning_rate, device | conf_threshold |
| **ssd** | dataset (images, labels, num_classes), epochs, batch_size, learning_rate, device | conf_threshold |

---

## Example (YOLO)

```yaml
model_name: yolov5n

dataset:
  images: data/train/images
  labels: data/train/labels
  names: { 0: person, 1: car }

hyperparameters:
  epochs: 100
  batch_size: 16
  image_size: 640
  device: ""
  conf_threshold: 0.25   # infer only
  iou_threshold: 0.45    # infer only

output:
  checkpoint_dir: checkpoints
  run_name: run
  save_best: true
```

## Example (Faster R-CNN / SSD)

```yaml
model_name: faster_rcnn

dataset:
  images: data/train/images
  labels: data/train/labels
  num_classes: 2

hyperparameters:
  epochs: 10
  batch_size: 4
  learning_rate: 0.005
  device: ""
  conf_threshold: 0.5   # infer only

output:
  checkpoint_dir: checkpoints
  run_name: run
  save_best: true
```

"""
Minimal train and infer for any YOLO model.
Usage: set CONFIG and (optionally) MODEL_NAME, then run:
  python train_and_infer_yolo.py

YOLO options: yolov3-tinyu, yolov4, yolov5n, yolov5s, yolov5m, yolov5l, yolov5x
"""

from object_detection import train, infer

CONFIG = "configs/object_detection_example.yaml"
MODEL_NAME = "yolov5n"  # change to any YOLO name above

# Synthetic dataset (generated earlier)
SYNTHETIC_IMAGES = "data/synthetic/train/images"
SYNTHETIC_LABELS = "data/synthetic/train/labels"
IMAGE_OR_DIR = SYNTHETIC_IMAGES  # infer on first image or whole dir

if __name__ == "__main__":
    dataset_override = {
        "images": SYNTHETIC_IMAGES,
        "labels": SYNTHETIC_LABELS,
        "names": {0: "rectangle", 1: "circle"},
    }
    weights_path = train(CONFIG, model_name=MODEL_NAME, dataset=dataset_override)
    print("Weights:", weights_path)

    predictions = infer(CONFIG, IMAGE_OR_DIR, weights_path=weights_path, model_name=MODEL_NAME)
    for i, pred in enumerate(predictions):
        print(f"Image {i}: {pred['boxes'].shape[0]} boxes")

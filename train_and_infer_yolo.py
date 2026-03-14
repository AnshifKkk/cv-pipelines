"""
Minimal train and infer for any YOLO model.
Usage: set CONFIG and (optionally) MODEL_NAME, then run:
  python train_and_infer_yolo.py

YOLO options: yolov3-tinyu, yolov4, yolov5n, yolov5s, yolov5m, yolov5l, yolov5x
"""

from object_detection import train, infer

CONFIG = "configs/patches_class_aware.yaml"
MODEL_NAME = "yolov5n"  # change to any YOLO name above

# Dataset paths come from CONFIG (no override = use config's train images/labels)
IMAGE_OR_DIR = "data/patches_class_aware/val/images"  # infer on val set after training

EPOCHS = 50

if __name__ == "__main__":
    weights_path = train(
        CONFIG,
        model_name=MODEL_NAME,
        hyperparameters={"epochs": EPOCHS},
    )
    print("Weights:", weights_path)

    predictions = infer(CONFIG, IMAGE_OR_DIR, weights_path=weights_path, model_name=MODEL_NAME)
    for i, pred in enumerate(predictions):
        print(f"Image {i}: {pred['boxes'].shape[0]} boxes")

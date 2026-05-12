"""Local image object detector using a pretrained Faster R-CNN.

Loads weights once on import. CPU-friendly: uses MobileNetV3 backbone by default
(much faster than ResNet50 on machines without a GPU); set BACKBONE=resnet50
to swap in the heavier model.
"""
from __future__ import annotations

import io
import os
from typing import List

import torch
from PIL import Image
from torchvision import transforms
from torchvision.models.detection import (
    fasterrcnn_mobilenet_v3_large_fpn,
    fasterrcnn_resnet50_fpn,
)

COCO_LABELS = [
    "__background__", "person", "bicycle", "car", "motorcycle", "airplane",
    "bus", "train", "truck", "boat", "traffic light", "fire hydrant", "N/A",
    "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse",
    "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "N/A", "backpack",
    "umbrella", "N/A", "N/A", "handbag", "tie", "suitcase", "frisbee", "skis",
    "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "N/A", "wine glass",
    "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich",
    "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
    "chair", "couch", "potted plant", "bed", "N/A", "dining table", "N/A",
    "N/A", "toilet", "N/A", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
    "N/A", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]


def _load_model() -> torch.nn.Module:
    backbone = os.environ.get("BACKBONE", "mobilenet").lower()
    if backbone == "resnet50":
        model = fasterrcnn_resnet50_fpn(weights="DEFAULT")
    else:
        model = fasterrcnn_mobilenet_v3_large_fpn(weights="DEFAULT")
    model.eval()
    return model


_MODEL: torch.nn.Module | None = None
_TO_TENSOR = transforms.ToTensor()


def get_model() -> torch.nn.Module:
    global _MODEL
    if _MODEL is None:
        _MODEL = _load_model()
    return _MODEL


def detect(image_bytes: bytes, threshold: float = 0.6) -> List[str]:
    """Run detection on raw image bytes; return deduplicated label names."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    tensor = _TO_TENSOR(img).unsqueeze(0)

    with torch.no_grad():
        preds = get_model()(tensor)[0]

    seen: List[str] = []
    for label_id, score in zip(preds["labels"].tolist(), preds["scores"].tolist()):
        if score < threshold:
            continue
        name = COCO_LABELS[label_id]
        if name == "N/A" or name == "__background__":
            continue
        if name not in seen:
            seen.append(name)
    return seen


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("usage: python detector.py <image-path> [threshold]")
        sys.exit(1)
    path = sys.argv[1]
    th = float(sys.argv[2]) if len(sys.argv) > 2 else 0.6
    with open(path, "rb") as fh:
        print(detect(fh.read(), threshold=th))

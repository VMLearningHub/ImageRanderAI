"""Image classifier — pretrained on ImageNet (1000 classes incl. lion, tiger, etc.).

Two modes:
  * pretrained (default): ResNet50 with ImageNet weights — answers "what is this?"
                          from 1000 common categories.
  * custom: load a fine-tuned checkpoint produced by train.py for your own classes.

Set env vars to switch:
    CUSTOM_CKPT=/path/to/checkpoint.pth  CUSTOM_LABELS=/path/to/labels.txt
"""
from __future__ import annotations

import io
import json
import os
from typing import List, Tuple

import torch
from PIL import Image
from torchvision import transforms
from torchvision.models import ResNet50_Weights, resnet50

_WEIGHTS = ResNet50_Weights.DEFAULT
_DEFAULT_LABELS: List[str] = list(_WEIGHTS.meta["categories"])
_PREPROCESS = _WEIGHTS.transforms()  # resize/crop/normalize matching the training recipe

_MODEL: torch.nn.Module | None = None
_LABELS: List[str] = _DEFAULT_LABELS


def _build_model() -> Tuple[torch.nn.Module, List[str]]:
    ckpt_path = os.environ.get("CUSTOM_CKPT")
    labels_path = os.environ.get("CUSTOM_LABELS")

    if ckpt_path and labels_path:
        with open(labels_path) as fh:
            labels = [line.strip() for line in fh if line.strip()]
        model = resnet50(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, len(labels))
        state = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(state)
        model.eval()
        return model, labels

    model = resnet50(weights=_WEIGHTS)
    model.eval()
    return model, _DEFAULT_LABELS


def get_model() -> torch.nn.Module:
    global _MODEL, _LABELS
    if _MODEL is None:
        _MODEL, _LABELS = _build_model()
    return _MODEL


def classify(image_bytes: bytes, top_k: int = 3) -> List[dict]:
    """Return the top-k predicted labels with confidence scores."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    tensor = _PREPROCESS(img).unsqueeze(0)

    with torch.no_grad():
        logits = get_model()(tensor)
        probs = torch.softmax(logits[0], dim=0)
    top_p, top_i = torch.topk(probs, min(top_k, len(_LABELS)))
    return [
        {"label": _LABELS[i.item()], "score": round(p.item(), 4)}
        for p, i in zip(top_p, top_i)
    ]


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("usage: python classifier.py <image-path> [top_k]")
        sys.exit(1)
    path = sys.argv[1]
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    with open(path, "rb") as fh:
        print(json.dumps(classify(fh.read(), top_k=k), indent=2))

"""Fine-tune ResNet50 on your own labeled images via transfer learning.

Expects this folder layout (one subfolder per class):

    data/train/<class_name>/*.jpg
    data/val/<class_name>/*.jpg

Strategy (transfer learning):
  * Load ResNet50 with ImageNet weights.
  * Freeze the convolutional backbone — it already knows general features
    (edges, textures, shapes) that transfer well to most image domains.
  * Replace the final fully-connected layer with a fresh head sized to
    your class count, and train ONLY that head. This is fast on CPU.

Run:
    .venv/bin/python train.py --data-dir data --epochs 5 --batch-size 8 \
        --out checkpoints/custom.pth

The resulting checkpoint + labels file plug into classifier.py via env vars:
    CUSTOM_CKPT=checkpoints/custom.pth CUSTOM_LABELS=checkpoints/custom.labels.txt \
        .venv/bin/uvicorn server:app
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torchvision.models import ResNet50_Weights, resnet50


def build_dataloaders(data_dir: Path, batch_size: int) -> tuple[DataLoader, DataLoader, list[str]]:
    weights = ResNet50_Weights.DEFAULT
    base_tf = weights.transforms()

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=base_tf.mean, std=base_tf.std),
    ])
    val_tf = base_tf

    train_ds = ImageFolder(data_dir / "train", transform=train_tf)
    val_ds = ImageFolder(data_dir / "val", transform=val_tf)

    if train_ds.classes != val_ds.classes:
        raise RuntimeError(
            f"train and val class folders differ: {train_ds.classes} vs {val_ds.classes}"
        )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader, train_ds.classes


def build_model(num_classes: int) -> nn.Module:
    model = resnet50(weights=ResNet50_Weights.DEFAULT)
    # Freeze the backbone — only the new classification head will be trained.
    for p in model.parameters():
        p.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    criterion = nn.CrossEntropyLoss(reduction="sum")
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        logits = model(imgs)
        loss_sum += criterion(logits, labels).item()
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    return loss_sum / max(total, 1), correct / max(total, 1)


def train(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels_path = out_path.with_suffix(".labels.txt")

    device = torch.device("cpu")
    train_loader, val_loader, classes = build_dataloaders(data_dir, args.batch_size)
    print(f"classes: {classes}")
    print(f"train batches: {len(train_loader)}  val batches: {len(val_loader)}")

    model = build_model(num_classes=len(classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.fc.parameters(), lr=args.lr)

    best_val = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running_loss, seen = 0.0, 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * labels.size(0)
            seen += labels.size(0)

        train_loss = running_loss / max(seen, 1)
        val_loss, val_acc = evaluate(model, val_loader, device)
        dt = time.time() - t0
        print(
            f"epoch {epoch}/{args.epochs}  "
            f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
            f"val_acc={val_acc:.3f}  ({dt:.1f}s)"
        )

        if val_acc >= best_val:
            best_val = val_acc
            torch.save(model.state_dict(), out_path)
            labels_path.write_text("\n".join(classes) + "\n")
            print(f"  ↳ saved {out_path} (val_acc={val_acc:.3f})")

    print(f"\ndone. best val_acc={best_val:.3f}")
    print(f"checkpoint: {out_path}")
    print(f"labels:     {labels_path}")
    print("\nserve with:")
    print(f"  CUSTOM_CKPT={out_path} CUSTOM_LABELS={labels_path} \\")
    print(f"      .venv/bin/uvicorn server:app --host 0.0.0.0 --port 8000")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--out", default="checkpoints/custom.pth")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())

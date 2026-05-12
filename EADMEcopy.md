# ImageRanderAI

Fully local image AI service. Two endpoints, both running on CPU with no cloud calls:

| Endpoint | Model | Use it for |
|---|---|---|
| `POST /detect` | Faster R-CNN on COCO (80 classes) | "What objects are in this photo?" Multi-object boxes. |
| `POST /classify` | ResNet50 on ImageNet (1000 classes) | "What *is* this?" Single dominant subject (lion, tiger, etc.) |
| `POST /extract-text` | EasyOCR (PyTorch) | "What text is in this image?" Returns lines, bounding boxes, confidence. |

## Quickstart

```bash
# one-time setup (CPU build of PyTorch)
python3 -m venv --without-pip .venv
curl -fsSL https://bootstrap.pypa.io/get-pip.py | .venv/bin/python -
.venv/bin/pip install -r requirements.txt

# CLI tests
.venv/bin/python detector.py   samples/test.jpg     # → ['person', 'tie']
.venv/bin/python classifier.py samples/lion.jpg     # → [{'label': 'lion', ...}]

# serve the API
.venv/bin/uvicorn server:app --host 0.0.0.0 --port 8000

# call it
curl -X POST -F "file=@samples/lion.jpg" http://localhost:8000/classify
# → {"predictions":[{"label":"lion","score":0.36}, ...]}

curl -X POST -F "file=@samples/image.png" http://localhost:8000/extract-text
# → {"lines":[{"text":"Hello","bbox":[10,20,80,45],"confidence":0.98}, ...],
#    "full_text":"Hello\n...", "languages":["en"]}
```

> **OCR languages.** `/extract-text` defaults to English. Override per-request
> with `?langs=en,hi` or globally via the `OCR_LANGS` env var. The reader is
> rebuilt when the language set changes, so stick to one set per server run for
> best latency.

---

## Option A — Zero-training pretrained classifier (works now)

`/classify` ships with ResNet50 pretrained on ImageNet. It already recognizes **1000 categories** including `lion`, `tiger`, `giant panda`, `golden retriever`, `pizza`, `mountain bike`, etc. No labeled data and no training needed.

Just POST an image:

```bash
curl -X POST -F "file=@my_lion.jpg" http://localhost:8000/classify?top_k=3
```

Response:
```json
{"predictions": [
  {"label": "lion",   "score": 0.358},
  {"label": "cougar", "score": 0.003},
  {"label": "hyena",  "score": 0.002}
]}
```

---

## Option B — Manually train on your own classes

Use this when ImageNet doesn't have the labels you want (e.g. "my dog Bruno" vs "neighbor's dog"), or when you want to *learn how training actually works*.

### 1. Collect and label data

Drop images into class-named folders. **The folder name is the label.**

```
data/
├── train/
│   ├── lion/    img01.jpg img02.jpg ... (50+ recommended)
│   └── tiger/   img01.jpg img02.jpg ...
└── val/
    ├── lion/    a few held-out images
    └── tiger/
```

See [data/README.md](data/README.md) for sourcing ideas and dataset-size guidance.

### 2. Run training

```bash
.venv/bin/python train.py --data-dir data --epochs 5 --batch-size 8
```

What this does:
1. Loads ResNet50 with ImageNet weights.
2. **Freezes** the convolutional backbone (keeps the general image-recognition features).
3. Replaces the final layer with a new head sized to *your* classes.
4. Trains only the new head — fast even on CPU.
5. Saves the best checkpoint to `checkpoints/custom.pth` + `checkpoints/custom.labels.txt`.

Sample output:
```
classes: ['lion', 'tiger']
train batches: 13  val batches: 3
epoch 1/5  train_loss=0.642  val_loss=0.401  val_acc=0.857  (94.3s)
epoch 2/5  train_loss=0.388  val_loss=0.291  val_acc=0.929  (92.1s)
...
```

### 3. Serve your custom model

Point the server at the checkpoint with env vars:

```bash
CUSTOM_CKPT=checkpoints/custom.pth \
CUSTOM_LABELS=checkpoints/custom.labels.txt \
    .venv/bin/uvicorn server:app --host 0.0.0.0 --port 8000

curl -X POST -F "file=@some_lion.jpg" http://localhost:8000/classify
# → {"predictions":[{"label":"lion","score":0.97}, ...]}
```

Now `/classify` returns only labels from *your* dataset, not ImageNet's 1000.

---

## How the pieces map to the 6-stage pipeline

| Stage | Where |
|---|---|
| 1. Data collection | `data/train/<class>/`, `data/val/<class>/` |
| 2. Preprocessing | `ResNet50_Weights.DEFAULT.transforms()` in [classifier.py:24](classifier.py#L24); augmentation in [train.py:36-43](train.py#L36-L43) |
| 3. Architecture | Pretrained ResNet50 backbone + new linear head in [train.py:60-65](train.py#L60-L65) |
| 4. Training loop | [train.py:80-118](train.py#L80-L118) — forward / loss / backward / optimizer step |
| 5. Evaluation | `evaluate()` in [train.py:67-78](train.py#L67-L78) — val loss + accuracy each epoch |
| 6. Deployment | [server.py](server.py) `/classify` endpoint, loads `CUSTOM_CKPT` if set |

## Tuning

| Knob | Where | Effect |
|---|---|---|
| `--epochs` | `train.py` | More epochs = lower training loss, but can overfit |
| `--batch-size` | `train.py` | Larger = more stable gradients, more memory |
| `--lr` (1e-3 default) | `train.py` | Lower if loss is unstable, higher if learning is too slow |
| `top_k` query param | `/classify` | How many candidates to return |
| `threshold` query param | `/detect` | Confidence cutoff for bounding boxes |
| `BACKBONE=resnet50` env | `/detect` only | Heavier detector backbone (slower, more accurate) |

## Files

```
detector.py          # COCO object detection (Faster R-CNN)
classifier.py        # ImageNet classification + custom-ckpt support
ocr.py               # EasyOCR text extraction
train.py             # Transfer-learning script
server.py            # FastAPI: /detect, /classify, /extract-text
data/                # Your labeled images (you provide)
checkpoints/         # Saved model weights (output of train.py)
samples/             # Demo images
requirements.txt
```

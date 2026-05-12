# ImageRanderAI with image to text

Fully local image AI service. Three endpoints, all running on CPU with no cloud calls:

| Endpoint | Model | Use it for |
|---|---|---|
| `POST /detect` | Faster R-CNN on COCO (80 classes) | "What objects are in this photo?" Multi-object boxes. |
| `POST /classify` | ResNet50 on ImageNet (1000 classes) | "What *is* this?" Single dominant subject (lion, tiger, etc.) |
| `POST /extract-text` | EasyOCR (PyTorch) | "What text is in this image?" Returns lines, bounding boxes, confidence. |

## Hardware requirements

Designed to run **entirely on CPU** — no NVIDIA GPU, CUDA, or accelerator needed. Everything below has been validated on a typical developer laptop.

| Resource | Minimum | Recommended | Notes |
|---|---|---|---|
| CPU | x86_64, 2 cores, AVX2 | 4+ cores | PyTorch CPU wheels use AVX2; pre-2013 CPUs may not work. ARM (Apple Silicon / Raspberry Pi 4) works but is slower. |
| RAM | 4 GB free | 8 GB free | All three models loaded simultaneously at startup use ~2.5 GB resident. |
| Disk | 3 GB | 5 GB | venv (~1.5 GB) + cached weights (~600 MB) + room for sample/training data. |
| GPU | none | none | A CUDA GPU is **not** used even if present; the CPU build of torch is installed via `--index-url https://download.pytorch.org/whl/cpu`. |
| OS | Ubuntu 20.04+ / Windows 10+ / macOS 12+ | latest LTS | Any Linux distro with glibc ≥ 2.31 works. |
| Python | 3.10 | 3.12 | Matches the version PyTorch publishes CPU wheels for. |
| Network | only for first install | offline after | After `pip install` + first model download, the service is fully offline. |

### Expected CPU latency per request

Rough numbers from a 4-core laptop CPU (no GPU). First call after server start is slower because weights load lazily; the server pre-warms in [server.py](server.py) startup to avoid this.

| Endpoint | Model | Cold start | Warm request |
|---|---|---|---|
| `/detect` | Faster R-CNN MobileNetV3 *(default)* | ~3 s | 0.4 – 1.5 s |
| `/detect` | Faster R-CNN ResNet50 *(`BACKBONE=resnet50`)* | ~6 s | 2 – 6 s |
| `/classify` | ResNet50 | ~2 s | 0.2 – 0.8 s |
| `/extract-text` | EasyOCR (English) | ~5 s | 1 – 5 s (scales with text density) |

If you're routinely processing >1 image/sec, you'll want either a GPU (not supported by this repo's requirements pin) or one of the lighter MobileNet/EfficientNet variants.

---

## Setup

**Requirements:** Python 3.10+ and ~3 GB of free disk for the model weights (PyTorch CPU build + EasyOCR + torchvision).

### Ubuntu / Linux

```bash
# 1. system deps (only if missing)
sudo apt update
sudo apt install -y python3 python3-venv python3-pip git curl

# 2. clone + enter
git clone <your-repo-url> ImageRanderAI
cd ImageRanderAI

# 3. virtualenv + install (CPU build of PyTorch)
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

> **If `python3 -m venv .venv` fails with "ensurepip is not available"**, your distro shipped venv without pip. Workaround:
> ```bash
> python3 -m venv --without-pip .venv
> curl -fsSL https://bootstrap.pypa.io/get-pip.py | .venv/bin/python -
> .venv/bin/pip install -r requirements.txt
> ```

### Windows (PowerShell)

```powershell
# 1. install Python from https://www.python.org/downloads/windows/
#    (tick "Add python.exe to PATH"), or via winget:
winget install Python.Python.3.12

# 2. clone + enter
git clone <your-repo-url> ImageRanderAI
cd ImageRanderAI

# 3. virtualenv + install
py -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\pip install -r requirements.txt
```

> **Long-path errors during pip install** (rare on Windows): enable long paths once with an Admin PowerShell:
> ```powershell
> New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" `
>   -Name "LongPathsEnabled" -Value 1 -PropertyType DWord -Force
> ```

> **First run downloads weights** (~600 MB total): torchvision pretrained nets to `~/.cache/torch/hub/` and EasyOCR to `~/.EasyOCR/`. Subsequent runs are offline.

---

## Quickstart

Run from the project root, after [Setup](#setup).

**Linux / macOS:**

```bash
# CLI smoke tests
.venv/bin/python detector.py   samples/test.jpg      # → ['person', 'tie']
.venv/bin/python classifier.py samples/lion.jpg      # → [{'label': 'lion', ...}]
.venv/bin/python ocr.py        samples/image.png     # → {"lines": [...], "full_text": "...", ...}

# serve the API
.venv/bin/uvicorn server:app --host 0.0.0.0 --port 8000
```

**Windows (PowerShell):**

```powershell
# CLI smoke tests
.\.venv\Scripts\python detector.py   samples\test.jpg
.\.venv\Scripts\python classifier.py samples\lion.jpg
.\.venv\Scripts\python ocr.py        samples\image.png

# serve the API
.\.venv\Scripts\uvicorn server:app --host 0.0.0.0 --port 8000
```

Then call it (same on both platforms — `curl` ships with Windows 10/11):

```bash
curl -X POST -F "file=@samples/lion.jpg"  http://localhost:8000/classify
curl -X POST -F "file=@samples/test.jpg"  http://localhost:8000/detect
curl -X POST -F "file=@samples/image.png" http://localhost:8000/extract-text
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

## Image-to-text — `/extract-text` (OCR)

`/extract-text` runs EasyOCR (pure PyTorch, pretrained) and returns every text line it finds along with a bounding box and a confidence score. No training, no cloud — weights download once to `~/.EasyOCR/` (~64MB) and inference runs locally on CPU.

```bash
curl -X POST -F "file=@my_screenshot.png" http://localhost:8000/extract-text
```

Response:
```json
{
  "lines": [
    {"text": "Hello world", "bbox": [12, 34, 250, 78], "confidence": 0.987},
    {"text": "Line two",    "bbox": [12, 90, 180, 130], "confidence": 0.954}
  ],
  "full_text": "Hello world\nLine two",
  "languages": ["en"]
}
```

- `bbox` is `[x1, y1, x2, y2]` in pixels — top-left and bottom-right corners.
- `full_text` joins every line with `\n`, in the order EasyOCR returned them.
- Default language is English. Switch per-request with `?langs=en,hi` or globally with the `OCR_LANGS` env var.

> **Heads up.** The reader is rebuilt when the language set changes, which costs a few seconds. For best latency, pick one language set per server run.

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
| `langs` query param | `/extract-text` | OCR languages, comma-separated (e.g. `en,hi`) |
| `OCR_LANGS` env | `/extract-text` only | Default OCR languages for the whole server |

## Files

```
ImageRanderAI/
├── server.py              # FastAPI app: /detect, /classify, /extract-text
├── detector.py            # COCO object detection (Faster R-CNN, MobileNetV3 / ResNet50)
├── classifier.py          # ImageNet classification + custom-ckpt support
├── ocr.py                 # EasyOCR text extraction (PyTorch, CPU)
├── train.py               # Transfer-learning script for /classify
├── requirements.txt       # Python deps (CPU-only torch, fastapi, easyocr, …)
├── README.md
│
├── samples/               # Demo images for CLI + curl tests
│   ├── lion.jpg
│   ├── test.jpg
│   ├── image.png
│   ├── Screenshot.png
│   └── gbl00f.png
│
├── data/                  # Your training data (used only by train.py)
│   ├── fetch.py           # Helper to bulk-download images per class
│   ├── README.md
│   ├── train/<class>/…    # Training images, one folder per label
│   └── val/<class>/…      # Held-out validation images
│
└── checkpoints/           # Output of train.py — fine-tuned weights
    ├── custom.pth         # Model state_dict
    └── custom.labels.txt  # One class name per line
```

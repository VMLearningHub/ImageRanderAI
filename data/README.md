# Training data layout

Drop your labeled images here in this folder structure — one subfolder per class.

```
data/
├── train/
│   ├── lion/    ← put lion images here (jpg/png)
│   │   ├── 001.jpg
│   │   ├── 002.jpg
│   │   └── ...
│   ├── tiger/
│   └── <your-class>/
└── val/         ← same class names, different images (~15-20% of your data)
    ├── lion/
    ├── tiger/
    └── <your-class>/
```

## How much data?

| Images per class | Result |
|---|---|
| 10 | Toy demo only — will overfit hard |
| 50–100 | Workable baseline for distinct classes |
| 500+ | Real accuracy |

The folder name **is** the label. `data/train/lion/anything.jpg` becomes class `lion`.

## Where to get images

- **Bulk-download from search engines**: run `data/fetch.py` (see below)
- Public datasets: ImageNet, iNaturalist, Open Images
- Your own phone photos

### Bulk download via `data/fetch.py`

Scrapes Bing/Google/Baidu image search via [icrawler](https://github.com/hellock/icrawler) — no API keys.

```bash
# 200 lion images → data/train/lion/
.venv/bin/python data/fetch.py --query lion --count 200

# multiple classes in one go, with a 20% val split
.venv/bin/python data/fetch.py \
    --query lion --query tiger \
    --count 300 --val-split 0.2
```

If a search query differs from the folder name (e.g. `"bengal tiger"` → `tiger/`),
pair `--query` with `--class-name`. Pass `--clean` to wipe a class folder before
re-downloading. Bing is the default engine; switch with `--engine google|baidu`
if you hit rate limits.

After loading data, run `python train.py` from the project root.

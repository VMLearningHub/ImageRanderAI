"""Bulk-download images from search engines into data/<split>/<class>/.

Uses icrawler (Bing by default — no API key needed) and writes files directly
into the folder layout that train.py expects.

Examples:
    # download 200 lion images into data/train/lion/
    .venv/bin/python data/fetch.py --query lion --count 200

    # different class name vs. search query, plus a 20% val split
    .venv/bin/python data/fetch.py --query "bengal tiger" --class-name tiger \\
        --count 300 --val-split 0.2

    # multiple classes in one go
    .venv/bin/python data/fetch.py --query lion --query tiger --count 200

Notes:
  * Files land in data/train/<class>/ as 000001.jpg, 000002.jpg, ...
  * Re-running appends; pass --clean to wipe the class folder first.
  * Bing tends to be the most permissive of the icrawler backends. Use
    --engine google or --engine baidu if Bing rate-limits you.
"""
from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

from icrawler.builtin import BaiduImageCrawler, BingImageCrawler, GoogleImageCrawler

ENGINES = {
    "bing": BingImageCrawler,
    "google": GoogleImageCrawler,
    "baidu": BaiduImageCrawler,
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def slugify(name: str) -> str:
    return "_".join(name.lower().split())


def download(query: str, class_name: str, count: int, engine: str, data_root: Path,
             clean: bool, threads: int) -> Path:
    train_dir = data_root / "train" / class_name
    if clean and train_dir.exists():
        shutil.rmtree(train_dir)
    train_dir.mkdir(parents=True, exist_ok=True)

    crawler_cls = ENGINES[engine]
    crawler = crawler_cls(
        storage={"root_dir": str(train_dir)},
        downloader_threads=threads,
        feeder_threads=1,
        parser_threads=1,
    )
    # min_size filters out tiny thumbnails that hurt training.
    crawler.crawl(keyword=query, max_num=count, min_size=(200, 200))
    return train_dir


def split_val(train_dir: Path, val_dir: Path, fraction: float, seed: int) -> int:
    val_dir.mkdir(parents=True, exist_ok=True)
    files = [p for p in train_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS]
    rng = random.Random(seed)
    rng.shuffle(files)
    n_val = int(len(files) * fraction)
    for p in files[:n_val]:
        p.rename(val_dir / p.name)
    return n_val


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--query", action="append", required=True,
                   help="search query (repeatable for multiple classes)")
    p.add_argument("--class-name", action="append", default=None,
                   help="folder name per query (defaults to slugified query)")
    p.add_argument("--count", type=int, default=200, help="images per class")
    p.add_argument("--engine", choices=list(ENGINES), default="bing")
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--val-split", type=float, default=0.0,
                   help="fraction of downloads to move into data/val/<class>/ (e.g. 0.2)")
    p.add_argument("--clean", action="store_true", help="wipe existing class folder before downloading")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    class_names = args.class_name or [None] * len(args.query)
    if len(class_names) != len(args.query):
        raise SystemExit("--class-name must be passed the same number of times as --query (or omitted)")

    for query, class_name in zip(args.query, class_names):
        class_name = class_name or slugify(query)
        print(f"\n=== {query!r} → data/train/{class_name}/ (target {args.count}) ===")
        train_dir = download(
            query=query,
            class_name=class_name,
            count=args.count,
            engine=args.engine,
            data_root=args.data_root,
            clean=args.clean,
            threads=args.threads,
        )
        got = sum(1 for p in train_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        print(f"  downloaded: {got} files")

        if args.val_split > 0:
            val_dir = args.data_root / "val" / class_name
            n_val = split_val(train_dir, val_dir, args.val_split, args.seed)
            print(f"  moved {n_val} files → {val_dir}")


if __name__ == "__main__":
    main()

"""Local image OCR using a pretrained EasyOCR reader.

Loads weights once per language set. CPU-only: EasyOCR ships pretrained detection
and recognition models; first call downloads ~64MB into ~/.EasyOCR/.

Languages default to English. Override with:
    * env var:    OCR_LANGS=en,hi
    * per call:   extract_text(bytes, langs="en,hi")
"""
from __future__ import annotations

import io
import json
import os
from typing import Optional

import easyocr
import numpy as np
from PIL import Image

_READER: Optional[easyocr.Reader] = None
_LANGS: Optional[tuple[str, ...]] = None


def _parse_langs(spec: Optional[str]) -> tuple[str, ...]:
    raw = (spec or os.environ.get("OCR_LANGS") or "en").strip()
    parts = tuple(s.strip() for s in raw.split(",") if s.strip())
    return parts or ("en",)


def get_model(langs: tuple[str, ...] = ("en",)) -> easyocr.Reader:
    global _READER, _LANGS
    if _READER is None or _LANGS != langs:
        _READER = easyocr.Reader(list(langs), gpu=False)
        _LANGS = langs
    return _READER


def extract_text(image_bytes: bytes, langs: Optional[str] = None) -> dict:
    """Run OCR on raw image bytes; return lines + boxes + confidences."""
    langs_t = _parse_langs(langs)
    img = np.array(Image.open(io.BytesIO(image_bytes)).convert("RGB"))
    reader = get_model(langs_t)
    results = reader.readtext(img)

    lines = []
    for bbox, text, conf in results:
        xs = [int(p[0]) for p in bbox]
        ys = [int(p[1]) for p in bbox]
        lines.append({
            "text": text,
            "bbox": [min(xs), min(ys), max(xs), max(ys)],
            "confidence": round(float(conf), 4),
        })

    return {
        "lines": lines,
        "full_text": "\n".join(line["text"] for line in lines),
        "languages": list(langs_t),
    }


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("usage: python ocr.py <image-path> [langs]")
        sys.exit(1)
    path = sys.argv[1]
    lang_arg = sys.argv[2] if len(sys.argv) > 2 else None
    with open(path, "rb") as fh:
        print(json.dumps(extract_text(fh.read(), langs=lang_arg), indent=2))

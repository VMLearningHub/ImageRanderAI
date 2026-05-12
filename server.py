"""FastAPI server: POST an image to /detect, get back a JSON array of labels."""
from __future__ import annotations

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from classifier import classify, get_model as get_classifier
from detector import detect, get_model as get_detector
from ocr import extract_text, get_model as get_ocr

app = FastAPI(title="ImageRanderAI", version="0.3.0")


@app.on_event("startup")
def warm_up() -> None:
    get_detector()
    get_classifier()
    get_ocr()


@app.get("/")
def root() -> dict:
    return {
        "service": "ImageRanderAI",
        "endpoints": {
            "POST /detect": "object detection (COCO, 80 classes) — multi-object",
            "POST /classify": "image classification (ImageNet, 1000 classes) — single object",
            "POST /extract-text": "OCR text extraction (EasyOCR) — lines + boxes + confidence",
        },
    }


def _require_image(file: UploadFile) -> None:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="upload must be an image/*")


@app.post("/detect")
async def detect_endpoint(
    file: UploadFile = File(...),
    threshold: float = 0.6,
) -> JSONResponse:
    _require_image(file)
    data = await file.read()
    try:
        objects = detect(data, threshold=threshold)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"failed to process image: {e}")
    return JSONResponse({"objects": objects, "threshold": threshold})


@app.post("/classify")
async def classify_endpoint(
    file: UploadFile = File(...),
    top_k: int = 3,
) -> JSONResponse:
    _require_image(file)
    data = await file.read()
    try:
        predictions = classify(data, top_k=top_k)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"failed to process image: {e}")
    return JSONResponse({"predictions": predictions})


@app.post("/extract-text")
async def extract_text_endpoint(
    file: UploadFile = File(...),
    langs: str | None = None,
) -> JSONResponse:
    _require_image(file)
    data = await file.read()
    try:
        result = extract_text(data, langs=langs)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"failed to process image: {e}")
    return JSONResponse(result)

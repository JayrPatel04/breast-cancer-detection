"""REST API for programmatic inference.

uvicorn api.main:app --port 8000      → docs at http://localhost:8000/docs
"""

from __future__ import annotations

import base64
import io
import os
import sys
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bcd import __version__  # noqa: E402
from bcd.serving.predictor import Predictor  # noqa: E402

app = FastAPI(
    title="Breast Cancer Detection API",
    version=__version__,
    description="Benign vs. malignant classification of breast histopathology images "
    "(ResNet50 transfer learning, with Random Forest / SVM baselines and Grad-CAM).",
)
_predictor: Predictor | None = None


def predictor() -> Predictor:
    global _predictor
    if _predictor is None:
        _predictor = Predictor(
            os.environ.get("BCD_ARTIFACTS", ROOT / "artifacts"), os.environ.get("BCD_REPORTS", ROOT / "reports")
        )
    return _predictor


class PredictionOut(BaseModel):
    model: str
    label: Literal["benign", "malignant"]
    probability_malignant: float
    confidence: float
    threshold: float
    latency_ms: float


class PredictResponse(BaseModel):
    filename: str
    predictions: list[PredictionOut]
    gradcam_png_base64: str | None = None


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "models": predictor().available, "device": str(predictor().device)}


@app.post("/predict", response_model=PredictResponse)
async def predict(
    file: UploadFile = File(..., description="Histopathology image (PNG/JPG/TIFF)"),
    model: Literal["resnet50", "random_forest", "svm", "all"] = Query("resnet50"),
    gradcam: bool = Query(False, description="Include a Grad-CAM overlay (ResNet50 only)"),
) -> PredictResponse:
    p = predictor()
    try:
        image = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except UnidentifiedImageError as exc:
        raise HTTPException(415, "File is not a readable image") from exc
    if model != "all" and model not in p.available:
        raise HTTPException(503, f"Model '{model}' is not trained. Available: {p.available}")

    if model == "all":
        preds = p.predict_all(image)
    elif model == "resnet50":
        preds = [p.predict_cnn(image)]
    else:
        preds = [p.predict_baseline(model, image)]

    cam_b64 = None
    if gradcam and "resnet50" in p.available:
        ov, _ = p.explain(image)
        buf = io.BytesIO()
        ov.save(buf, format="PNG")
        cam_b64 = base64.b64encode(buf.getvalue()).decode()
    return PredictResponse(
        filename=file.filename or "upload",
        predictions=[PredictionOut(**x.to_dict()) for x in preds],
        gradcam_png_base64=cam_b64,
    )

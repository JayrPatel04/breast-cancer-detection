"""Inference facade used by the web app and the REST API."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import torch
from PIL import Image

from bcd.data.dataset import eval_transforms
from bcd.explain.gradcam import GradCAM, overlay
from bcd.features.handcrafted import extract
from bcd.models.resnet import load_checkpoint
from bcd.utils import read_json

CLASSES = ["benign", "malignant"]


@dataclass
class Prediction:
    model: str
    label: str
    probability_malignant: float
    threshold: float
    latency_ms: float

    def to_dict(self) -> dict:
        return self.__dict__ | {"confidence": self.confidence}

    @property
    def confidence(self) -> float:
        p = self.probability_malignant
        return p if self.label == "malignant" else 1 - p


class Predictor:
    """Loads whichever trained models exist under `artifacts/models`."""

    def __init__(
        self, artifacts_dir: str | Path = "artifacts", reports_dir: str | Path = "reports", device: str | None = None
    ) -> None:
        self.dir = Path(artifacts_dir) / "models"
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.thresholds = self._thresholds(Path(reports_dir) / "metrics.json")
        self.cnn = None
        self._cam = None
        ckpt = next((p for p in (self.dir / "resnet50_best.pt", self.dir / "resnet50_fp16.pt") if p.exists()), None)
        if ckpt is not None:
            self.cnn, meta = load_checkpoint(ckpt, self.device)
            self.resize = meta.get("resize", 256)
            self.tf = eval_transforms(meta.get("image_size", 224), self.resize)
            self._cam = GradCAM(self.cnn, self.cnn.gradcam_layer)
        self.baselines = {
            name: joblib.load(self.dir / f"{name}.joblib")
            for name in ("random_forest", "svm")
            if (self.dir / f"{name}.joblib").exists()
        }

    @staticmethod
    def _thresholds(path: Path) -> dict[str, float]:
        try:
            return {k: v["threshold"] for k, v in read_json(path)["models"].items()}
        except (FileNotFoundError, KeyError):
            return {}

    @property
    def available(self) -> list[str]:
        return (["resnet50"] if self.cnn is not None else []) + list(self.baselines)

    def _result(self, name: str, prob: float, t0: float) -> Prediction:
        thr = self.thresholds.get(name, 0.5)
        return Prediction(name, CLASSES[int(prob >= thr)], float(prob), thr, (time.perf_counter() - t0) * 1000)

    @torch.no_grad()
    def predict_cnn(self, image: Image.Image) -> Prediction:
        if self.cnn is None:
            raise RuntimeError("ResNet50 checkpoint not found — run `make train` first.")
        t0 = time.perf_counter()
        x = self.tf(image.convert("RGB")).unsqueeze(0).to(self.device)
        views = [x, torch.flip(x, [-1]), torch.flip(x, [-2]), torch.rot90(x, 1, (-2, -1))]
        prob = torch.stack([torch.softmax(self.cnn(v), 1)[0, 1] for v in views]).mean().item()
        return self._result("resnet50", prob, t0)

    def predict_baseline(self, name: str, image: Image.Image, size=(230, 350)) -> Prediction:
        t0 = time.perf_counter()
        rgb = np.asarray(image.convert("RGB").resize((size[1], size[0]), Image.BILINEAR))
        prob = float(self.baselines[name].predict_proba(extract(rgb)[None])[0, 1])
        return self._result(name, prob, t0)

    def predict_all(self, image: Image.Image) -> list[Prediction]:
        out = [self.predict_cnn(image)] if self.cnn is not None else []
        return out + [self.predict_baseline(n, image) for n in self.baselines]

    def model_view(self, image: Image.Image) -> Image.Image:
        """The resized centre crop the CNN actually classifies (for display next to Grad-CAM)."""
        side = self.tf.transforms[2].size[0]
        w, h = image.size
        scale = self.resize / min(w, h)
        rw, rh = round(w * scale), round(h * scale)
        left, top = (rw - side) // 2, (rh - side) // 2
        return image.convert("RGB").resize((rw, rh), Image.BILINEAR).crop((left, top, left + side, top + side))

    def explain(self, image: Image.Image, alpha: float = 0.45) -> tuple[Image.Image, np.ndarray]:
        """Grad-CAM for the malignant class, overlaid on the crop the CNN sees."""
        if self._cam is None:
            raise RuntimeError("ResNet50 checkpoint not found.")
        x = self.tf(image.convert("RGB")).unsqueeze(0).to(self.device)
        cam = self._cam(x, target=1)
        return overlay(self.model_view(image), cam, alpha), cam

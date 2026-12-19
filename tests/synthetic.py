"""Tiny synthetic BreakHis-style dataset for fast, offline tests.

Images are procedurally drawn "tissue" (pink stroma with purple nuclei); malignant patients
get denser, larger, darker nuclei so the pipeline has a learnable signal. File and folder
names follow the real BreakHis convention so the real indexing code is exercised.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

BENIGN = ["A", "F", "PT", "TA"]
MALIGNANT = ["DC", "LC", "MC", "PC"]


def draw_tissue(rng: np.random.Generator, malignant: bool, size=(96, 64)) -> Image.Image:
    w, h = size
    base = np.array([236, 200, 220]) + rng.normal(0, 6, 3)
    img = Image.new("RGB", size, tuple(int(c) for c in base.clip(0, 255)))
    d = ImageDraw.Draw(img)
    n = rng.integers(40, 60) if malignant else rng.integers(8, 16)
    r_lo, r_hi = (3, 6) if malignant else (1, 3)
    for _ in range(n):
        x, y = rng.integers(0, w), rng.integers(0, h)
        r = rng.integers(r_lo, r_hi + 1)
        shade = rng.integers(60, 110) if malignant else rng.integers(120, 170)
        d.ellipse([x - r, y - r, x + r, y + r], fill=(shade, int(shade * 0.6), shade + 60))
    return img.filter(ImageFilter.GaussianBlur(0.6))


def make_dataset(root: Path, patients_per_class: int = 8, images_per_patient: int = 6, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    base = root / "BreaKHis_v1" / "histology_slides" / "breast"
    pid = 1000
    for cls, subtypes, code in (("benign", BENIGN, "B"), ("malignant", MALIGNANT, "M")):
        for i in range(patients_per_class):
            st = subtypes[i % len(subtypes)]
            pid += 1
            patient = f"14-{pid}"
            for mag in ("40", "100"):
                folder = base / cls / "SOB" / st / f"SOB_{code}_{st}_{patient}" / f"{mag}X"
                folder.mkdir(parents=True, exist_ok=True)
                for k in range(1, images_per_patient + 1):
                    draw_tissue(rng, cls == "malignant").save(folder / f"SOB_{code}_{st}-{patient}-{mag}-{k:03d}.png")
    return root / "BreaKHis_v1"

"""Handcrafted histopathology features for the traditional ML baselines.

Implemented from scratch on top of scikit-image. The 131-dimensional feature vector combines
the three families classic histopathology CAD systems rely on:

* **Colour**      — HSV histograms and RGB moments (staining intensity / distribution)
* **Stain**       — colour-deconvolved Haematoxylin & Eosin channel statistics
                    (haematoxylin marks nuclei: density and darkness rise in carcinoma)
* **Texture**     — GLCM / Haralick statistics at several distances and angles, and
                    rotation-invariant uniform LBP histograms at two radii
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image
from skimage.color import rgb2gray, rgb2hed, rgb2hsv
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from skimage.util import img_as_ubyte

GLCM_PROPS = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM")
GLCM_DISTANCES = (1, 3, 5)
GLCM_ANGLES = (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
LBP_CONFIGS = ((8, 1), (16, 2))
HSV_BINS = 16


def feature_names() -> list[str]:
    names = [f"hsv_{c}_{i}" for c in "hsv" for i in range(HSV_BINS)]
    names += [f"rgb_{c}_{s}" for c in "rgb" for s in ("mean", "std", "skew")]
    names += [f"hed_{c}_{s}" for c in "he" for s in ("mean", "std", "p10", "p50", "p90")]
    names += [f"glcm_{p}_d{d}_{s}" for p in GLCM_PROPS for d in GLCM_DISTANCES for s in ("mean", "range")]
    names += [f"lbp_P{p}R{r}_{i}" for p, r in LBP_CONFIGS for i in range(p + 2)]
    return names


def extract(rgb: np.ndarray) -> np.ndarray:
    """rgb: HxWx3 uint8 → 1-D float32 feature vector."""
    x = rgb.astype(np.float32) / 255.0
    feats: list[np.ndarray] = []

    # --- colour: HSV histograms
    hsv = rgb2hsv(x)
    for c in range(3):
        h, _ = np.histogram(hsv[..., c], bins=HSV_BINS, range=(0, 1))
        feats.append(h / h.sum())

    # --- colour: RGB moments
    flat = x.reshape(-1, 3)
    mu, sd = flat.mean(0), flat.std(0) + 1e-8
    skew = (((flat - mu) / sd) ** 3).mean(0)
    feats.append(np.stack([mu, sd, skew], 1).ravel())

    # --- stain: H&E colour deconvolution (Ruifrok & Johnston)
    hed = rgb2hed(x)
    for c in (0, 1):
        ch = hed[..., c].ravel()
        feats.append(np.array([ch.mean(), ch.std(), *np.percentile(ch, [10, 50, 90])]))

    # --- texture: GLCM on 64 grey levels
    gray = img_as_ubyte(rgb2gray(x))
    q = (gray // 4).astype(np.uint8)
    glcm = graycomatrix(q, GLCM_DISTANCES, GLCM_ANGLES, levels=64, symmetric=True, normed=True)
    for prop in GLCM_PROPS:
        v = graycoprops(glcm, prop)  # (distances, angles)
        feats.append(np.stack([v.mean(1), v.max(1) - v.min(1)], 1).ravel())

    # --- texture: rotation-invariant uniform LBP
    for p, r in LBP_CONFIGS:
        lbp = local_binary_pattern(gray, p, r, method="uniform")
        h, _ = np.histogram(lbp, bins=p + 2, range=(0, p + 2))
        feats.append(h / h.sum())

    return np.concatenate([np.asarray(f, dtype=np.float32).ravel() for f in feats])


def load_and_extract(path: str, size: tuple[int, int] = (230, 350)) -> np.ndarray:
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB").resize((size[1], size[0]), Image.BILINEAR))
    return extract(rgb)


def _job(args):
    return load_and_extract(*args)


def extract_many(paths: list[str], size: tuple[int, int], workers: int | None = None) -> np.ndarray:
    jobs = [(p, tuple(size)) for p in paths]
    if workers == 1 or len(paths) < 16:
        return np.stack([_job(j) for j in jobs])
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return np.stack(list(ex.map(_job, jobs, chunksize=8)))

"""Classification metrics, bootstrap confidence intervals and paired model comparison."""

from __future__ import annotations

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def best_threshold(y: np.ndarray, prob: np.ndarray) -> float:
    """Threshold maximising balanced accuracy (chosen on validation data only)."""
    u = np.unique(prob)
    mids = (u[:-1] + u[1:]) / 2 if len(u) > 1 else u
    cands = np.unique(np.concatenate([[0.5], mids]))
    scores = [balanced_accuracy_score(y, (prob >= t).astype(int)) for t in cands]
    # ties → prefer the candidate closest to 0.5 (most conservative choice)
    best = max(zip(scores, -np.abs(cands - 0.5), cands, strict=True))[2]
    return float(best)


def classification_metrics(y: np.ndarray, prob: np.ndarray, threshold: float = 0.5) -> dict:
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    both = len(np.unique(y)) == 2
    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),  # sensitivity for malignant
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, prob) if both else float("nan"),
        "pr_auc": average_precision_score(y, prob) if both else float("nan"),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "threshold": float(threshold),
        "n": len(y),
    }


def bootstrap_ci(
    y: np.ndarray,
    prob: np.ndarray,
    threshold: float,
    n_boot: int = 2000,
    seed: int = 0,
    metrics=("accuracy", "balanced_accuracy", "f1", "roc_auc", "recall", "specificity"),
) -> dict[str, tuple[float, float]]:
    """Percentile 95% CIs from resampling test images with replacement."""
    rng = np.random.default_rng(seed)
    n = len(y)
    samples: dict[str, list[float]] = {m: [] for m in metrics}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        res = classification_metrics(y[idx], prob[idx], threshold)
        for m in metrics:
            samples[m].append(res[m])
    return {m: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for m, v in samples.items() if v}


def patient_level_accuracy(patients: np.ndarray, y: np.ndarray, prob: np.ndarray, threshold: float) -> dict:
    """BreakHis 'patient recognition rate': mean over patients of their per-image accuracy,
    plus patient-level diagnosis accuracy from the mean probability per patient."""
    pred = (prob >= threshold).astype(int)
    rates, diag = [], []
    for pid in np.unique(patients):
        m = patients == pid
        rates.append((pred[m] == y[m]).mean())
        diag.append(int(prob[m].mean() >= threshold) == round(float(y[m].mean())))
    return {
        "patient_recognition_rate": float(np.mean(rates)),
        "patient_diagnosis_accuracy": float(np.mean(diag)),
        "patients": len(rates),
    }


def mcnemar(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """Exact McNemar test on paired predictions: is model A's error rate different from B's?"""
    a_ok, b_ok = pred_a == y, pred_b == y
    b = int((a_ok & ~b_ok).sum())  # A right, B wrong
    c = int((~a_ok & b_ok).sum())  # A wrong, B right
    p = binomtest(b, b + c, 0.5).pvalue if (b + c) else 1.0
    return {"a_right_b_wrong": b, "a_wrong_b_right": c, "p_value": float(p)}


def paired_bootstrap_diff(
    y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, n_boot: int = 2000, seed: int = 0
) -> dict:
    """95% CI of accuracy(A) - accuracy(B) on the same resampled test images."""
    rng = np.random.default_rng(seed)
    a_ok, b_ok = (pred_a == y).astype(float), (pred_b == y).astype(float)
    n = len(y)
    diffs = [(a_ok[idx] - b_ok[idx]).mean() for idx in (rng.integers(0, n, n) for _ in range(n_boot))]
    return {
        "accuracy_diff": float(a_ok.mean() - b_ok.mean()),
        "ci95": (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))),
    }

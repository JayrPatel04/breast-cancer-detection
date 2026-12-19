"""Evaluate every model on the held-out patients and compare CNN vs. baselines.

Answers the project's central question — *is deep learning's added complexity justified?* —
with effect sizes (accuracy difference + 95% CI), significance (McNemar's exact test) and
cost (parameters, training time, inference latency).
"""

from __future__ import annotations

import logging

import pandas as pd

from bcd.config import Config
from bcd.evaluation.metrics import (
    best_threshold,
    bootstrap_ci,
    classification_metrics,
    mcnemar,
    paired_bootstrap_diff,
    patient_level_accuracy,
)
from bcd.utils import read_json, write_json

log = logging.getLogger(__name__)

MODELS = {"resnet50": "ResNet50 (transfer learning)", "random_forest": "Random Forest", "svm": "SVM (RBF)"}
REFERENCE = "resnet50"


def load_predictions(cfg: Config) -> dict[str, pd.DataFrame]:
    out = {}
    for key in MODELS:
        p = cfg.predictions_dir / f"{key}.csv"
        if p.exists():
            out[key] = pd.read_csv(p)
    if not out:
        raise FileNotFoundError(f"No predictions in {cfg.predictions_dir}. Train models first.")
    return out


def evaluate(cfg: Config) -> dict:
    preds = load_predictions(cfg)
    results: dict = {
        "models": {},
        "comparisons": {},
        "protocol": {
            "split_strategy": cfg.data.split_strategy,
            "magnification": cfg.data.magnification,
            "threshold_rule": "max balanced accuracy on validation"
            if cfg.evaluation.threshold == "auto"
            else f"fixed {cfg.evaluation.threshold}",
            "bootstrap_resamples": cfg.evaluation.bootstrap,
        },
    }
    summaries = {
        "resnet50": _maybe(cfg.artifacts_dir / "cnn_summary.json"),
        **(_maybe(cfg.artifacts_dir / "baselines_summary.json") or {}),
    }

    test_frames = {}
    for key, df in preds.items():
        val, test = df[df.split == "val"], df[df.split == "test"].sort_values("filename")
        thr = (
            best_threshold(val.label.values, val.prob.values)
            if cfg.evaluation.threshold == "auto"
            else float(cfg.evaluation.threshold)
        )
        y, p = test.label.values, test.prob.values
        m = classification_metrics(y, p, thr)
        m["ci95"] = bootstrap_ci(y, p, thr, cfg.evaluation.bootstrap, cfg.seed)
        m["at_0.5"] = {k: v for k, v in classification_metrics(y, p, 0.5).items() if k in ("accuracy", "f1")}
        m.update(patient_level_accuracy(test.patient_id.values, y, p, thr))
        m["per_subtype_accuracy"] = {
            st: float(((g.prob.values >= thr).astype(int) == g.label.values).mean())
            for st, g in test.groupby("subtype")
        }
        m["name"] = MODELS[key]
        if summaries.get(key):
            m["cost"] = summaries[key]
        results["models"][key] = m
        test_frames[key] = (test, thr)
        log.info(
            "%-14s acc %.3f  bal-acc %.3f  AUC %.3f  F1 %.3f  (thr %.2f)",
            key,
            m["accuracy"],
            m["balanced_accuracy"],
            m["roc_auc"],
            m["f1"],
            thr,
        )

    if REFERENCE in test_frames:
        ref, ref_thr = test_frames[REFERENCE]
        y = ref.label.values
        ref_pred = (ref.prob.values >= ref_thr).astype(int)
        for key, (df, thr) in test_frames.items():
            if key == REFERENCE:
                continue
            assert (df.filename.values == ref.filename.values).all(), "test sets differ between models"
            other = (df.prob.values >= thr).astype(int)
            results["comparisons"][f"{REFERENCE}_vs_{key}"] = {
                "mcnemar": mcnemar(y, ref_pred, other),
                **paired_bootstrap_diff(y, ref_pred, other, cfg.evaluation.bootstrap, cfg.seed),
            }
    write_json(cfg.reports_dir / "metrics.json", results)
    return results


def _maybe(path):
    try:
        return read_json(path)
    except FileNotFoundError:
        return None


def headline(results: dict) -> dict[str, float]:
    return {k: round(v["accuracy"] * 100, 1) for k, v in results["models"].items()}


def verdict(results: dict) -> list[str]:
    lines = []
    for name, c in results.get("comparisons", {}).items():
        other = name.split("_vs_")[1]
        d, (lo, hi), p = c["accuracy_diff"] * 100, c["ci95"], c["mcnemar"]["p_value"]
        sig = "statistically significant" if p < 0.05 else "not statistically significant"
        lines.append(
            f"ResNet50 vs {MODELS[other]}: {d:+.1f} accuracy points "
            f"(95% CI {lo * 100:+.1f} to {hi * 100:+.1f}), McNemar p = {p:.3g} — {sig}."
        )
    return lines

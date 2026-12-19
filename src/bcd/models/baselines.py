"""Traditional ML baselines: Random Forest and RBF-SVM on handcrafted features.

Hyper-parameters are tuned with **patient-grouped** cross-validation on the training split,
so the baselines get exactly the same leakage-free protocol as the CNN.
"""

from __future__ import annotations

import logging
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from bcd.config import Config
from bcd.utils import write_json

log = logging.getLogger(__name__)


def build_models(cfg: Config) -> dict[str, tuple[Pipeline, dict]]:
    rf = Pipeline([("clf", RandomForestClassifier(class_weight="balanced", n_jobs=-1, random_state=cfg.seed))])
    rf_grid = {f"clf__{k}": v for k, v in cfg.baselines.random_forest.model_dump().items()}
    svm = Pipeline(
        [
            ("scale", StandardScaler()),
            # Platt-calibrated probabilities (needed for ROC curves and threshold tuning)
            (
                "clf",
                CalibratedClassifierCV(
                    SVC(kernel="rbf", class_weight="balanced"), method="sigmoid", cv=3, ensemble=False
                ),
            ),
        ]
    )
    svm_grid = {f"clf__estimator__{k}": v for k, v in cfg.baselines.svm.model_dump().items()}
    return {"random_forest": (rf, rf_grid), "svm": (svm, svm_grid)}


def train_baselines(cfg: Config, manifest: pd.DataFrame, X: np.ndarray, feat_seconds_per_image: float) -> dict:
    cfg.ensure_dirs()
    train = manifest.split.values == "train"
    y = manifest.label.values
    groups = manifest.patient_id.values
    n_groups = len(np.unique(groups[train]))
    cv = StratifiedGroupKFold(n_splits=min(cfg.baselines.cv_folds, n_groups), shuffle=True, random_state=cfg.seed)

    summary = {}
    for name, (pipe, grid) in build_models(cfg).items():
        log.info(
            "Tuning %s over %d configurations (patient-grouped %d-fold CV)…",
            name,
            int(np.prod([len(v) for v in grid.values()])),
            cv.get_n_splits(),
        )
        search = GridSearchCV(pipe, grid, scoring="balanced_accuracy", cv=cv, n_jobs=-1, refit=True)
        t0 = time.perf_counter()
        search.fit(X[train], y[train], groups=groups[train])
        fit_s = time.perf_counter() - t0
        model = search.best_estimator_

        t0 = time.perf_counter()
        prob = model.predict_proba(X)[:, 1]
        predict_ms = (time.perf_counter() - t0) / len(X) * 1000

        preds = manifest[["filename", "patient_id", "subtype", "split", "label"]].copy()
        preds["prob"] = prob
        preds[preds.split.isin(["val", "test"])].to_csv(cfg.predictions_dir / f"{name}.csv", index=False)
        joblib.dump(model, cfg.models_dir / f"{name}.joblib")

        clf = model.named_steps["clf"]
        n_params = (
            int(sum(t.tree_.node_count for t in clf.estimators_))
            if name == "random_forest"
            else int(
                sum(
                    c.estimator.support_vectors_.size + c.estimator.dual_coef_.size for c in clf.calibrated_classifiers_
                )
            )
        )
        summary[name] = {
            "best_params": {k.split("__")[-1]: v for k, v in search.best_params_.items()},
            "cv_balanced_accuracy": float(search.best_score_),
            "train_seconds": fit_s,
            "inference_ms_per_image": predict_ms + feat_seconds_per_image * 1000,
            "parameters": n_params,
            "parameter_note": "tree nodes" if name == "random_forest" else "support-vector coefficients",
        }
        log.info("%s: CV balanced accuracy %.3f with %s", name, search.best_score_, summary[name]["best_params"])
    write_json(cfg.artifacts_dir / "baselines_summary.json", summary)
    return summary

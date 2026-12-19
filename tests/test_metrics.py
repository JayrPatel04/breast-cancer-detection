import numpy as np
import pytest

from bcd.evaluation.metrics import (
    best_threshold,
    bootstrap_ci,
    classification_metrics,
    mcnemar,
    paired_bootstrap_diff,
    patient_level_accuracy,
)

y = np.array([0, 0, 0, 1, 1, 1, 1, 1])
p = np.array([0.1, 0.4, 0.6, 0.55, 0.7, 0.8, 0.9, 0.3])


def test_classification_metrics_hand_computed():
    m = classification_metrics(y, p, 0.5)
    # preds: 0 0 1 1 1 1 1 0  → TN=2 FP=1 FN=1 TP=4
    assert m["confusion_matrix"] == [[2, 1], [1, 4]]
    assert m["accuracy"] == pytest.approx(6 / 8)
    assert m["recall"] == pytest.approx(4 / 5)
    assert m["specificity"] == pytest.approx(2 / 3)


def test_threshold_maximises_balanced_accuracy():
    yy = np.array([0, 0, 1, 1])
    assert best_threshold(yy, np.array([0.6, 0.65, 0.7, 0.9])) == pytest.approx(0.675)


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(0)
    yy = rng.integers(0, 2, 300)
    pp = np.clip(yy * 0.6 + rng.random(300) * 0.5, 0, 1)
    point = classification_metrics(yy, pp)["accuracy"]
    lo, hi = bootstrap_ci(yy, pp, 0.5, 300)["accuracy"]
    assert lo <= point <= hi


def test_mcnemar_exact():
    truth = np.ones(20, dtype=int)
    a = np.ones(20, dtype=int)
    b = np.r_[np.zeros(10, dtype=int), np.ones(10, dtype=int)]
    res = mcnemar(truth, a, b)
    assert res["a_right_b_wrong"] == 10 and res["a_wrong_b_right"] == 0
    assert res["p_value"] == pytest.approx(2 * 0.5**10)


def test_identical_models_not_different():
    assert mcnemar(y, y, y)["p_value"] == 1.0
    assert paired_bootstrap_diff(y, y, y, 100)["accuracy_diff"] == 0


def test_patient_level():
    pats = np.array(["a", "a", "b", "b"])
    res = patient_level_accuracy(pats, np.array([1, 1, 0, 0]), np.array([0.9, 0.4, 0.2, 0.1]), 0.5)
    assert res["patient_recognition_rate"] == pytest.approx(0.75)
    assert res["patient_diagnosis_accuracy"] == 1.0

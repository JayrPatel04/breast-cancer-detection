"""End-to-end: prepare → features → baselines → train → evaluate → report on synthetic data,
then the serving layer, the REST API and the Streamlit app on top of the trained artifacts."""

import io
import json

import pandas as pd
import pytest
from PIL import Image

from bcd.cli import STAGES
from bcd.serving.predictor import Predictor
from tests.conftest import tiny_config


@pytest.fixture(scope="module")
def trained(tmp_path_factory, data_root):
    tmp = tmp_path_factory.mktemp("run")
    cfg = tiny_config(tmp, data_root)
    readme = tmp / "README.md"
    readme.write_text("x\n<!-- RESULTS:START -->\nPLACEHOLDER_BLOCK\n<!-- RESULTS:END -->\n")
    mp = pytest.MonkeyPatch()
    mp.chdir(tmp)  # the README update writes ./README.md — keep tests side-effect free
    for name in ("prepare", "features", "baselines", "train", "evaluate", "report", "export"):
        STAGES[name](cfg)
    yield cfg, readme
    mp.undo()


def test_all_models_scored_on_identical_test_patients(trained):
    cfg, _ = trained
    preds = {k: pd.read_csv(cfg.predictions_dir / f"{k}.csv") for k in ("resnet50", "random_forest", "svm")}
    tests = [sorted(df[df.split == "test"].filename) for df in preds.values()]
    assert tests[0] == tests[1] == tests[2]
    manifest = pd.read_csv(cfg.manifest_path)
    train_p = set(manifest[manifest.split == "train"].patient_id)
    assert not train_p & set(manifest[manifest.split == "test"].patient_id)


def test_metrics_and_comparisons(trained):
    cfg, _ = trained
    metrics = json.loads((cfg.reports_dir / "metrics.json").read_text())
    assert set(metrics["models"]) == {"resnet50", "random_forest", "svm"}
    assert {"resnet50_vs_random_forest", "resnet50_vs_svm"} <= set(metrics["comparisons"])
    for m in metrics["models"].values():
        assert 0 <= m["accuracy"] <= 1 and "ci95" in m and "cost" in m
    assert metrics["models"]["random_forest"]["accuracy"] >= 0.8  # easy synthetic signal must be learnt


def test_report_figures_and_readme(trained):
    cfg, readme = trained
    figures = {p.name for p in cfg.figures_dir.iterdir()}
    assert {
        "dataset_overview.png",
        "samples.png",
        "training_curves.png",
        "model_comparison.png",
        "roc_pr_curves.png",
        "confusion_matrices.png",
        "subtype_accuracy.png",
        "gradcam_gallery.png",
    } <= figures
    text = readme.read_text()
    assert "PLACEHOLDER_BLOCK" not in text and "| Model | Accuracy" in text
    assert (cfg.reports_dir / "RESULTS.md").exists()


def test_predictor(trained):
    cfg, _ = trained
    pred = Predictor(cfg.artifacts_dir, cfg.reports_dir)
    assert pred.available == ["resnet50", "random_forest", "svm"]
    img = Image.open(pd.read_csv(cfg.manifest_path).path.iloc[0])
    results = pred.predict_all(img)
    assert all(0 <= r.probability_malignant <= 1 and r.label in ("benign", "malignant") for r in results)
    ov, cam = pred.explain(img)
    assert ov.size == (64, 64) and cam.shape == (64, 64)


def test_fp16_export_loads(trained):
    cfg, _ = trained
    import shutil

    alt = cfg.artifacts_dir.parent / "deploy"
    (alt / "models").mkdir(parents=True)
    shutil.copy(cfg.models_dir / "resnet50_fp16.pt", alt / "models")
    pred = Predictor(alt, cfg.reports_dir)
    full = Predictor(cfg.artifacts_dir, cfg.reports_dir)
    img = Image.open(pd.read_csv(cfg.manifest_path).path.iloc[0])
    assert abs(pred.predict_cnn(img).probability_malignant - full.predict_cnn(img).probability_malignant) < 0.02


def test_rest_api(trained, monkeypatch):
    cfg, _ = trained
    monkeypatch.setenv("BCD_ARTIFACTS", str(cfg.artifacts_dir))
    monkeypatch.setenv("BCD_REPORTS", str(cfg.reports_dir))
    from fastapi.testclient import TestClient

    import api.main as api

    api._predictor = None
    client = TestClient(api.app)
    assert client.get("/health").json()["models"] == ["resnet50", "random_forest", "svm"]
    buf = io.BytesIO()
    Image.open(pd.read_csv(cfg.manifest_path).path.iloc[0]).save(buf, format="PNG")
    r = client.post("/predict?model=all&gradcam=true", files={"file": ("x.png", buf.getvalue(), "image/png")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["predictions"]) == 3 and body["gradcam_png_base64"]
    assert client.post("/predict", files={"file": ("x.txt", b"nope", "text/plain")}).status_code == 415


def test_streamlit_app_renders(trained, monkeypatch):
    cfg, _ = trained
    monkeypatch.setenv("BCD_ARTIFACTS", str(cfg.artifacts_dir))
    monkeypatch.setenv("BCD_REPORTS", str(cfg.reports_dir))
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file("../app/streamlit_app.py", default_timeout=120).run()
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Diagnose", "Model comparison", "Dataset", "How it works"]
    at.radio[0].set_value("Choose a test-set sample").run()
    assert not at.exception
    assert any("ResNet50 prediction" in m.value for m in at.markdown)

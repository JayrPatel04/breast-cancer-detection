"""Breast Cancer Detection System — interactive web app.

streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bcd.data.breakhis import SUBTYPES  # noqa: E402
from bcd.evaluation.evaluate import MODELS, verdict  # noqa: E402
from bcd.serving.predictor import Predictor  # noqa: E402

ARTIFACTS = Path(os.environ.get("BCD_ARTIFACTS", ROOT / "artifacts"))
REPORTS = Path(os.environ.get("BCD_REPORTS", ROOT / "reports"))
FIGS = REPORTS / "figures"

st.set_page_config(page_title="Breast Cancer Detection System", page_icon="🔬", layout="wide")

st.markdown(
    """
<style>
  .block-container {padding-top: 2rem; max-width: 1280px;}
  h1 {font-weight: 750; letter-spacing: -0.02em;}
  .hero-sub {color: #6b7280; font-size: 1.05rem; margin-top: -0.6rem;}
  .card {border: 1px solid rgba(128,128,128,.25); border-radius: 14px; padding: 1.1rem 1.2rem;}
  .verdict {font-size: 1.9rem; font-weight: 750; margin: .1rem 0 .2rem;}
  .benign {color: #257de0;}
  .malignant {color: #e4572e;}
  .muted {color: #8b8f98; font-size: .88rem;}
  .pill {display:inline-block; border:1px solid rgba(128,128,128,.35); border-radius:999px;
         padding:.1rem .6rem; font-size:.8rem; margin-right:.3rem; color:#8b8f98;}
  .bar {height: 10px; border-radius: 6px; background: rgba(128,128,128,.18); overflow: hidden; margin:.5rem 0;}
  .bar > div {height: 100%; background: linear-gradient(90deg,#257de0,#e4572e);}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading models…")
def get_predictor() -> Predictor:
    return Predictor(ARTIFACTS, REPORTS)


@st.cache_data
def get_metrics() -> dict | None:
    p = REPORTS / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data
def get_manifest() -> pd.DataFrame | None:
    p = ARTIFACTS / "manifest.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    return df[df.path.map(lambda x: Path(x).exists())]


predictor = get_predictor()
metrics = get_metrics()
manifest = get_manifest()

# ------------------------------------------------------------------ header
st.title("🔬 Breast Cancer Detection System")
st.markdown(
    '<p class="hero-sub">Benign vs. malignant classification of breast histopathology images with a '
    "fine-tuned ResNet50 — benchmarked against Random Forest and SVM baselines, with Grad-CAM "
    "explanations.</p>",
    unsafe_allow_html=True,
)
if metrics and "resnet50" in metrics["models"]:
    m = metrics["models"]["resnet50"]
    c = st.columns(5)
    c[0].metric("Test accuracy", f"{m['accuracy']:.1%}")
    c[1].metric("ROC-AUC", f"{m['roc_auc']:.3f}")
    c[2].metric("Sensitivity", f"{m['recall']:.1%}")
    c[3].metric("Specificity", f"{m['specificity']:.1%}")
    c[4].metric("Test patients", m["patients"])

with st.sidebar:
    st.header("Models")
    for key, name in MODELS.items():
        ok = key in predictor.available
        st.markdown(f"{'🟢' if ok else '⚪'} **{name}**")
    st.caption(f"Device: `{predictor.device}`")
    st.divider()
    st.markdown(
        "**Dataset:** BreakHis (Spanhol et al., 2016) — 82 patients, 8 tumour subtypes.\n\n"
        "**Protocol:** patient-level train/val/test split — test patients are never seen in training."
    )
    st.divider()
    st.caption("Research and educational use. Predictions support, and do not replace, a pathologist's review.")

if not predictor.available:
    st.info(
        "No trained models found in `artifacts/models/`.\n\n"
        "```bash\nmake data        # download BreakHis\nmake pipeline    # prepare → features → baselines → train → evaluate → report\n```"
    )

tab_dx, tab_cmp, tab_data, tab_how = st.tabs(["Diagnose", "Model comparison", "Dataset", "How it works"])

# ------------------------------------------------------------------ diagnose
with tab_dx:
    left, right = st.columns([1, 2], gap="large")
    with left:
        source = st.radio(
            "Image source",
            ["Upload an image", "Choose a test-set sample"],
            horizontal=False,
            disabled=manifest is None,
            index=0,
        )
        image, truth, caption = None, None, ""
        if source == "Upload an image" or manifest is None:
            up = st.file_uploader("Histopathology image (PNG / JPG / TIFF)", type=["png", "jpg", "jpeg", "tif", "tiff"])
            if up:
                image, caption = Image.open(up).convert("RGB"), up.name
        else:
            test = manifest[manifest.split == "test"].copy()
            test["label_txt"] = test.apply(lambda r: f"{r.subtype_name} · {r.filename}", axis=1)
            choice = st.selectbox("Unseen test patient image", test.label_txt.tolist())
            row = test[test.label_txt == choice].iloc[0]
            image, truth, caption = Image.open(row.path).convert("RGB"), row.class_name, row.filename
        alpha = st.slider("Grad-CAM opacity", 0.0, 0.9, 0.45, 0.05)
        if image is not None:
            st.image(image, caption=caption, width="stretch")

    with right:
        if image is None:
            st.markdown(
                '<div class="card muted">Upload an image or pick a test sample to get a prediction, '
                "a Grad-CAM explanation and a side-by-side comparison of all three models.</div>",
                unsafe_allow_html=True,
            )
        elif "resnet50" not in predictor.available:
            st.warning("Train the ResNet50 model to enable predictions.")
        else:
            pred = predictor.predict_cnn(image)
            ov, _ = predictor.explain(image, alpha)
            c1, c2 = st.columns(2)
            c1.image(predictor.model_view(image), caption="Model input (centre crop)", width="stretch")
            c2.image(ov, caption="Grad-CAM — regions driving the malignant score", width="stretch")
            pct = pred.probability_malignant * 100
            truth_html = ""
            if truth:
                ok = truth == pred.label
                truth_html = f'<span class="pill">ground truth: {truth} {"✓" if ok else "✗"}</span>'
            st.markdown(
                f"""<div class="card">
                <div class="muted">ResNet50 prediction</div>
                <div class="verdict {pred.label}">{pred.label.capitalize()}</div>
                <div class="muted">P(malignant) = <b>{pred.probability_malignant:.3f}</b> · decision threshold {pred.threshold:.2f}</div>
                <div class="bar"><div style="width:{pct:.1f}%"></div></div>
                <span class="pill">confidence {pred.confidence:.1%}</span>
                <span class="pill">{pred.latency_ms:.0f} ms (4-view TTA)</span>{truth_html}
                </div>""",
                unsafe_allow_html=True,
            )
            st.markdown("#### All models on this image")
            rows = [
                {
                    "Model": MODELS[p.model],
                    "Prediction": p.label.capitalize(),
                    "P(malignant)": round(p.probability_malignant, 3),
                    "Threshold": round(p.threshold, 2),
                    "Latency (ms)": round(p.latency_ms, 1),
                }
                for p in predictor.predict_all(image)
            ]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

# ------------------------------------------------------------------ comparison
with tab_cmp:
    if not metrics:
        st.info("Run `make evaluate report` to populate this page.")
    else:
        M = metrics["models"]
        st.markdown(
            f"Held-out **{metrics['protocol']['split_strategy']}-level** test set · "
            f"threshold: {metrics['protocol']['threshold_rule']} · 95% bootstrap CIs."
        )
        table = pd.DataFrame(
            [
                {
                    "Model": m["name"],
                    "Accuracy": f"{m['accuracy']:.1%}",
                    "95% CI": f"{m['ci95']['accuracy'][0]:.1%} – {m['ci95']['accuracy'][1]:.1%}",
                    "Balanced acc.": f"{m['balanced_accuracy']:.1%}",
                    "F1": f"{m['f1']:.3f}",
                    "ROC-AUC": f"{m['roc_auc']:.3f}",
                    "Sensitivity": f"{m['recall']:.1%}",
                    "Specificity": f"{m['specificity']:.1%}",
                    "Patient-level acc.": f"{m['patient_diagnosis_accuracy']:.1%}",
                }
                for m in M.values()
            ]
        )
        st.dataframe(table, hide_index=True, width="stretch")
        lines = verdict(metrics)
        if lines:
            st.markdown("##### Is deep learning's added complexity justified?")
            for line in lines:
                st.markdown(f"- {line}")
        cost = [
            {
                "Model": m["name"],
                "Parameters": f"{m['cost']['parameters']:,} {m['cost']['parameter_note']}",
                "Training (min)": round(m["cost"]["train_seconds"] / 60, 1),
                "Inference (ms/img)": round(m["cost"]["inference_ms_per_image"], 1),
            }
            for m in M.values()
            if m.get("cost")
        ]
        if cost:
            st.dataframe(pd.DataFrame(cost), hide_index=True, width="stretch")
        for f, cap in [
            ("model_comparison.png", None),
            ("roc_pr_curves.png", None),
            ("confusion_matrices.png", None),
            ("subtype_accuracy.png", None),
            ("training_curves.png", "ResNet50 training history"),
        ]:
            if (FIGS / f).exists():
                st.image(str(FIGS / f), caption=cap, width="stretch")

# ------------------------------------------------------------------ dataset
with tab_data:
    if manifest is None:
        st.info("Run `make data prepare` to index the dataset.")
    else:
        c = st.columns(4)
        c[0].metric("Images", f"{len(manifest):,}")
        c[1].metric("Patients", manifest.patient_id.nunique())
        c[2].metric("Benign", int((manifest.label == 0).sum()))
        c[3].metric("Malignant", int((manifest.label == 1).sum()))
        for f in ("dataset_overview.png", "samples.png"):
            if (FIGS / f).exists():
                st.image(str(FIGS / f), width="stretch")
        split = manifest.groupby("split").agg(
            images=("path", "size"), patients=("patient_id", "nunique"), malignant_share=("label", "mean")
        )
        split["malignant_share"] = split.malignant_share.map("{:.1%}".format)
        st.dataframe(split.reindex(["train", "val", "test"]), width="stretch")
        st.caption("Subtypes: " + " · ".join(f"**{k}** {v}" for k, v in SUBTYPES.items()))

# ------------------------------------------------------------------ how it works
with tab_how:
    st.markdown(
        """
**1 · Patient-level split.** Images are grouped by patient before splitting (70 / 15 / 15), so every test
image comes from a patient the models have never seen — the protocol that reflects real deployment.

**2 · ResNet50 transfer learning.** ImageNet-pretrained ResNet50 with a new dropout + linear head.
*Phase 1* trains only the head with the backbone frozen; *phase 2* unfreezes `layer3`–`layer4` and
fine-tunes with discriminative learning rates, cosine decay, class-weighted label-smoothed loss and
early stopping on validation ROC-AUC. Histology-aware augmentation: flips, 90° rotations, random
resized crops and H&E colour jitter. Test-time augmentation averages 4 views.

**3 · Traditional baselines, built from scratch.** 131 handcrafted features — HSV histograms, RGB moments,
H&E colour-deconvolution statistics, multi-scale GLCM (Haralick) texture and uniform LBP — feed a Random
Forest and an RBF-SVM tuned by patient-grouped cross-validation.

**4 · Fair comparison.** All models share the same split and validation-tuned decision threshold, and
are compared with 95% bootstrap CIs, McNemar's exact test and cost (parameters, training time, latency).

**5 · Explainability.** Grad-CAM on the last ResNet block highlights the tissue regions behind each
malignant score.
"""
    )

<div align="center">

# 🔬 Breast Cancer Detection System

**Benign vs. malignant classification of breast histopathology images: a fine-tuned ResNet50, rigorously benchmarked against Random Forest and SVM baselines built from scratch.**

[![CI](https://github.com/JayrPatel04/breast-cancer-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/JayrPatel04/breast-cancer-detection/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet50-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-RF%20%7C%20SVM-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

**CNN · ResNet50 · Transfer Learning · scikit-learn**

</div>

---

[Highlights](#highlights) · [App](#the-app) · [Results](#results) · [Dataset](#dataset) · [Method](#method) · [Explainability](#explainability) · [Quickstart](#quickstart) · [Reproduce](#reproduce-the-results) · [API](#rest-api) · [Project structure](#project-structure) · [Testing](#testing--ci)

## Highlights

- **ResNet50 transfer learning** on **~2,000 BreakHis histopathology images** (40× magnification, 8 tumour subtypes), trained in two phases: a frozen-backbone head, then fine-tuning with discriminative learning rates.
- **Traditional baselines implemented independently**: a 131-feature handcrafted pipeline (colour, H&E stain deconvolution, GLCM/Haralick texture, LBP) feeding a **Random Forest** and an **RBF-SVM**, each tuned by patient-grouped cross-validation.
- **The comparison answers a specific question:** *is deep learning's added complexity justified?* It uses accuracy with 95% bootstrap confidence intervals, McNemar's exact test on paired predictions, and the cost of each model (parameters, training time, inference latency).
- **Leakage-free evaluation**: a **patient-level** train/val/test split, so every test image comes from a patient the models never saw. A unit test enforces this.
- **Explainable predictions**: Grad-CAM heat maps show which tissue regions drive each malignant score.
- **Usable end to end**: a Streamlit web app, a FastAPI REST service, Docker Compose, a one-command reproducible pipeline, a Kaggle GPU notebook, and 29 automated tests in CI.

## The app

<!-- SCREENSHOTS:START -->
_Screenshots are generated with `make screenshots`._
<!-- SCREENSHOTS:END -->

The **Diagnose** tab classifies an uploaded image (or any unseen test-set image) and shows the model's input crop, a Grad-CAM overlay with adjustable opacity, the probability of malignancy, and predictions from all three models side by side. **Model comparison** presents the full evaluation; **Dataset** summarises BreakHis and the split.

## Results

<!-- RESULTS:START -->
_Results are generated with `make pipeline`._
<!-- RESULTS:END -->

All numbers above are produced by `make pipeline` and written to [`reports/metrics.json`](reports/metrics.json) and [`reports/RESULTS.md`](reports/RESULTS.md). All three models are evaluated on the **same unseen patients** with the **same validation-tuned decision rule**, so the comparison is like-for-like.

## Dataset

**BreakHis** ([Spanhol et al., *IEEE TBME* 2016](https://ieeexplore.ieee.org/document/7312934)): microscopic images of breast tumour tissue collected from 82 patients by surgical open biopsy and stained with haematoxylin & eosin. This project uses the **40× magnification** subset: **1,995 RGB images** (700 × 460 px), **625 benign and 1,370 malignant**.

| Benign subtypes | Malignant subtypes |
|---|---|
| Adenosis · Fibroadenoma · Phyllodes tumour · Tubular adenoma | Ductal · Lobular · Mucinous · Papillary carcinoma |

<!-- DATA:START -->
_Dataset figures are generated with `make pipeline`._
<!-- DATA:END -->

**Split protocol.** Images are grouped by patient and split **70 / 15 / 15** with `StratifiedGroupKFold`, stratified by class. Images from one slide are near-duplicates, so splitting by patient is what keeps the test score an honest estimate of performance on new patients. Switch to `--split image` to compare protocols.

## Method

```mermaid
flowchart LR
    A[BreakHis 40×<br/>1,995 images] --> B[Index filenames<br/>class · subtype · patient]
    B --> C[Patient-level split<br/>70 / 15 / 15]
    C --> D1[ResNet50<br/>transfer learning]
    C --> D2[131 handcrafted features<br/>colour · H&E · GLCM · LBP]
    D2 --> E1[Random Forest]
    D2 --> E2[RBF-SVM]
    D1 & E1 & E2 --> F[Validation-tuned threshold]
    F --> G[Test patients<br/>metrics · 95% CIs · McNemar · cost]
    G --> H[Report · App · API]
```

### ResNet50 transfer learning

| Component | Choice | Rationale |
|---|---|---|
| Backbone | ResNet50, ImageNet (`IMAGENET1K_V2`) weights | Strong general visual features; 23.5 M parameters |
| Head | Dropout 0.3 → Linear(2048 → 2) | Regularised task-specific classifier |
| Phase 1 | Backbone frozen, head only, 3 epochs, lr 1e-3 | Trains the new head without disturbing pretrained features; frozen BatchNorm statistics |
| Phase 2 | Unfreeze `layer3` + `layer4`; lr 1e-4 (backbone) / 5e-4 (head) | Discriminative fine-tuning adapts high-level features to tissue morphology |
| Optimiser | AdamW, weight decay 1e-4, warm-up + cosine schedule | Stable convergence |
| Loss | Class-weighted cross-entropy, label smoothing 0.05 | Handles the 1 : 2.2 class imbalance; better calibration |
| Augmentation | Random resized crop, flips, 90° rotations, H&E colour jitter | Tissue has no orientation; staining varies between labs |
| Selection | Early stopping on validation ROC-AUC (patience 6) | Picks the best checkpoint without looking at test data |
| Inference | 4-view test-time augmentation; mixed precision on GPU | More robust predictions |

### Traditional baselines (implemented from scratch)

| Feature family | Features | What it captures |
|---|---|---|
| Colour | HSV histograms (3 × 16), RGB mean / std / skew | Stain intensity and distribution |
| Stain | H&E colour deconvolution (Ruifrok & Johnston): mean, std, 10/50/90th percentiles | Nuclear (haematoxylin) density and darkness |
| Texture | GLCM at distances 1/3/5 × 4 angles: contrast, dissimilarity, homogeneity, energy, correlation, ASM (mean + range) | Tissue architecture regularity |
| Texture | Uniform LBP histograms, (P, R) = (8, 1) and (16, 2) | Micro-patterns of nuclei and stroma |

**Random Forest** (balanced class weights) and **RBF-SVM** (standardised features, Platt-calibrated probabilities) are tuned by grid search with **patient-grouped 5-fold cross-validation**, optimising balanced accuracy.

### Evaluation

Accuracy, balanced accuracy, precision, sensitivity, specificity, F1, ROC-AUC, PR-AUC, confusion matrices, per-subtype accuracy, patient-level accuracy and the BreakHis patient recognition rate. Every model has **95% bootstrap CIs** (2,000 resamples). **McNemar's exact test** and a **paired bootstrap of the accuracy difference** compare ResNet50 against each baseline. The decision threshold for every model is chosen on validation data by maximising balanced accuracy.

## Explainability

<!-- GRADCAM:START -->
_Grad-CAM examples are generated with `make pipeline`._
<!-- GRADCAM:END -->

Grad-CAM ([Selvaraju et al., ICCV 2017](https://arxiv.org/abs/1610.02391)) weights the final ResNet block's activation maps by the gradient of the malignant logit. The result highlights the regions (typically dense, atypical nuclear clusters) that most increase the malignancy score.

## Quickstart

```bash
git clone https://github.com/JayrPatel04/breast-cancer-detection.git
cd breast-cancer-detection
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
make install                                              # or: pip install -r requirements-dev.txt && pip install -e .
make app                                                  # → http://localhost:8501
```

The trained, deployment-size models (fp16 ResNet50 + baselines) are included in `artifacts/models/`, so the app runs straight after cloning.

**Docker:** `docker compose up --build` starts the UI at `localhost:8501` and the API at `localhost:8000/docs`.

## Reproduce the results

```bash
make data          # download BreakHis 40× (Kaggle API; or: bash scripts/download_breakhis.sh ufpr)
make pipeline      # prepare → features → baselines → train → evaluate → report → export
```

Or run individual stages: `bcd prepare | features | baselines | train | evaluate | report | export`.
Every hyper-parameter lives in [`configs/default.yaml`](configs/default.yaml), and runs are seeded.

**No GPU?** Open [`notebooks/train_on_kaggle.ipynb`](notebooks/train_on_kaggle.ipynb) on Kaggle (free T4 GPU). It runs the whole pipeline in about 25 minutes and packages the outputs.

## REST API

```bash
make api     # http://localhost:8000/docs
curl -F "file=@tissue.png" "http://localhost:8000/predict?model=all&gradcam=true"
```

```json
{
  "filename": "tissue.png",
  "predictions": [
    {"model": "resnet50", "label": "malignant", "probability_malignant": 0.97, "confidence": 0.97, "threshold": 0.5, "latency_ms": 41.2},
    {"model": "random_forest", "label": "malignant", "probability_malignant": 0.81, "confidence": 0.81, "threshold": 0.5, "latency_ms": 260.4},
    {"model": "svm", "label": "malignant", "probability_malignant": 0.88, "confidence": 0.88, "threshold": 0.5, "latency_ms": 255.0}
  ],
  "gradcam_png_base64": "iVBORw0KGgo…"
}
```
<sub>Illustrative response shape; values depend on the image.</sub>

| Endpoint | Description |
|---|---|
| `GET /health` | Loaded models and device |
| `POST /predict?model=resnet50\|random_forest\|svm\|all&gradcam=bool` | Classify an uploaded image; optional Grad-CAM overlay (base64 PNG) |

## Project structure

```
breast-cancer-detection/
├── configs/default.yaml            # every hyper-parameter of the experiment
├── src/bcd/
│   ├── cli.py                      # `bcd <stage>` pipeline entry point
│   ├── config.py                   # typed YAML config (Pydantic)
│   ├── data/
│   │   ├── breakhis.py             # filename parsing, manifest, patient-level split, leakage check
│   │   └── dataset.py              # PyTorch dataset + histology augmentations
│   ├── features/handcrafted.py     # colour · H&E · GLCM · LBP features (from scratch)
│   ├── models/
│   │   ├── resnet.py               # ResNet50 classifier, freezing, discriminative LRs
│   │   └── baselines.py            # Random Forest + SVM with patient-grouped CV search
│   ├── training/train_cnn.py       # two-phase transfer learning, AMP, early stopping, TTA
│   ├── evaluation/
│   │   ├── metrics.py              # metrics, bootstrap CIs, McNemar, paired bootstrap
│   │   ├── evaluate.py             # like-for-like evaluation of all models
│   │   └── report.py               # figures, RESULTS.md, README blocks
│   ├── explain/gradcam.py          # Grad-CAM
│   └── serving/predictor.py        # inference facade for the app and the API
├── app/streamlit_app.py            # web UI
├── api/main.py                     # FastAPI service
├── notebooks/train_on_kaggle.ipynb # one-click GPU training
├── scripts/                        # dataset download · README screenshots
├── reports/                        # metrics.json · RESULTS.md · figures/
├── artifacts/models/               # deployable models (fp16 ResNet50, RF, SVM)
├── tests/                          # 29 tests incl. end-to-end pipeline, API and UI
├── Dockerfile · docker-compose.yml
└── .github/workflows/ci.yml
```

## Testing & CI

```bash
make test     # 29 tests
make lint     # ruff
```

| Area | Coverage |
|---|---|
| Data | Parsing of real BreakHis file names, magnification filtering, **no patient leakage**, stratification, transforms |
| Models | ResNet50 head, freezing schedule, frozen-BatchNorm behaviour, discriminative learning rates, Grad-CAM, handcrafted features |
| Metrics | Hand-computed confusion metrics, threshold tuning, bootstrap CI, exact McNemar, patient-level accuracy |
| End to end | Full pipeline on a synthetic BreakHis-style dataset: identical test sets across models, report figures, README update, fp16 export |
| Serving | Predictor, REST API (incl. invalid uploads), Streamlit app rendering via `AppTest` |

GitHub Actions runs lint and the full test suite on every push.

## Intended use

This is a research and educational system for computer-aided histopathology. Its predictions are designed to support a pathologist's review.

## References

1. F. A. Spanhol, L. S. Oliveira, C. Petitjean, L. Heutte. *A Dataset for Breast Cancer Histopathological Image Classification.* IEEE TBME, 2016.
2. K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition.* CVPR, 2016.
3. R. R. Selvaraju et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV, 2017.
4. A. C. Ruifrok, D. A. Johnston. *Quantification of histochemical staining by color deconvolution.* Anal. Quant. Cytol. Histol., 2001.
5. R. M. Haralick, K. Shanmugam, I. Dinstein. *Textural Features for Image Classification.* IEEE TSMC, 1973.

## License

MIT © Jay

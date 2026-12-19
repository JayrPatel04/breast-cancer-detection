"""Generate figures, a Markdown results report and the README results block."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import precision_recall_curve, roc_curve

from bcd.config import Config
from bcd.data.breakhis import SUBTYPES, split_summary
from bcd.evaluation.evaluate import MODELS, load_predictions, verdict
from bcd.utils import read_json

log = logging.getLogger(__name__)

SURFACE, TEXT, TEXT2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
COLORS = {"resnet50": "#257de0", "random_forest": "#f47230", "svm": "#00b894"}
CLASS_COLORS = {"benign": "#257de0", "malignant": "#f47230"}
SEQ_CMAP = "Blues"


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9, length=0)
    ax.grid(True, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


def _title(ax, text: str) -> None:
    ax.set_title(text, loc="left", fontsize=11.5, color=TEXT, fontweight="bold", pad=10)


def _save(fig, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- figures
def fig_dataset(manifest: pd.DataFrame, out: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), facecolor=SURFACE, gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    _style(ax)
    counts = manifest.groupby(["subtype", "class_name"]).size().reset_index(name="n")
    order = ["A", "F", "PT", "TA", "DC", "LC", "MC", "PC"]
    counts["order"] = counts.subtype.map({s: i for i, s in enumerate(order)})
    counts = counts.sort_values("order")
    bars = ax.barh(
        [SUBTYPES.get(s, s) for s in counts.subtype],
        counts.n,
        color=[CLASS_COLORS[c] for c in counts.class_name],
        edgecolor=SURFACE,
        linewidth=1.5,
    )
    ax.bar_label(bars, padding=3, fontsize=8, color=TEXT2)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    _title(ax, f"{len(manifest):,} images · {manifest.patient_id.nunique()} patients · by tumour subtype")
    for c, col in CLASS_COLORS.items():
        ax.bar(0, 0, color=col, label=c.capitalize())
    ax.legend(frameon=False, fontsize=9, loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2)

    ax = axes[1]
    _style(ax)
    s = split_summary(manifest)
    x = np.arange(len(s))
    ax.bar(x, s.benign, color=CLASS_COLORS["benign"], edgecolor=SURFACE, linewidth=1.5, label="Benign")
    ax.bar(
        x,
        s.malignant,
        bottom=s.benign,
        color=CLASS_COLORS["malignant"],
        edgecolor=SURFACE,
        linewidth=1.5,
        label="Malignant",
    )
    for i, (_, r) in enumerate(s.iterrows()):
        ax.text(i, r.images + 8, f"{r.images} imgs\n{r.patients} patients", ha="center", fontsize=8, color=TEXT2)
    ax.set_xticks(x, [t.capitalize() for t in s.index])
    ax.set_ylim(0, s.images.max() * 1.25)
    ax.grid(axis="x", visible=False)
    _title(ax, "Patient-level split")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    return _save(fig, out / "dataset_overview.png")


def fig_samples(manifest: pd.DataFrame, out: Path, n: int = 4, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(2, n, figsize=(2.9 * n, 4.6), facecolor=SURFACE)
    for r, cls in enumerate(["benign", "malignant"]):
        sub = manifest[manifest.class_name == cls]
        subtypes = sub.subtype.unique()
        picks = [
            sub[sub.subtype == st].iloc[int(rng.integers(0, (sub.subtype == st).sum()))]
            for st in rng.permutation(subtypes)[:n]
        ]
        for c in range(n):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(picks):
                row = picks[c]
                with Image.open(row.path) as im:
                    ax.imshow(im.convert("RGB"))
                ax.set_title(f"{cls.capitalize()} · {row.subtype_name}", fontsize=9, color=TEXT)
    return _save(fig, out / "samples.png")


def fig_training(history: list[dict], out: Path) -> Path:
    h = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), facecolor=SURFACE)
    switch = h[h.phase == "finetune"].epoch.min() if (h.phase == "finetune").any() else None
    ax = axes[0]
    _style(ax)
    ax.plot(h.epoch, h.train_loss, color=COLORS["resnet50"], lw=2, label="Train")
    ax.plot(h.epoch, h.val_loss, color=COLORS["random_forest"], lw=2, label="Validation")
    _title(ax, "Loss")
    ax.legend(frameon=False, fontsize=9)
    ax = axes[1]
    _style(ax)
    ax.plot(h.epoch, h.val_auc, color=COLORS["resnet50"], lw=2, label="Val ROC-AUC")
    ax.plot(h.epoch, h.val_acc, color=COLORS["svm"], lw=2, label="Val accuracy")
    best = h.loc[h.val_auc.idxmax()]
    ax.scatter([best.epoch], [best.val_auc], s=50, color=COLORS["resnet50"], zorder=3, edgecolor=SURFACE, lw=2)
    ax.annotate(
        f"best epoch {int(best.epoch)}",
        (best.epoch, best.val_auc),
        textcoords="offset points",
        xytext=(6, -14),
        fontsize=8,
        color=TEXT2,
    )
    _title(ax, "Validation performance")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    for ax in axes:
        ax.set_xlabel("Epoch", color=TEXT2, fontsize=9)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        if switch:
            ax.axvline(switch - 0.5, color=TEXT2, lw=1, ls=(0, (4, 3)))
            ax.text(switch - 0.4, ax.get_ylim()[1], " fine-tune →", va="top", fontsize=8, color=TEXT2)
    return _save(fig, out / "training_curves.png")


def fig_roc_pr(preds: dict[str, pd.DataFrame], metrics: dict, out: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), facecolor=SURFACE)
    for key, df in preds.items():
        t = df[df.split == "test"]
        m = metrics["models"][key]
        fpr, tpr, _ = roc_curve(t.label, t.prob)
        axes[0].plot(fpr, tpr, lw=2, color=COLORS[key], label=f"{MODELS[key]}  AUC {m['roc_auc']:.3f}")
        pr, rc, _ = precision_recall_curve(t.label, t.prob)
        axes[1].plot(rc, pr, lw=2, color=COLORS[key], label=f"{MODELS[key]}  AP {m['pr_auc']:.3f}")
    axes[0].plot([0, 1], [0, 1], color=GRID, lw=1, ls="--")
    for ax, (title, xl, yl) in zip(
        axes,
        [
            ("ROC curve (test patients)", "False positive rate", "True positive rate"),
            ("Precision–recall (malignant)", "Recall", "Precision"),
        ],
        strict=True,
    ):
        _style(ax)
        _title(ax, title)
        ax.set_xlabel(xl, color=TEXT2, fontsize=9)
        ax.set_ylabel(yl, color=TEXT2, fontsize=9)
        ax.legend(frameon=False, fontsize=8.5, loc="lower right" if "ROC" in title else "lower left")
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.01)
    return _save(fig, out / "roc_pr_curves.png")


def fig_confusion(metrics: dict, out: Path) -> Path:
    keys = list(metrics["models"])
    fig, axes = plt.subplots(1, len(keys), figsize=(3.9 * len(keys), 3.7), facecolor=SURFACE)
    axes = np.atleast_1d(axes)
    for ax, key in zip(axes, keys, strict=True):
        cm = np.array(metrics["models"][key]["confusion_matrix"])
        norm = cm / cm.sum(1, keepdims=True)
        ax.imshow(norm, cmap=SEQ_CMAP, vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]}\n{norm[i, j]:.0%}",
                    ha="center",
                    va="center",
                    fontsize=10,
                    color="white" if norm[i, j] > 0.55 else TEXT,
                )
        ax.set_xticks([0, 1], ["Benign", "Malignant"], fontsize=9, color=TEXT2)
        ax.set_yticks([0, 1], ["Benign", "Malignant"], fontsize=9, color=TEXT2)
        ax.set_xlabel("Predicted", fontsize=9, color=TEXT2)
        ax.set_ylabel("Actual", fontsize=9, color=TEXT2)
        for s in ax.spines.values():
            s.set_visible(False)
        _title(ax, f"{MODELS[key]}\naccuracy {metrics['models'][key]['accuracy']:.1%}")
    return _save(fig, out / "confusion_matrices.png")


def fig_comparison(metrics: dict, out: Path) -> Path:
    names = [
        ("accuracy", "Accuracy"),
        ("balanced_accuracy", "Balanced acc."),
        ("f1", "F1"),
        ("roc_auc", "ROC-AUC"),
        ("recall", "Sensitivity"),
        ("specificity", "Specificity"),
    ]
    keys = list(metrics["models"])
    w = 0.8 / len(keys)
    fig, ax = plt.subplots(figsize=(11, 4.2), facecolor=SURFACE)
    _style(ax)
    ax.grid(axis="x", visible=False)
    for i, key in enumerate(keys):
        m = metrics["models"][key]
        vals = np.array([m[k] for k, _ in names]) * 100
        lo = np.array([m["ci95"].get(k, (m[k], m[k]))[0] for k, _ in names]) * 100
        hi = np.array([m["ci95"].get(k, (m[k], m[k]))[1] for k, _ in names]) * 100
        xs = np.arange(len(names)) + (i - (len(keys) - 1) / 2) * w
        ax.bar(xs, vals, w, color=COLORS[key], edgecolor=SURFACE, linewidth=1.5, label=MODELS[key])
        ax.errorbar(xs, vals, yerr=[vals - lo, hi - vals], fmt="none", ecolor=TEXT, elinewidth=1, capsize=2.5)
    ax.set_xticks(range(len(names)), [n for _, n in names], fontsize=9.5)
    lows = [metrics["models"][k][n] for k in keys for n, _ in names]
    ax.set_ylim(max(0, min(lows) * 100 - 15), 102)
    ax.set_ylabel("%", color=TEXT2)
    _title(ax, "Test-set performance with 95% bootstrap confidence intervals")
    ax.legend(frameon=False, fontsize=9, ncol=len(keys), loc="upper left", bbox_to_anchor=(0, 1.02))
    return _save(fig, out / "model_comparison.png")


def fig_subtypes(metrics: dict, out: Path) -> Path:
    keys = list(metrics["models"])
    subs = [
        s
        for s in ["A", "F", "PT", "TA", "DC", "LC", "MC", "PC"]
        if s in metrics["models"][keys[0]]["per_subtype_accuracy"]
    ]
    w = 0.8 / len(keys)
    fig, ax = plt.subplots(figsize=(11, 3.8), facecolor=SURFACE)
    _style(ax)
    ax.grid(axis="x", visible=False)
    for i, key in enumerate(keys):
        acc = [metrics["models"][key]["per_subtype_accuracy"].get(s, np.nan) * 100 for s in subs]
        ax.bar(
            np.arange(len(subs)) + (i - (len(keys) - 1) / 2) * w,
            acc,
            w,
            color=COLORS[key],
            edgecolor=SURFACE,
            linewidth=1.5,
            label=MODELS[key],
        )
    ax.set_xticks(range(len(subs)), [SUBTYPES[s].replace(" ", "\n", 1) for s in subs], fontsize=8.5)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Accuracy (%)", color=TEXT2)
    _title(ax, "Accuracy by tumour subtype (test patients)")
    ax.legend(frameon=False, fontsize=9, ncol=len(keys), loc="lower left")
    return _save(fig, out / "subtype_accuracy.png")


def fig_gradcam(cfg: Config, manifest: pd.DataFrame, out: Path, n: int = 4) -> Path | None:
    from bcd.serving.predictor import Predictor

    pred = Predictor(cfg.artifacts_dir, cfg.reports_dir)
    if pred.cnn is None:
        return None
    test = manifest[manifest.split == "test"]
    rng = np.random.default_rng(cfg.seed)
    rows = [test[test.label == 1].iloc[i] for i in rng.choice((test.label == 1).sum(), n // 2, replace=False)]
    rows += [test[test.label == 0].iloc[i] for i in rng.choice((test.label == 0).sum(), n - n // 2, replace=False)]
    fig, axes = plt.subplots(2, n, figsize=(2.9 * n, 6.0), facecolor=SURFACE)
    for c, row in enumerate(rows):
        with Image.open(row.path) as im:
            img = im.convert("RGB")
        p = pred.predict_cnn(img)
        ov, _ = pred.explain(img)
        crop = pred.model_view(img)
        for r, im_ in enumerate([crop, ov]):
            axes[r, c].imshow(im_)
            axes[r, c].axis("off")
        ok = "✓" if p.label == row.class_name else "✗"
        axes[0, c].set_title(f"{row.subtype_name} ({row.class_name})", fontsize=9, color=TEXT)
        axes[1, c].set_title(
            f"{ok} pred {p.label} · p(malignant)={p.probability_malignant:.2f}", fontsize=8.5, color=TEXT2
        )
    return _save(fig, out / "gradcam_gallery.png")


# --------------------------------------------------------------------------- markdown
def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def results_markdown(cfg: Config, manifest: pd.DataFrame, metrics: dict, figs: list[str]) -> str:
    M = metrics["models"]
    p = metrics["protocol"]
    n_test = manifest[manifest.split == "test"]
    lines = [
        f"**Protocol:** BreakHis {p['magnification']} · {len(manifest):,} images from "
        f"{manifest.patient_id.nunique()} patients · **{p['split_strategy']}-level split** "
        f"(test = {len(n_test)} images from {n_test.patient_id.nunique()} unseen patients) · "
        f"threshold: {p['threshold_rule']} · 95% CIs from {p['bootstrap_resamples']:,} bootstrap resamples.",
        "",
        "| Model | Accuracy | Balanced acc. | F1 | ROC-AUC | Sensitivity | Specificity | Patient-level acc. |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key, m in M.items():
        ci = m["ci95"].get("accuracy", (m["accuracy"], m["accuracy"]))
        bold = "**" if key == "resnet50" else ""
        lines.append(
            f"| {bold}{m['name']}{bold} | {bold}{_pct(m['accuracy'])}{bold} <sub>({_pct(ci[0])}–{_pct(ci[1])})</sub> "
            f"| {_pct(m['balanced_accuracy'])} | {m['f1']:.3f} | {m['roc_auc']:.3f} | {_pct(m['recall'])} "
            f"| {_pct(m['specificity'])} | {_pct(m['patient_diagnosis_accuracy'])} |"
        )
    v = verdict(metrics)
    if v:
        lines += ["", "**Is deep learning's added complexity justified?**", ""] + [f"- {x}" for x in v]
    costs = {k: m.get("cost") for k, m in M.items() if m.get("cost")}
    if costs:
        lines += ["", "| Model | Parameters | Training time | Inference / image |", "|---|---|---|---|"]
        for k, c in costs.items():
            lines.append(
                f"| {M[k]['name']} | {c['parameters']:,} {c['parameter_note']} | "
                f"{c['train_seconds'] / 60:.1f} min | {c['inference_ms_per_image']:.1f} ms |"
            )
    lines.append("")
    lines += [f'<img src="reports/figures/{f}" alt="{f}" width="900"/>\n' for f in figs]
    return "\n".join(lines)


def update_readme(readme: Path, block: str, start="<!-- RESULTS:START -->", end="<!-- RESULTS:END -->") -> bool:
    if not readme.exists():
        return False
    text = readme.read_text(encoding="utf-8")
    if start not in text or end not in text:
        return False
    pre, rest = text.split(start, 1)
    _, post = rest.split(end, 1)
    readme.write_text(f"{pre}{start}\n{block}\n{end}{post}", encoding="utf-8")
    return True


def build_report(cfg: Config, update_readme_file: bool = True) -> Path:
    cfg.ensure_dirs()
    out = cfg.figures_dir
    manifest = pd.read_csv(cfg.manifest_path)
    metrics = read_json(cfg.reports_dir / "metrics.json")
    preds = load_predictions(cfg)

    figs = [fig_dataset(manifest, out), fig_samples(manifest, out)]
    hist = cfg.artifacts_dir / "cnn_history.json"
    if hist.exists():
        figs.append(fig_training(read_json(hist), out))
    figs += [
        fig_comparison(metrics, out),
        fig_roc_pr(preds, metrics, out),
        fig_confusion(metrics, out),
        fig_subtypes(metrics, out),
    ]
    cam = fig_gradcam(cfg, manifest, out)
    if cam:
        figs.append(cam)
    log.info("Wrote %d figures to %s", len(figs), out)

    results_figs = [
        f.name
        for f in figs
        if f.name not in ("dataset_overview.png", "samples.png", "training_curves.png", "gradcam_gallery.png")
    ]
    md = results_markdown(cfg, manifest, metrics, results_figs)
    report = cfg.reports_dir / "RESULTS.md"
    report.write_text("# Results\n\n" + md.replace("reports/figures/", "figures/"), encoding="utf-8")
    if update_readme_file and update_readme(Path("README.md"), md):
        log.info("README.md results block updated")
    gallery = [f.name for f in figs if f.name in ("dataset_overview.png", "samples.png", "training_curves.png")]
    if update_readme_file and update_readme(
        Path("README.md"),
        "\n".join(f'<img src="reports/figures/{f}" alt="{f}" width="900"/>\n' for f in gallery),
        "<!-- DATA:START -->",
        "<!-- DATA:END -->",
    ):
        log.info("README.md dataset block updated")
    if cam and update_readme_file:
        update_readme(
            Path("README.md"),
            '<img src="reports/figures/gradcam_gallery.png" alt="Grad-CAM" width="900"/>',
            "<!-- GRADCAM:START -->",
            "<!-- GRADCAM:END -->",
        )
    return report

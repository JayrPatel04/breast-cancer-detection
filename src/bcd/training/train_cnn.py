"""Two-phase transfer learning for ResNet50.

Phase 1  (head)      backbone frozen, only the new classifier head learns.
Phase 2  (finetune)  layer3 + layer4 unfrozen, discriminative learning rates
                     (small for pretrained weights, larger for the head), cosine decay.

Model selection uses validation ROC-AUC with early stopping; the best checkpoint is then
used to write val/test probabilities (with test-time augmentation) for evaluation.
"""

from __future__ import annotations

import logging
import math
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from bcd.config import Config
from bcd.data.dataset import HistologyDataset, eval_transforms, train_transforms
from bcd.models.resnet import ResNet50Classifier
from bcd.utils import get_device, seed_everything, write_json

log = logging.getLogger(__name__)


def _loader(df, transform, cfg: Config, shuffle: bool) -> DataLoader:
    return DataLoader(
        HistologyDataset(df, transform),
        batch_size=cfg.cnn.batch_size,
        shuffle=shuffle,
        num_workers=cfg.cnn.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=cfg.cnn.num_workers > 0,
        drop_last=shuffle and len(df) > cfg.cnn.batch_size,
    )


def tta_views(x: torch.Tensor) -> list[torch.Tensor]:
    """Identity, flips and 90° rotation — label-preserving for histology."""
    return [x, torch.flip(x, dims=[-1]), torch.flip(x, dims=[-2]), torch.rot90(x, 1, dims=(-2, -1))]


@torch.no_grad()
def predict_proba(model: nn.Module, loader: DataLoader, device, tta: bool = False) -> np.ndarray:
    model.eval()
    out = []
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        views = tta_views(x) if tta else [x]
        probs = torch.stack([torch.softmax(model(v), 1)[:, 1] for v in views]).mean(0)
        out.append(probs.float().cpu())
    return torch.cat(out).numpy()


def train_cnn(cfg: Config, manifest: pd.DataFrame) -> dict:
    seed_everything(cfg.seed)
    cfg.ensure_dirs()
    device = get_device()
    amp = cfg.cnn.amp and device.type == "cuda"
    c = cfg.cnn
    log.info("Training ResNet50 on %s (AMP=%s)", device, amp)

    tr_df, va_df = manifest[manifest.split == "train"], manifest[manifest.split == "val"]
    train_dl = _loader(tr_df, train_transforms(c.image_size, c.resize), cfg, shuffle=True)
    val_dl = _loader(va_df, eval_transforms(c.image_size, c.resize), cfg, shuffle=False)

    model = ResNet50Classifier(pretrained=c.pretrained, dropout=c.dropout).to(device)
    weights = None
    if c.class_weighting:
        counts = np.bincount(tr_df.label, minlength=2).astype(float)
        weights = torch.tensor(counts.sum() / (2 * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=c.label_smoothing)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    history: list[dict] = []
    best = {"auc": -1.0, "epoch": -1}
    ckpt_path = cfg.models_dir / "resnet50_best.pt"
    patience = 0
    t_start = time.perf_counter()

    phases = [("head", c.head_epochs), ("finetune", c.finetune_epochs)]
    epoch = 0
    for phase, n_epochs in phases:
        if n_epochs <= 0:
            continue
        if phase == "head":
            model.freeze_backbone()
            optimizer = torch.optim.AdamW(model.param_groups(0.0, c.head_lr), weight_decay=c.weight_decay)
        else:
            model.unfreeze(c.unfreeze)
            optimizer = torch.optim.AdamW(
                model.param_groups(c.backbone_lr, c.finetune_head_lr), weight_decay=c.weight_decay
            )
            patience = 0
        steps = n_epochs * max(len(train_dl), 1)
        base = [g["lr"] for g in optimizer.param_groups]
        warm = max(1, len(train_dl) // 2)

        def lr_at(step: int, base=base, steps=steps, warm=warm) -> list[float]:
            f = step / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(steps - warm, 1)))
            return [b * f for b in base]

        log.info("Phase '%s': %s trainable parameters", phase, f"{model.count_parameters()['trainable']:,}")
        step = 0
        for _ in range(n_epochs):
            epoch += 1
            t0 = time.perf_counter()
            model.train()  # per-batch warm-up + cosine schedule below
            total, n = 0.0, 0
            for x, y in train_dl:
                for g, lr in zip(optimizer.param_groups, lr_at(step), strict=True):
                    g["lr"] = lr
                step += 1
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                    loss = criterion(model(x), y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                total += loss.item() * len(y)
                n += len(y)
            train_loss = total / max(n, 1)

            val_prob = predict_proba(model, val_dl, device)
            y_val = va_df.label.values
            val_auc = roc_auc_score(y_val, val_prob) if len(set(y_val)) > 1 else float("nan")
            val_acc = float(((val_prob >= 0.5).astype(int) == y_val).mean())
            val_loss = float(
                nn.functional.binary_cross_entropy(
                    torch.tensor(val_prob).clamp(1e-6, 1 - 1e-6), torch.tensor(y_val, dtype=torch.float32)
                )
            )
            history.append(
                {
                    "epoch": epoch,
                    "phase": phase,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_auc": val_auc,
                    "val_acc": val_acc,
                    "seconds": time.perf_counter() - t0,
                }
            )
            log.info(
                "epoch %2d [%s] loss %.4f | val loss %.4f auc %.4f acc %.4f | %.0fs",
                epoch,
                phase,
                train_loss,
                val_loss,
                val_auc,
                val_acc,
                history[-1]["seconds"],
            )

            score = val_auc if not math.isnan(val_auc) else val_acc
            if score > best["auc"]:
                best = {"auc": score, "epoch": epoch}
                patience = 0
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "dropout": c.dropout,
                        "epoch": epoch,
                        "val_auc": score,
                        "image_size": c.image_size,
                        "resize": c.resize,
                        "classes": ["benign", "malignant"],
                    },
                    ckpt_path,
                )
            elif phase == "finetune":
                patience += 1
                if patience >= c.early_stopping_patience:
                    log.info("Early stopping at epoch %d (best %d)", epoch, best["epoch"])
                    break

    train_seconds = time.perf_counter() - t_start
    write_json(cfg.artifacts_dir / "cnn_history.json", history)

    # ---- predictions from the best checkpoint
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    eval_df = manifest[manifest.split.isin(["val", "test"])]
    eval_dl = _loader(eval_df, eval_transforms(c.image_size, c.resize), cfg, shuffle=False)
    t0 = time.perf_counter()
    prob = predict_proba(model, eval_dl, device, tta=c.tta)
    infer_ms = (time.perf_counter() - t0) / max(len(eval_df), 1) * 1000
    preds = eval_df[["filename", "patient_id", "subtype", "split", "label"]].copy()
    preds["prob"] = prob
    preds.to_csv(cfg.predictions_dir / "resnet50.csv", index=False)

    params = model.count_parameters()
    summary = {
        "best_epoch": best["epoch"],
        "best_val_auc": best["auc"],
        "epochs_run": epoch,
        "train_seconds": train_seconds,
        "inference_ms_per_image": infer_ms,
        "inference_device": device.type,
        "tta_views": 4 if c.tta else 1,
        "parameters": params["total"],
        "parameter_note": "network weights",
    }
    write_json(cfg.artifacts_dir / "cnn_summary.json", summary)
    return summary

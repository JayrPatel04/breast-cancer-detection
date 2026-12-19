"""Command-line entry point:  bcd <stage> [--config configs/default.yaml]

Stages: prepare → features → baselines → train → evaluate → report   (or: all)
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from bcd.config import Config, load_config
from bcd.data.breakhis import assert_no_patient_leakage, build_manifest, split_manifest, split_summary
from bcd.utils import seed_everything, setup_logging, timer

log = logging.getLogger("bcd")


def stage_prepare(cfg: Config) -> pd.DataFrame:
    cfg.ensure_dirs()
    df = build_manifest(cfg.data.root, cfg.data.magnification)
    df = split_manifest(df, cfg.data.split_strategy, cfg.data.val_size, cfg.data.test_size, cfg.seed)
    if cfg.data.split_strategy == "patient":
        assert_no_patient_leakage(df)
    df.to_csv(cfg.manifest_path, index=False)
    log.info(
        "Manifest: %d images, %d patients → %s\n%s",
        len(df),
        df.patient_id.nunique(),
        cfg.manifest_path,
        split_summary(df).to_string(),
    )
    return df


def stage_features(cfg: Config) -> None:
    from bcd.features.handcrafted import extract_many, feature_names

    df = pd.read_csv(cfg.manifest_path)
    log.info("Extracting %d handcrafted features from %d images…", len(feature_names()), len(df))
    with timer() as t:
        X = extract_many(df.path.tolist(), tuple(cfg.baselines.feature_size))
    np.savez_compressed(
        cfg.features_path, X=X, filenames=df.filename.values, seconds_per_image=t["seconds"] / len(df) * _workers()
    )
    log.info("Features %s saved to %s (%.1fs)", X.shape, cfg.features_path, t["seconds"])


def _workers() -> int:
    import os

    return os.cpu_count() or 1


def stage_baselines(cfg: Config) -> None:
    from bcd.models.baselines import train_baselines

    df = pd.read_csv(cfg.manifest_path)
    data = np.load(cfg.features_path, allow_pickle=True)
    assert (data["filenames"] == df.filename.values).all(), "features out of sync — rerun `bcd features`"
    train_baselines(cfg, df, data["X"], float(data["seconds_per_image"]))


def stage_train(cfg: Config) -> None:
    from bcd.training.train_cnn import train_cnn

    train_cnn(cfg, pd.read_csv(cfg.manifest_path))


def stage_evaluate(cfg: Config) -> None:
    from bcd.evaluation.evaluate import evaluate, verdict

    res = evaluate(cfg)
    for line in verdict(res):
        log.info(line)


def stage_report(cfg: Config) -> None:
    from bcd.evaluation.report import build_report

    log.info("Report written to %s", build_report(cfg))


def stage_export(cfg: Config) -> None:
    """Write deployment-size artifacts: fp16 ResNet50 weights (~47 MB) and compressed baselines."""
    import joblib
    import torch

    src = cfg.models_dir / "resnet50_best.pt"
    if src.exists():
        ckpt = torch.load(src, map_location="cpu", weights_only=False)
        ckpt["state_dict"] = {k: (v.half() if v.is_floating_point() else v) for k, v in ckpt["state_dict"].items()}
        torch.save(ckpt, cfg.models_dir / "resnet50_fp16.pt")
    for name in ("random_forest", "svm"):
        f = cfg.models_dir / f"{name}.joblib"
        if f.exists():
            joblib.dump(joblib.load(f), f, compress=3)
    for f in sorted(cfg.models_dir.iterdir()):
        log.info("%-24s %7.1f MB", f.name, f.stat().st_size / 1e6)


STAGES = {
    "prepare": stage_prepare,
    "features": stage_features,
    "baselines": stage_baselines,
    "train": stage_train,
    "evaluate": stage_evaluate,
    "report": stage_report,
    "export": stage_export,
}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="bcd", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=[*STAGES, "all"])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--data-root", default=None, help="override data.root")
    ap.add_argument("--split", choices=["patient", "image"], default=None, help="override split strategy")
    args = ap.parse_args(argv)

    setup_logging()
    cfg = load_config(args.config)
    if args.data_root:
        cfg.data.root = args.data_root
    if args.split:
        cfg.data.split_strategy = args.split
    seed_everything(cfg.seed)
    for name in STAGES if args.stage == "all" else [args.stage]:
        log.info("━━ stage: %s ━━", name)
        STAGES[name](cfg)


if __name__ == "__main__":
    main()

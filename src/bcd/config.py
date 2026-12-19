"""Typed experiment configuration (YAML → Pydantic)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class DataCfg(BaseModel):
    root: Path = Path("data/BreaKHis_v1")
    magnification: Literal["40X", "100X", "200X", "400X", "all"] = "40X"
    split_strategy: Literal["patient", "image"] = "patient"
    val_size: float = Field(0.15, gt=0, lt=0.5)
    test_size: float = Field(0.15, gt=0, lt=0.5)


class CNNCfg(BaseModel):
    architecture: Literal["resnet50"] = "resnet50"
    pretrained: bool = True
    image_size: int = 224
    resize: int = 256
    batch_size: int = 32
    num_workers: int = 4
    dropout: float = 0.3
    label_smoothing: float = 0.05
    class_weighting: bool = True
    head_epochs: int = 3
    head_lr: float = 1e-3
    finetune_epochs: int = 17
    unfreeze: list[str] = ["layer3", "layer4"]
    backbone_lr: float = 1e-4
    finetune_head_lr: float = 5e-4
    weight_decay: float = 1e-4
    early_stopping_patience: int = 6
    tta: bool = True
    amp: bool = True


class RFGrid(BaseModel):
    n_estimators: list[int] = [300, 600]
    max_depth: list[int | None] = [None, 20]
    min_samples_leaf: list[int] = [1, 3]
    max_features: list[str | float] = ["sqrt", 0.2]


class SVMGrid(BaseModel):
    C: list[float] = [0.5, 2, 8, 32]
    gamma: list[str | float] = ["scale", 0.003, 0.01]


class BaselineCfg(BaseModel):
    feature_size: tuple[int, int] = (230, 350)
    cv_folds: int = 5
    random_forest: RFGrid = RFGrid()
    svm: SVMGrid = SVMGrid()


class EvalCfg(BaseModel):
    threshold: Literal["auto"] | float = "auto"
    bootstrap: int = 2000


class Config(BaseModel):
    seed: int = 42
    data: DataCfg = DataCfg()
    artifacts_dir: Path = Path("artifacts")
    reports_dir: Path = Path("reports")
    cnn: CNNCfg = CNNCfg()
    baselines: BaselineCfg = BaselineCfg()
    evaluation: EvalCfg = EvalCfg()

    # ---- derived paths -------------------------------------------------
    @property
    def manifest_path(self) -> Path:
        return self.artifacts_dir / "manifest.csv"

    @property
    def features_path(self) -> Path:
        return self.artifacts_dir / "features.npz"

    @property
    def models_dir(self) -> Path:
        return self.artifacts_dir / "models"

    @property
    def predictions_dir(self) -> Path:
        return self.artifacts_dir / "predictions"

    @property
    def figures_dir(self) -> Path:
        return self.reports_dir / "figures"

    def ensure_dirs(self) -> None:
        for p in (self.artifacts_dir, self.models_dir, self.predictions_dir, self.figures_dir):
            p.mkdir(parents=True, exist_ok=True)


def load_config(path: str | Path = "configs/default.yaml", **overrides) -> Config:
    raw = yaml.safe_load(Path(path).read_text()) if path and Path(path).exists() else {}
    cfg = Config.model_validate(raw or {})
    return cfg.model_copy(update=overrides) if overrides else cfg

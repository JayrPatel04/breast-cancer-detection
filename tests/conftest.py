from __future__ import annotations

import pytest

from bcd.config import Config, load_config
from tests.synthetic import make_dataset


@pytest.fixture(scope="session")
def data_root(tmp_path_factory):
    return make_dataset(tmp_path_factory.mktemp("breakhis"))


def tiny_config(tmp_path, data_root) -> Config:
    cfg = load_config("configs/default.yaml")
    cfg = cfg.model_copy(deep=True)
    cfg.data.root = data_root
    cfg.data.val_size = 0.2
    cfg.data.test_size = 0.25
    cfg.artifacts_dir = tmp_path / "artifacts"
    cfg.reports_dir = tmp_path / "reports"
    c = cfg.cnn
    c.pretrained = False  # no network access in tests
    c.image_size, c.resize, c.batch_size, c.num_workers = 64, 72, 8, 0
    c.head_epochs, c.finetune_epochs, c.amp = 1, 1, False
    cfg.baselines.feature_size = (64, 96)
    cfg.baselines.cv_folds = 2
    cfg.baselines.random_forest.n_estimators = [50]
    cfg.baselines.random_forest.max_depth = [None]
    cfg.baselines.random_forest.min_samples_leaf = [1]
    cfg.baselines.random_forest.max_features = ["sqrt"]
    cfg.baselines.svm.C = [1.0]
    cfg.baselines.svm.gamma = ["scale"]
    cfg.evaluation.bootstrap = 100
    return cfg


@pytest.fixture()
def cfg(tmp_path, data_root) -> Config:
    return tiny_config(tmp_path, data_root)

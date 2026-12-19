import numpy as np
import torch
from PIL import Image

from bcd.explain.gradcam import GradCAM, overlay
from bcd.features.handcrafted import extract, feature_names
from bcd.models.resnet import ResNet50Classifier


def test_resnet_head_and_freezing():
    m = ResNet50Classifier(pretrained=False)
    assert m(torch.randn(2, 3, 64, 64)).shape == (2, 2)
    m.freeze_backbone()
    head_only = m.count_parameters()["trainable"]
    assert head_only == 2048 * 2 + 2
    m.unfreeze(["layer4"])
    assert m.count_parameters()["trainable"] > head_only
    assert not any(p.requires_grad for p in m.backbone.layer1.parameters())


def test_frozen_batchnorm_stays_in_eval_mode():
    m = ResNet50Classifier(pretrained=False)
    m.freeze_backbone()
    m.train()
    assert not m.backbone.bn1.training
    m.unfreeze(["layer4"])
    m.train()
    assert m.backbone.layer4[0].bn1.training and not m.backbone.layer1[0].bn1.training


def test_discriminative_learning_rates():
    m = ResNet50Classifier(pretrained=False)
    m.freeze_backbone()
    m.unfreeze(["layer4"])
    groups = m.param_groups(1e-4, 1e-3)
    assert [g["lr"] for g in groups] == [1e-3, 1e-4]


def test_handcrafted_features_are_finite_and_named():
    rgb = (np.random.default_rng(0).random((64, 96, 3)) * 255).astype(np.uint8)
    f = extract(rgb)
    assert f.shape == (len(feature_names()),) and np.isfinite(f).all()


def test_gradcam_heatmap():
    m = ResNet50Classifier(pretrained=False).eval()
    cam = GradCAM(m, m.gradcam_layer)(torch.randn(1, 3, 64, 64), target=1)
    assert cam.shape == (64, 64) and cam.min() >= 0 and cam.max() <= 1
    out = overlay(Image.new("RGB", (64, 64), "white"), cam)
    assert out.size == (64, 64)

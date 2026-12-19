"""Grad-CAM (Selvaraju et al., ICCV 2017): which tissue regions drove the prediction."""

from __future__ import annotations

import numpy as np
import torch
from matplotlib import colormaps
from PIL import Image
from torch import nn


class GradCAM:
    def __init__(self, model: nn.Module, layer: nn.Module) -> None:
        self.model = model
        self._acts: torch.Tensor | None = None
        self._grads: torch.Tensor | None = None
        layer.register_forward_hook(self._save_acts)
        layer.register_full_backward_hook(self._save_grads)

    def _save_acts(self, _m, _i, out):
        self._acts = out.detach()

    def _save_grads(self, _m, _gi, go):
        self._grads = go[0].detach()

    def __call__(self, x: torch.Tensor, target: int = 1) -> np.ndarray:
        """x: (1, 3, H, W) normalised tensor → heat map (H, W) in [0, 1] for class `target`."""
        self.model.eval()
        x = x.requires_grad_(True)
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        logits[0, target].backward()
        weights = self._grads.mean(dim=(2, 3), keepdim=True)  # type: ignore[union-attr]
        cam = torch.relu((weights * self._acts).sum(1, keepdim=True))  # type: ignore[operator]
        cam = torch.nn.functional.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].cpu().numpy()
        cam -= cam.min()
        return cam / cam.max() if cam.max() > 0 else cam


def overlay(image: Image.Image, cam: np.ndarray, alpha: float = 0.45, cmap: str = "jet") -> Image.Image:
    """Blend a heat map onto the (resized) RGB image."""
    img = np.asarray(image.convert("RGB").resize(cam.shape[::-1]), dtype=np.float32) / 255
    heat = colormaps[cmap](cam)[..., :3]
    out = (1 - alpha) * img + alpha * heat
    return Image.fromarray((out * 255).clip(0, 255).astype(np.uint8))

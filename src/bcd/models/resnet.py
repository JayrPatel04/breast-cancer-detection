"""ResNet50 transfer-learning classifier."""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50


class ResNet50Classifier(nn.Module):
    """ImageNet-pretrained ResNet50 with a new dropout + linear head for 2 classes."""

    def __init__(self, num_classes: int = 2, pretrained: bool = True, dropout: float = 0.3) -> None:
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        self.backbone = resnet50(weights=weights)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, num_classes))

    @property
    def head(self) -> nn.Module:
        return self.backbone.fc

    @property
    def gradcam_layer(self) -> nn.Module:
        return self.backbone.layer4[-1]

    def train(self, mode: bool = True):
        """Keep BatchNorm statistics of fully-frozen blocks fixed (standard transfer-learning
        practice: the small histology batches should not overwrite ImageNet statistics)."""
        super().train(mode)
        if mode:
            for m in self.backbone.modules():
                if isinstance(m, nn.BatchNorm2d) and not any(p.requires_grad for p in m.parameters()):
                    m.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    # ---- transfer-learning schedule --------------------------------------
    def freeze_backbone(self) -> None:
        for name, p in self.backbone.named_parameters():
            p.requires_grad = name.startswith("fc.")

    def unfreeze(self, stages: list[str]) -> None:
        for name, p in self.backbone.named_parameters():
            if name.startswith("fc.") or any(name.startswith(f"{s}.") for s in stages):
                p.requires_grad = True

    def param_groups(self, backbone_lr: float, head_lr: float) -> list[dict]:
        head = [p for n, p in self.backbone.named_parameters() if n.startswith("fc.") and p.requires_grad]
        body = [p for n, p in self.backbone.named_parameters() if not n.startswith("fc.") and p.requires_grad]
        groups = [{"params": head, "lr": head_lr}]
        if body:
            groups.append({"params": body, "lr": backbone_lr})
        return groups

    def count_parameters(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}


def load_checkpoint(path, device="cpu") -> tuple[ResNet50Classifier, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = ResNet50Classifier(pretrained=False, dropout=ckpt.get("dropout", 0.3))
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ckpt["state_dict"].items()})
    model.to(device).eval()
    return model, ckpt

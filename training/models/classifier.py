"""
training/models/classifier.py
SkinLesionClassifier — wraps timm/torchvision backbone with:
  - Configurable architecture (MobileNetV3, ResNet50, EfficientNet-B0)
  - Backbone freeze/unfreeze for warmup training
  - Criterion / optimizer / scheduler builders
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torchvision import models


class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing: float = 0.1, weight=None):
        super().__init__()
        self.smoothing = smoothing
        self.weight = weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        n_classes = pred.size(1)
        log_prob = nn.functional.log_softmax(pred, dim=1)
        with torch.no_grad():
            smooth_target = torch.full_like(log_prob, self.smoothing / (n_classes - 1))
            smooth_target.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing)
        loss = -(smooth_target * log_prob).sum(dim=1)
        if self.weight is not None:
            loss = loss * self.weight[target]
        return loss.mean()


class SkinLesionClassifier(nn.Module):
    SUPPORTED = {
        "mobilenetv3_large": models.mobilenet_v3_large,
        "mobilenetv3_small": models.mobilenet_v3_small,
        "resnet50": models.resnet50,
        "efficientnet_b0": models.efficientnet_b0,
    }

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        model_name = cfg["model"]["name"]
        num_classes = cfg["model"]["num_classes"]
        pretrained = cfg["model"]["pretrained"]

        if model_name not in self.SUPPORTED:
            raise ValueError(f"Unsupported model '{model_name}'. Choose from: {list(self.SUPPORTED)}")

        weights = "IMAGENET1K_V1" if pretrained else None
        self.backbone = self.SUPPORTED[model_name](weights=weights)

        # Replace classifier head
        if "mobilenet" in model_name:
            in_features = self.backbone.classifier[-1].in_features
            self.backbone.classifier[-1] = nn.Sequential(
                nn.Dropout(p=cfg["model"]["dropout"]),
                nn.Linear(in_features, num_classes),
            )
            self._feature_layers = self.backbone.features
        elif "resnet" in model_name:
            in_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Sequential(
                nn.Dropout(p=cfg["model"]["dropout"]),
                nn.Linear(in_features, num_classes),
            )
            self._feature_layers = nn.Sequential(*list(self.backbone.children())[:-2])
        elif "efficientnet" in model_name:
            in_features = self.backbone.classifier[-1].in_features
            self.backbone.classifier[-1] = nn.Sequential(
                nn.Dropout(p=cfg["model"]["dropout"]),
                nn.Linear(in_features, num_classes),
            )
            self._feature_layers = self.backbone.features

        # Freeze backbone for warmup
        if cfg["model"]["freeze_backbone_epochs"] > 0:
            self.freeze_backbone()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def freeze_backbone(self):
        for param in self._feature_layers.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self):
        for param in self._feature_layers.parameters():
            param.requires_grad = True

    def build_criterion(self, class_weights=None) -> nn.Module:
        loss_cfg = self.cfg["loss"]
        if loss_cfg["name"] == "label_smoothing_cross_entropy":
            return LabelSmoothingCrossEntropy(smoothing=loss_cfg["smoothing"], weight=class_weights)
        return nn.CrossEntropyLoss(weight=class_weights)

    def build_optimizer(self):
        opt_cfg = self.cfg["optimizer"]
        if opt_cfg["name"] == "adamw":
            return AdamW(
                filter(lambda p: p.requires_grad, self.parameters()),
                lr=opt_cfg["lr"],
                weight_decay=opt_cfg["weight_decay"],
            )
        raise ValueError(f"Unknown optimizer: {opt_cfg['name']}")

    def build_scheduler(self):
        sched_cfg = self.cfg["scheduler"]
        optimizer = self.build_optimizer()
        if sched_cfg["name"] == "cosine_annealing_warm_restarts":
            return CosineAnnealingWarmRestarts(
                optimizer,
                T_0=sched_cfg["T_0"],
                T_mult=sched_cfg["T_mult"],
                eta_min=sched_cfg["eta_min"],
            )
        raise ValueError(f"Unknown scheduler: {sched_cfg['name']}")

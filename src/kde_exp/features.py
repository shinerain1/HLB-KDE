from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models


def _load_resnet(backbone: str) -> nn.Module:
    key = backbone.lower()
    if key == "resnet18":
        return models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    if key == "resnet34":
        return models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
    if key == "resnet50":
        return models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    if key == "wide_resnet50_2":
        return models.wide_resnet50_2(weights=models.Wide_ResNet50_2_Weights.IMAGENET1K_V2)
    raise ValueError(f"Unsupported backbone: {backbone}")


class ResNetFeatureExtractor(nn.Module):
    def __init__(self, backbone: str, layers: list[str]) -> None:
        super().__init__()
        self.model = _load_resnet(backbone)
        self.model.eval()
        self.layers = layers
        for p in self.model.parameters():
            p.requires_grad = False
        named_modules = dict(self.model.named_modules())
        self._features: dict[str, torch.Tensor] = {}
        self._hook_handles: list[torch.utils.hooks.RemovableHandle] = []
        for layer_name in layers:
            if layer_name not in named_modules:
                raise KeyError(f"Layer '{layer_name}' not found in backbone.")
            handle = named_modules[layer_name].register_forward_hook(
                self._make_hook(layer_name)
            )
            self._hook_handles.append(handle)

    def _make_hook(self, name: str):
        def hook(_module, _input, output):
            self._features[name] = output

        return hook

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        self._features = {}
        _ = self.model(x)
        return {k: v for k, v in self._features.items()}


def gap_pool(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 4:
        return x.mean(dim=(2, 3))
    if x.ndim == 2:
        return x
    raise ValueError(f"Unsupported feature shape: {tuple(x.shape)}")


@dataclass
class ExtractedFeatures:
    features: dict[str, torch.Tensor]
    labels: np.ndarray


def extract_pooled_features(
    loader: DataLoader,
    extractor: ResNetFeatureExtractor,
    device: torch.device,
    layer_names: list[str],
    max_samples: int | None = None,
) -> ExtractedFeatures:
    extractor = extractor.to(device)
    extractor.eval()
    storage: dict[str, list[torch.Tensor]] = {name: [] for name in layer_names}
    labels: list[int] = []
    total = 0
    with torch.no_grad():
        for batch in loader:
            if isinstance(batch, dict):
                images = batch["image"]
                batch_labels = batch["label"]
            else:
                images, batch_labels = batch[0], batch[1]
            images = images.to(device, non_blocking=True)
            feats = extractor(images)
            pooled = {name: gap_pool(feats[name]).cpu() for name in layer_names}
            bsz = images.shape[0]
            if max_samples is not None and total + bsz > max_samples:
                keep = max_samples - total
                if keep <= 0:
                    break
                for name in layer_names:
                    storage[name].append(pooled[name][:keep])
                labels.extend(torch.as_tensor(batch_labels)[:keep].tolist())
                total += keep
                break
            for name in layer_names:
                storage[name].append(pooled[name])
            labels.extend(torch.as_tensor(batch_labels).tolist())
            total += bsz
    out = {name: torch.cat(storage[name], dim=0).float() for name in layer_names}
    return ExtractedFeatures(features=out, labels=np.asarray(labels, dtype=np.int64))


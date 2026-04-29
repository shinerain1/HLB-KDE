from __future__ import annotations

import numpy as np
import torch
from sklearn.decomposition import PCA


class LayerPCAProjector:
    def __init__(self, pca_dim: int, seed: int = 42) -> None:
        self.pca_dim = pca_dim
        self.seed = seed
        self.projectors: dict[str, PCA] = {}

    def fit(self, features: dict[str, torch.Tensor]) -> None:
        self.projectors = {}
        for name, value in features.items():
            arr = value.numpy()
            dim = min(self.pca_dim, arr.shape[1], arr.shape[0])
            pca = PCA(n_components=dim, random_state=self.seed, svd_solver="auto")
            pca.fit(arr)
            self.projectors[name] = pca

    def transform(self, features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for name, value in features.items():
            pca = self.projectors[name]
            arr = pca.transform(value.numpy())
            out[name] = torch.from_numpy(arr).float()
        return out


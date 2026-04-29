from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.neighbors import KernelDensity
from sklearn.preprocessing import StandardScaler


def _concat_layers(features: dict[str, torch.Tensor], layer_names: list[str]) -> np.ndarray:
    parts = [features[name].numpy() for name in layer_names]
    return np.concatenate(parts, axis=1)


@dataclass
class DetectorReport:
    method: str
    details: dict


class DFKDEBaseline:
    """Anomalib-style DFKDE baseline: GAP feature -> PCA -> scaling -> Gaussian KDE."""

    def __init__(self, layer: str, n_pca_components: int = 16) -> None:
        self.method = "baseline_dfkde"
        self.layer = layer
        self.n_pca_components = n_pca_components
        self.scaler = StandardScaler()
        self.pca: PCA | None = None
        self.kde: KernelDensity | None = None
        self.bandwidth: float = 1.0

    def fit(self, train_features: dict[str, torch.Tensor]) -> DetectorReport:
        x = train_features[self.layer].numpy()
        n, d = x.shape
        n_comp = max(2, min(self.n_pca_components, n, d))
        self.pca = PCA(n_components=n_comp, random_state=42)
        x = self.pca.fit_transform(x)
        x = self.scaler.fit_transform(x)
        sigma = float(np.mean(np.std(x, axis=0) + 1e-8))
        # Silverman-like rule for multivariate KDE
        self.bandwidth = max(1e-3, (n ** (-1.0 / (n_comp + 4))) * sigma)
        self.kde = KernelDensity(kernel="gaussian", bandwidth=self.bandwidth)
        self.kde.fit(x)
        return DetectorReport(
            method=self.method,
            details={
                "layer": self.layer,
                "n_pca_components": n_comp,
                "bandwidth": self.bandwidth,
            },
        )

    def score(self, features: dict[str, torch.Tensor]) -> np.ndarray:
        if self.kde is None or self.pca is None:
            raise RuntimeError("Detector is not fitted.")
        x = features[self.layer].numpy()
        x = self.pca.transform(x)
        x = self.scaler.transform(x)
        log_density = self.kde.score_samples(x)
        return -log_density


class PadimGaussianBaseline:
    """Anomalib-inspired PaDiM proxy: multi-layer feature Gaussian + Mahalanobis."""

    def __init__(self, layer_names: list[str]) -> None:
        self.method = "baseline_padim"
        self.layer_names = layer_names
        self.cov = LedoitWolf(store_precision=True)
        self.mean: np.ndarray | None = None
        self.precision: np.ndarray | None = None

    def fit(self, train_features: dict[str, torch.Tensor]) -> DetectorReport:
        x = _concat_layers(train_features, self.layer_names)
        self.cov.fit(x)
        self.mean = self.cov.location_
        self.precision = self.cov.precision_
        return DetectorReport(
            method=self.method,
            details={"layers": self.layer_names, "feature_dim": int(x.shape[1])},
        )

    def score(self, features: dict[str, torch.Tensor]) -> np.ndarray:
        if self.mean is None or self.precision is None:
            raise RuntimeError("Detector is not fitted.")
        x = _concat_layers(features, self.layer_names)
        diff = x - self.mean
        score = np.einsum("bi,ij,bj->b", diff, self.precision, diff)
        return score


class PatchCoreKNNBaseline:
    """Anomalib-inspired PatchCore proxy: memory bank + kNN distance."""

    def __init__(self, layer_names: list[str], k: int = 9, coreset_ratio: float = 0.1) -> None:
        self.method = "baseline_patchcore"
        self.layer_names = layer_names
        self.k = k
        self.coreset_ratio = coreset_ratio
        self.memory: np.ndarray | None = None

    def fit(self, train_features: dict[str, torch.Tensor]) -> DetectorReport:
        x = _concat_layers(train_features, self.layer_names)
        n = x.shape[0]
        if self.coreset_ratio < 1.0:
            m = max(100, int(n * self.coreset_ratio))
            idx = np.random.default_rng(42).choice(n, size=min(m, n), replace=False)
            x = x[idx]
        self.memory = x.astype(np.float32)
        return DetectorReport(
            method=self.method,
            details={
                "layers": self.layer_names,
                "k": self.k,
                "coreset_size": int(self.memory.shape[0]),
            },
        )

    def score(self, features: dict[str, torch.Tensor]) -> np.ndarray:
        if self.memory is None:
            raise RuntimeError("Detector is not fitted.")
        q = _concat_layers(features, self.layer_names).astype(np.float32)
        # chunked brute-force kNN on CPU
        chunk = 256
        all_scores: list[np.ndarray] = []
        mem = self.memory
        k = min(self.k, mem.shape[0])
        for i in range(0, q.shape[0], chunk):
            qb = q[i : i + chunk]
            dist2 = (
                np.sum(qb**2, axis=1, keepdims=True)
                - 2.0 * qb @ mem.T
                + np.sum(mem**2, axis=1, keepdims=True).T
            )
            dist2 = np.maximum(dist2, 0.0)
            if k == 1:
                knn = np.min(dist2, axis=1)
            else:
                idx = np.argpartition(dist2, kth=k - 1, axis=1)[:, :k]
                knn = np.take_along_axis(dist2, idx, axis=1).mean(axis=1)
            all_scores.append(np.sqrt(knn))
        return np.concatenate(all_scores, axis=0)


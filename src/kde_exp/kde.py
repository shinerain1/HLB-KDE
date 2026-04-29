from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .config import BandwidthConfig


def _softplus_inverse(x: torch.Tensor) -> torch.Tensor:
    eps = torch.finfo(x.dtype).eps
    x = torch.clamp(x, min=eps)
    return torch.log(torch.expm1(x))


def _sample_subset(x: torch.Tensor, max_points: int, seed: int) -> torch.Tensor:
    if x.shape[0] <= max_points:
        return x
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(x.shape[0], generator=g)[:max_points]
    return x[idx]


def estimate_h0_knn(x: torch.Tensor, max_points: int, seed: int) -> float:
    subset = _sample_subset(x, max_points=max_points, seed=seed)
    if subset.shape[0] < 2:
        return 1.0
    dist = torch.cdist(subset, subset, p=2)
    dist.fill_diagonal_(float("inf"))
    nn = dist.min(dim=1).values
    h0 = float(nn.mean().item())
    return max(h0, 1e-6)


def _loo_nll(batch: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    bsz, dim = batch.shape
    dist2 = torch.cdist(batch, batch, p=2).pow(2)
    log_const = -0.5 * dim * math.log(2.0 * math.pi) - dim * torch.log(h)
    log_kernel = log_const - dist2 / (2.0 * (h ** 2))
    diag = torch.arange(bsz, device=batch.device)
    log_kernel[diag, diag] = -torch.inf
    logp = torch.logsumexp(log_kernel, dim=1) - math.log(bsz - 1)
    return -logp.mean()


def _log_density(
    query: torch.Tensor,
    memory: torch.Tensor,
    h: float,
    device: torch.device,
    chunk_size: int = 256,
) -> torch.Tensor:
    if memory.shape[0] == 0:
        raise RuntimeError("Memory bank is empty.")
    h_t = torch.tensor(h, dtype=torch.float32, device=device)
    dim = memory.shape[1]
    log_const = -0.5 * dim * math.log(2.0 * math.pi) - dim * torch.log(h_t)
    n = memory.shape[0]
    mem = memory.to(device)
    out = []
    for start in range(0, query.shape[0], chunk_size):
        q = query[start : start + chunk_size].to(device)
        dist2 = torch.cdist(q, mem, p=2).pow(2)
        log_kernel = log_const - dist2 / (2.0 * (h_t ** 2))
        logp = torch.logsumexp(log_kernel, dim=1) - math.log(n)
        out.append(logp.cpu())
    return torch.cat(out, dim=0)


@dataclass
class FitReport:
    method: str
    active_layers: list[str]
    bandwidths: dict[str, float]
    h0: dict[str, float]


class HierarchicalKDE:
    def __init__(
        self,
        method: str,
        layer_names: list[str],
        bandwidth_cfg: BandwidthConfig,
        seed: int,
        device: torch.device,
    ) -> None:
        self.method = method
        self.layer_names = layer_names
        self.bandwidth_cfg = bandwidth_cfg
        self.seed = seed
        self.device = device
        self.active_layers: list[str] = []
        self.h0: dict[str, float] = {}
        self.bandwidths: dict[str, float] = {}
        self.memory: dict[str, torch.Tensor] = {}

    def fit(self, train_features: dict[str, torch.Tensor]) -> FitReport:
        if self.method == "single_layer":
            self.active_layers = [self.layer_names[-1]]
        else:
            self.active_layers = list(self.layer_names)

        self.memory = {k: train_features[k].float().cpu() for k in self.active_layers}
        self.h0 = {
            k: estimate_h0_knn(v, self.bandwidth_cfg.max_init_points, self.seed)
            for k, v in self.memory.items()
        }

        if self.method == "rule_based":
            self.bandwidths = dict(self.h0)
        elif self.method == "cross_validated":
            self.bandwidths = self._fit_cross_validated()
        elif self.method in {"shared_bandwidth", "ours_no_reg", "ours"}:
            shared = self.method == "shared_bandwidth"
            use_reg = self.method == "ours"
            self.bandwidths = self._fit_learned(shared=shared, use_reg=use_reg)
        elif self.method == "single_layer":
            only = self.active_layers[0]
            self.bandwidths = {only: self.h0[only]}
        else:
            raise ValueError(f"Unsupported method: {self.method}")

        return FitReport(
            method=self.method,
            active_layers=self.active_layers,
            bandwidths=self.bandwidths,
            h0=self.h0,
        )

    def _fit_cross_validated(self) -> dict[str, float]:
        n = next(iter(self.memory.values())).shape[0]
        g = torch.Generator().manual_seed(self.seed)
        perm = torch.randperm(n, generator=g)
        val_size = max(2, int(n * self.bandwidth_cfg.cv_val_ratio))
        train_size = max(2, n - val_size)
        train_idx = perm[:train_size]
        val_idx = perm[train_size : train_size + val_size]
        out: dict[str, float] = {}
        for layer in self.active_layers:
            x = self.memory[layer]
            mem = x[train_idx]
            val = x[val_idx]
            base = self.h0[layer]
            best_h = base
            best_ll = -float("inf")
            for s in self.bandwidth_cfg.cv_scales:
                h = max(self.bandwidth_cfg.h_min, s * base)
                ll = _log_density(
                    query=val, memory=mem, h=h, device=self.device, chunk_size=256
                ).mean()
                score = float(ll.item())
                if score > best_ll:
                    best_ll = score
                    best_h = h
            out[layer] = best_h
        return out

    def _fit_learned(self, shared: bool, use_reg: bool) -> dict[str, float]:
        n = next(iter(self.memory.values())).shape[0]
        if n < 2:
            return {k: max(self.bandwidth_cfg.h_min, v) for k, v in self.h0.items()}
        h_min = self.bandwidth_cfg.h_min
        h0_vec = torch.tensor(
            [self.h0[name] for name in self.active_layers], device=self.device
        )
        if shared:
            init_h = torch.tensor([float(h0_vec.mean().item())], device=self.device)
            rho = torch.nn.Parameter(_softplus_inverse(torch.clamp(init_h - h_min, min=1e-6)))
        else:
            init_h = torch.clamp(h0_vec - h_min, min=1e-6)
            rho = torch.nn.Parameter(_softplus_inverse(init_h))
        optimizer = torch.optim.Adam([rho], lr=self.bandwidth_cfg.lr)

        g = torch.Generator().manual_seed(self.seed)
        bs = min(self.bandwidth_cfg.loo_batch_size, n)
        for _ in range(self.bandwidth_cfg.epochs):
            perm = torch.randperm(n, generator=g)
            for start in range(0, n, bs):
                idx = perm[start : start + bs]
                if idx.numel() < 2:
                    continue
                optimizer.zero_grad()
                h_vals = h_min + F.softplus(rho)
                if shared:
                    h_layer = [h_vals[0] for _ in self.active_layers]
                else:
                    h_layer = [h_vals[i] for i in range(len(self.active_layers))]
                loss = torch.tensor(0.0, device=self.device)
                for li, layer in enumerate(self.active_layers):
                    batch = self.memory[layer][idx].to(self.device)
                    loss = loss + _loo_nll(batch, h_layer[li])
                loss = loss / len(self.active_layers)
                if use_reg:
                    h_stack = torch.stack(h_layer)
                    reg = torch.mean((torch.log(h_stack) - torch.log(h0_vec)) ** 2)
                    loss = loss + self.bandwidth_cfg.lambda_bw * reg
                loss.backward()
                optimizer.step()

        with torch.no_grad():
            h_vals = (h_min + F.softplus(rho)).detach().cpu().numpy().tolist()
            if shared:
                return {layer: float(h_vals[0]) for layer in self.active_layers}
            return {layer: float(h_vals[i]) for i, layer in enumerate(self.active_layers)}

    def score(self, features: dict[str, torch.Tensor]) -> np.ndarray:
        layer_scores: list[np.ndarray] = []
        for layer in self.active_layers:
            logp = _log_density(
                query=features[layer].float().cpu(),
                memory=self.memory[layer],
                h=self.bandwidths[layer],
                device=self.device,
                chunk_size=256,
            )
            s = (-logp).numpy()
            layer_scores.append(s)
        stacked = np.stack(layer_scores, axis=0)
        return stacked.mean(axis=0)


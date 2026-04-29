from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .baselines import DFKDEBaseline, PadimGaussianBaseline, PatchCoreKNNBaseline
from .config import ExperimentConfig
from .data import build_mvtec_loaders, build_ood_loaders, list_mvtec_categories
from .features import ResNetFeatureExtractor, extract_pooled_features
from .kde import HierarchicalKDE
from .metrics import aupr, auroc, fpr_at_95_tpr
from .projection import LayerPCAProjector
from .utils import ensure_dir, set_seed


def _resolve_device(device_name: str) -> torch.device:
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_name)


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _layers_to_str(layers: list[str]) -> str:
    return "|".join(layers)


def _method_group(method: str) -> str:
    if method in {"ours", "ours_no_reg"}:
        return "proposed"
    if method.startswith("baseline_"):
        return "external_baseline"
    return "kde_variant"


def _method_description(method: str) -> str:
    mapping = {
        "single_layer": "Single-layer deep feature KDE with rule-based bandwidth.",
        "shared_bandwidth": "Multi-layer KDE with one shared learnable bandwidth.",
        "rule_based": "Multi-layer KDE with per-layer nearest-neighbor bandwidth h0.",
        "cross_validated": "Multi-layer KDE with per-layer CV bandwidth selection.",
        "ours_no_reg": "Proposed LOO-learnable per-layer bandwidth without prior regularization.",
        "ours": "Proposed LOO-learnable per-layer bandwidth with log-bandwidth prior regularization.",
        "baseline_dfkde": "Anomalib-style DFKDE baseline: deep feature + PCA + KDE.",
        "baseline_padim": "Anomalib-style PaDiM baseline: Gaussian modeling + Mahalanobis score.",
        "baseline_patchcore": "Anomalib-style PatchCore baseline: memory bank + kNN score.",
    }
    return mapping.get(method, method)


def _write_experiment_setup_ood(cfg: ExperimentConfig, output_dir: Path, device: torch.device) -> None:
    setup = {
        "task": "ood",
        "data_root": cfg.data_root,
        "id_dataset": cfg.ood_id_dataset,
        "ood_datasets": cfg.ood_datasets,
        "backbone": cfg.backbone,
        "layers": cfg.layers,
        "pca_dim": cfg.pca_dim,
        "image_size": cfg.image_size,
        "batch_size": cfg.batch_size,
        "num_workers": cfg.num_workers,
        "max_train_samples": cfg.max_train_samples,
        "max_eval_samples": cfg.max_eval_samples,
        "seed": cfg.seed,
        "device_requested": cfg.device,
        "device_used": str(device),
        "methods": [
            {
                "name": m,
                "group": _method_group(m),
                "description": _method_description(m),
            }
            for m in cfg.methods
        ],
    }
    (output_dir / "experiment_setup.json").write_text(
        json.dumps(setup, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    lines = [
        "# Experiment Setup",
        "",
        "## Task",
        f"- task: ood",
        f"- id_dataset: {cfg.ood_id_dataset}",
        f"- ood_datasets: {', '.join(cfg.ood_datasets)}",
        "",
        "## Model/Feature",
        f"- backbone: {cfg.backbone}",
        f"- layers: {_layers_to_str(cfg.layers)}",
        f"- pca_dim: {cfg.pca_dim}",
        f"- image_size: {cfg.image_size}",
        "",
        "## Runtime",
        f"- seed: {cfg.seed}",
        f"- device_requested: {cfg.device}",
        f"- device_used: {device}",
        f"- batch_size: {cfg.batch_size}",
        f"- num_workers: {cfg.num_workers}",
        f"- max_train_samples: {cfg.max_train_samples}",
        f"- max_eval_samples: {cfg.max_eval_samples}",
        "",
        "## Methods",
    ]
    for m in cfg.methods:
        lines.append(f"- {m} [{_method_group(m)}]: {_method_description(m)}")
    (output_dir / "experiment_setup.md").write_text("\n".join(lines), encoding="utf-8")


def _write_experiment_setup_mvtec(
    cfg: ExperimentConfig,
    output_dir: Path,
    device: torch.device,
    categories: list[str],
) -> None:
    setup = {
        "task": "mvtec",
        "data_root": cfg.data_root,
        "mvtec_categories": categories,
        "backbone": cfg.backbone,
        "layers": cfg.layers,
        "pca_dim": cfg.pca_dim,
        "image_size": cfg.image_size,
        "batch_size": cfg.batch_size,
        "num_workers": cfg.num_workers,
        "max_train_samples": cfg.max_train_samples,
        "max_eval_samples": cfg.max_eval_samples,
        "seed": cfg.seed,
        "device_requested": cfg.device,
        "device_used": str(device),
        "methods": [
            {
                "name": m,
                "group": _method_group(m),
                "description": _method_description(m),
            }
            for m in cfg.methods
        ],
    }
    (output_dir / "experiment_setup.json").write_text(
        json.dumps(setup, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    lines = [
        "# Experiment Setup",
        "",
        "## Task",
        f"- task: mvtec",
        f"- mvtec_categories: {', '.join(categories)}",
        "",
        "## Model/Feature",
        f"- backbone: {cfg.backbone}",
        f"- layers: {_layers_to_str(cfg.layers)}",
        f"- pca_dim: {cfg.pca_dim}",
        f"- image_size: {cfg.image_size}",
        "",
        "## Runtime",
        f"- seed: {cfg.seed}",
        f"- device_requested: {cfg.device}",
        f"- device_used: {device}",
        f"- batch_size: {cfg.batch_size}",
        f"- num_workers: {cfg.num_workers}",
        f"- max_train_samples: {cfg.max_train_samples}",
        f"- max_eval_samples: {cfg.max_eval_samples}",
        "",
        "## Methods",
    ]
    for m in cfg.methods:
        lines.append(f"- {m} [{_method_group(m)}]: {_method_description(m)}")
    (output_dir / "experiment_setup.md").write_text("\n".join(lines), encoding="utf-8")


def run_experiment(cfg: ExperimentConfig) -> None:
    set_seed(cfg.seed)
    output_dir = ensure_dir(cfg.output_dir)
    device = _resolve_device(cfg.device)
    if cfg.task.lower() == "ood":
        run_ood_experiment(cfg, output_dir, device)
    elif cfg.task.lower() == "mvtec":
        run_mvtec_experiment(cfg, output_dir, device)
    else:
        raise ValueError(f"Unsupported task: {cfg.task}")


def _build_and_fit_detector(
    method: str,
    cfg: ExperimentConfig,
    train_proj: dict[str, torch.Tensor],
    device: torch.device,
):
    if method == "baseline_dfkde":
        detector = DFKDEBaseline(layer=cfg.layers[-1], n_pca_components=min(16, cfg.pca_dim))
        report = detector.fit(train_proj)
        details = report.details
        details["active_layers"] = [cfg.layers[-1]]
        return detector, details
    if method == "baseline_padim":
        # PaDiM in anomalib uses layer1-3 by default.
        padim_layers = cfg.layers[:3] if len(cfg.layers) >= 3 else cfg.layers
        detector = PadimGaussianBaseline(layer_names=padim_layers)
        report = detector.fit(train_proj)
        details = report.details
        details["active_layers"] = padim_layers
        return detector, details
    if method == "baseline_patchcore":
        # PatchCore in anomalib typically uses layer2-3 with WR50_2 backbone.
        if len(cfg.layers) >= 3:
            patch_layers = cfg.layers[1:3]
        else:
            patch_layers = cfg.layers
        detector = PatchCoreKNNBaseline(layer_names=patch_layers, k=9, coreset_ratio=0.1)
        report = detector.fit(train_proj)
        details = report.details
        details["active_layers"] = patch_layers
        return detector, details

    detector = HierarchicalKDE(
        method=method,
        layer_names=cfg.layers,
        bandwidth_cfg=cfg.bandwidth,
        seed=cfg.seed,
        device=device,
    )
    report = detector.fit(train_proj)
    return detector, {
        "active_layers": report.active_layers,
        "h0": report.h0,
        "bandwidths": report.bandwidths,
    }


def run_ood_experiment(cfg: ExperimentConfig, output_dir: Path, device: torch.device) -> None:
    _write_experiment_setup_ood(cfg, output_dir, device)
    loaders = build_ood_loaders(
        data_root=cfg.data_root,
        image_size=cfg.image_size,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        pin_memory=device.type == "cuda",
        id_name=cfg.ood_id_dataset,
        ood_names=cfg.ood_datasets,
    )
    extractor = ResNetFeatureExtractor(cfg.backbone, cfg.layers)

    train_data = extract_pooled_features(
        loaders.train_id,
        extractor=extractor,
        device=device,
        layer_names=cfg.layers,
        max_samples=cfg.max_train_samples,
    )
    test_id_data = extract_pooled_features(
        loaders.test_id,
        extractor=extractor,
        device=device,
        layer_names=cfg.layers,
        max_samples=cfg.max_eval_samples,
    )
    test_ood_data = {
        name: extract_pooled_features(
            loader,
            extractor=extractor,
            device=device,
            layer_names=cfg.layers,
            max_samples=cfg.max_eval_samples,
        )
        for name, loader in loaders.test_ood.items()
    }

    projector = LayerPCAProjector(cfg.pca_dim, seed=cfg.seed)
    projector.fit(train_data.features)
    train_proj = projector.transform(train_data.features)
    test_id_proj = projector.transform(test_id_data.features)
    test_ood_proj = {name: projector.transform(v.features) for name, v in test_ood_data.items()}

    all_rows: list[dict] = []
    bandwidth_log: dict[str, dict] = {}

    for method in cfg.methods:
        detector, report_dict = _build_and_fit_detector(
            method=method, cfg=cfg, train_proj=train_proj, device=device
        )
        bandwidth_log[method] = report_dict
        id_scores = detector.score(test_id_proj)
        method_metrics: list[dict[str, float]] = []
        for ood_name, ood_proj in test_ood_proj.items():
            ood_scores = detector.score(ood_proj)
            labels = np.concatenate(
                [np.zeros_like(id_scores, dtype=np.int64), np.ones_like(ood_scores, dtype=np.int64)]
            )
            scores = np.concatenate([id_scores, ood_scores])
            row = {
                "task": "ood",
                "id_dataset": cfg.ood_id_dataset,
                "ood_dataset_list": "|".join(cfg.ood_datasets),
                "method": method,
                "method_group": _method_group(method),
                "method_desc": _method_description(method),
                "backbone": cfg.backbone,
                "layers": _layers_to_str(cfg.layers),
                "pca_dim": cfg.pca_dim,
                "image_size": cfg.image_size,
                "seed": cfg.seed,
                "max_train_samples": cfg.max_train_samples,
                "max_eval_samples": cfg.max_eval_samples,
                "ood_dataset": ood_name,
                "auroc": auroc(labels, scores),
                "aupr": aupr(labels, scores),
                "fpr95": fpr_at_95_tpr(labels, scores),
            }
            method_metrics.append(row)
            all_rows.append(row)
        avg_row = {
            "task": "ood",
            "id_dataset": cfg.ood_id_dataset,
            "ood_dataset_list": "|".join(cfg.ood_datasets),
            "method": method,
            "method_group": _method_group(method),
            "method_desc": _method_description(method),
            "backbone": cfg.backbone,
            "layers": _layers_to_str(cfg.layers),
            "pca_dim": cfg.pca_dim,
            "image_size": cfg.image_size,
            "seed": cfg.seed,
            "max_train_samples": cfg.max_train_samples,
            "max_eval_samples": cfg.max_eval_samples,
            "ood_dataset": "mean",
            "auroc": float(np.mean([m["auroc"] for m in method_metrics])),
            "aupr": float(np.mean([m["aupr"] for m in method_metrics])),
            "fpr95": float(np.mean([m["fpr95"] for m in method_metrics])),
        }
        all_rows.append(avg_row)

    _write_csv(output_dir / "ood_results.csv", all_rows)
    (output_dir / "bandwidths_ood.json").write_text(
        json.dumps(bandwidth_log, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[OOD] Results saved to: {output_dir}")


def run_mvtec_experiment(cfg: ExperimentConfig, output_dir: Path, device: torch.device) -> None:
    mvtec_root = Path(cfg.data_root)
    categories = cfg.mvtec_categories or list_mvtec_categories(mvtec_root)
    if not categories:
        raise RuntimeError(
            f"No MVTec categories found in {mvtec_root}. "
            "Expected folders like bottle/cable/capsule..."
        )
    _write_experiment_setup_mvtec(cfg, output_dir, device, categories)

    extractor = ResNetFeatureExtractor(cfg.backbone, cfg.layers)
    rows: list[dict] = []
    bw_rows: list[dict] = []

    for category in categories:
        train_loader, test_loader = build_mvtec_loaders(
            mvtec_root=mvtec_root,
            category=category,
            image_size=cfg.image_size,
            batch_size=cfg.batch_size,
            num_workers=cfg.num_workers,
            pin_memory=device.type == "cuda",
        )
        train_data = extract_pooled_features(
            train_loader,
            extractor=extractor,
            device=device,
            layer_names=cfg.layers,
            max_samples=cfg.max_train_samples,
        )
        test_data = extract_pooled_features(
            test_loader,
            extractor=extractor,
            device=device,
            layer_names=cfg.layers,
            max_samples=cfg.max_eval_samples,
        )
        projector = LayerPCAProjector(cfg.pca_dim, seed=cfg.seed)
        projector.fit(train_data.features)
        train_proj = projector.transform(train_data.features)
        test_proj = projector.transform(test_data.features)
        labels = (test_data.labels > 0).astype(np.int64)

        for method in cfg.methods:
            detector, report_dict = _build_and_fit_detector(
                method=method, cfg=cfg, train_proj=train_proj, device=device
            )
            scores = detector.score(test_proj)
            row = {
                "task": "mvtec",
                "category": category,
                "method": method,
                "method_group": _method_group(method),
                "method_desc": _method_description(method),
                "backbone": cfg.backbone,
                "layers": _layers_to_str(cfg.layers),
                "pca_dim": cfg.pca_dim,
                "image_size": cfg.image_size,
                "seed": cfg.seed,
                "max_train_samples": cfg.max_train_samples,
                "max_eval_samples": cfg.max_eval_samples,
                "auroc": auroc(labels, scores),
                "aupr": aupr(labels, scores),
                "fpr95": fpr_at_95_tpr(labels, scores),
            }
            rows.append(row)
            if "h0" in report_dict and "bandwidths" in report_dict:
                active_layers = report_dict.get("active_layers", [])
                h0 = report_dict["h0"]
                bw = report_dict["bandwidths"]
                for layer in active_layers:
                    bw_rows.append(
                        {
                            "task": "mvtec",
                            "category": category,
                            "method": method,
                            "method_group": _method_group(method),
                            "layer": layer,
                            "h0": h0[layer],
                            "h": bw[layer],
                        }
                    )

    grouped: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        grouped[r["method"]].append(r)
    for method, items in grouped.items():
        rows.append(
            {
                "task": "mvtec",
                "category": "mean",
                "method": method,
                "method_group": _method_group(method),
                "method_desc": _method_description(method),
                "backbone": cfg.backbone,
                "layers": _layers_to_str(cfg.layers),
                "pca_dim": cfg.pca_dim,
                "image_size": cfg.image_size,
                "seed": cfg.seed,
                "max_train_samples": cfg.max_train_samples,
                "max_eval_samples": cfg.max_eval_samples,
                "auroc": float(np.mean([x["auroc"] for x in items])),
                "aupr": float(np.mean([x["aupr"] for x in items])),
                "fpr95": float(np.mean([x["fpr95"] for x in items])),
            }
        )

    _write_csv(output_dir / "mvtec_image_level_results.csv", rows)
    _write_csv(output_dir / "mvtec_bandwidths.csv", bw_rows)
    print(f"[MVTec] Results saved to: {output_dir}")

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any


@dataclass
class BandwidthConfig:
    h_min: float = 1e-4
    lambda_bw: float = 0.1
    lr: float = 5e-2
    epochs: int = 40
    loo_batch_size: int = 256
    cv_val_ratio: float = 0.1
    cv_scales: list[float] = field(default_factory=lambda: [0.25, 0.5, 1.0, 2.0, 4.0])
    max_init_points: int = 4096


@dataclass
class ExperimentConfig:
    task: str
    data_root: str
    output_dir: str
    seed: int = 42
    device: str = "cuda"
    backbone: str = "resnet18"
    layers: list[str] = field(
        default_factory=lambda: ["layer1", "layer2", "layer3", "layer4"]
    )
    pca_dim: int = 64
    image_size: int = 224
    batch_size: int = 128
    num_workers: int = 4
    max_train_samples: int | None = None
    max_eval_samples: int | None = None
    methods: list[str] = field(
        default_factory=lambda: [
            "single_layer",
            "shared_bandwidth",
            "rule_based",
            "cross_validated",
            "ours_no_reg",
            "ours",
            "baseline_dfkde",
            "baseline_padim",
            "baseline_patchcore",
        ]
    )
    ood_id_dataset: str = "cifar10"
    ood_datasets: list[str] = field(default_factory=lambda: ["svhn", "tinyimagenet"])
    mvtec_categories: list[str] = field(default_factory=list)
    bandwidth: BandwidthConfig = field(default_factory=BandwidthConfig)


def _merge_dataclass(cls: type, raw: dict[str, Any]) -> Any:
    valid_keys = {f.name for f in fields(cls)}
    kwargs: dict[str, Any] = {}
    for key, value in raw.items():
        if key not in valid_keys:
            continue
        kwargs[key] = value
    return cls(**kwargs)


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    bandwidth_raw = raw.get("bandwidth", {})
    bandwidth_cfg = _merge_dataclass(BandwidthConfig, bandwidth_raw)
    raw["bandwidth"] = bandwidth_cfg
    return _merge_dataclass(ExperimentConfig, raw)

from __future__ import annotations

import glob
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from torchvision.datasets.utils import download_and_extract_archive


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
TINY_IMAGENET_URL = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"


def build_image_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class TinyImageNetDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        split: str = "val",
        transform: Callable | None = None,
        download: bool = False,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.transform = transform
        self.dataset_dir = self.root / "tiny-imagenet-200"
        if download:
            self._ensure_downloaded()
        if not self.dataset_dir.exists():
            raise FileNotFoundError(
                f"TinyImageNet not found at {self.dataset_dir}. "
                f"Set download=True or place tiny-imagenet-200 there."
            )
        self.class_to_idx = self._load_class_map()
        self.samples, self.targets = self._build_samples(split)

    def _ensure_downloaded(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        if self._is_complete():
            return
        if self.dataset_dir.exists() and not self._is_complete():
            shutil.rmtree(self.dataset_dir)
        download_and_extract_archive(TINY_IMAGENET_URL, str(self.root))

    def _is_complete(self) -> bool:
        return (
            self.dataset_dir.exists()
            and (self.dataset_dir / "train").exists()
            and (self.dataset_dir / "val").exists()
            and (self.dataset_dir / "wnids.txt").exists()
        )

    def _load_class_map(self) -> dict[str, int]:
        wnids = (self.dataset_dir / "wnids.txt").read_text(encoding="utf-8").splitlines()
        return {wnid.strip(): i for i, wnid in enumerate(wnids)}

    def _build_samples(self, split: str) -> tuple[list[Path], list[int]]:
        samples: list[Path] = []
        targets: list[int] = []
        if split == "train":
            train_root = self.dataset_dir / "train"
            for wnid, idx in self.class_to_idx.items():
                image_dir = train_root / wnid / "images"
                for p in sorted(image_dir.glob("*.JPEG")):
                    samples.append(p)
                    targets.append(idx)
            return samples, targets

        if split == "val":
            val_root = self.dataset_dir / "val"
            anno_path = val_root / "val_annotations.txt"
            mapping: dict[str, int] = {}
            for line in anno_path.read_text(encoding="utf-8").splitlines():
                parts = line.split("\t")
                if len(parts) >= 2:
                    mapping[parts[0]] = self.class_to_idx[parts[1]]
            for p in sorted((val_root / "images").glob("*.JPEG")):
                samples.append(p)
                targets.append(mapping[p.name])
            return samples, targets

        raise ValueError(f"Unsupported split: {split}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image = Image.open(self.samples[index]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, self.targets[index]


class MVTecADDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        category: str,
        split: str,
        image_transform: Callable,
        mask_transform: Callable | None = None,
    ) -> None:
        self.root = Path(root)
        self.category = category
        self.split = split
        self.image_transform = image_transform
        self.mask_transform = mask_transform
        self.samples: list[tuple[Path, int, Path | None]] = self._discover()

    def _discover(self) -> list[tuple[Path, int, Path | None]]:
        category_root = self.root / self.category
        if not category_root.exists():
            raise FileNotFoundError(f"MVTec category path not found: {category_root}")
        if self.split == "train":
            train_good = sorted((category_root / "train" / "good").glob("*"))
            return [(p, 0, None) for p in train_good if p.is_file()]

        if self.split == "test":
            test_root = category_root / "test"
            gt_root = category_root / "ground_truth"
            items: list[tuple[Path, int, Path | None]] = []
            for defect_dir in sorted(test_root.glob("*")):
                if not defect_dir.is_dir():
                    continue
                defect_type = defect_dir.name
                for image_path in sorted(defect_dir.glob("*")):
                    if not image_path.is_file():
                        continue
                    if defect_type == "good":
                        items.append((image_path, 0, None))
                    else:
                        stem = image_path.stem
                        mask_name = f"{stem}_mask.png"
                        mask_path = gt_root / defect_type / mask_name
                        if not mask_path.exists():
                            mask_path = None
                        items.append((image_path, 1, mask_path))
            return items

        raise ValueError(f"Unsupported split: {self.split}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | int | str]:
        image_path, label, mask_path = self.samples[index]
        image = Image.open(image_path).convert("RGB")
        image_t = self.image_transform(image)
        sample: dict[str, torch.Tensor | int | str] = {
            "image": image_t,
            "label": int(label),
            "path": str(image_path),
        }
        if self.split == "test":
            if mask_path is None:
                w, h = image.size
                mask = torch.zeros((1, h, w), dtype=torch.float32)
                if self.mask_transform:
                    mask = self.mask_transform(mask)
            else:
                mask_img = Image.open(mask_path).convert("L")
                mask = transforms.ToTensor()(mask_img)
                if self.mask_transform:
                    mask = self.mask_transform(mask)
            sample["mask"] = mask
        return sample


@dataclass
class OODLoaders:
    train_id: DataLoader
    test_id: DataLoader
    test_ood: dict[str, DataLoader]


def _build_loader(
    dataset: Dataset,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    pin_memory: bool,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def build_ood_loaders(
    data_root: str | Path,
    image_size: int,
    batch_size: int,
    num_workers: int,
    pin_memory: bool = False,
    id_name: str = "cifar10",
    ood_names: list[str] | None = None,
) -> OODLoaders:
    if ood_names is None:
        ood_names = ["svhn", "tinyimagenet"]
    tfm = build_image_transform(image_size)
    root = Path(data_root)
    if id_name.lower() != "cifar10":
        raise ValueError("Only cifar10 is currently supported as ID dataset.")

    train_id = datasets.CIFAR10(root=str(root / "cifar10"), train=True, transform=tfm, download=True)
    test_id = datasets.CIFAR10(root=str(root / "cifar10"), train=False, transform=tfm, download=True)
    ood_datasets: dict[str, Dataset] = {}
    for name in ood_names:
        lname = name.lower()
        if lname == "svhn":
            ood_datasets[name] = datasets.SVHN(
                root=str(root / "svhn"), split="test", transform=tfm, download=True
            )
        elif lname == "tinyimagenet":
            ood_datasets[name] = TinyImageNetDataset(
                root=root / "tinyimagenet", split="val", transform=tfm, download=True
            )
        else:
            raise ValueError(f"Unsupported OOD dataset: {name}")

    return OODLoaders(
        train_id=_build_loader(train_id, batch_size, num_workers, shuffle=True, pin_memory=pin_memory),
        test_id=_build_loader(test_id, batch_size, num_workers, shuffle=False, pin_memory=pin_memory),
        test_ood={
            name: _build_loader(ds, batch_size, num_workers, shuffle=False, pin_memory=pin_memory)
            for name, ds in ood_datasets.items()
        },
    )


def list_mvtec_categories(mvtec_root: str | Path) -> list[str]:
    root = Path(mvtec_root)
    if not root.exists():
        return []
    cats = []
    for p in sorted(root.glob("*")):
        if p.is_dir() and (p / "train" / "good").exists():
            cats.append(p.name)
    return cats


def build_mvtec_loaders(
    mvtec_root: str | Path,
    category: str,
    image_size: int,
    batch_size: int,
    num_workers: int,
    pin_memory: bool = False,
) -> tuple[DataLoader, DataLoader]:
    img_tfm = build_image_transform(image_size)
    train_set = MVTecADDataset(
        root=mvtec_root, category=category, split="train", image_transform=img_tfm
    )
    test_set = MVTecADDataset(
        root=mvtec_root, category=category, split="test", image_transform=img_tfm
    )
    train_loader = _build_loader(
        train_set, batch_size, num_workers, shuffle=False, pin_memory=pin_memory
    )
    test_loader = _build_loader(
        test_set, batch_size, num_workers, shuffle=False, pin_memory=pin_memory
    )
    return train_loader, test_loader

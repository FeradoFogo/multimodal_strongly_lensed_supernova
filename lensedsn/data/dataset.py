from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import torch
from torch.utils.data import Dataset


def stratified_split_indices(
    y: np.ndarray,
    train_fraction: float = 0.7,
    val_fraction: float = 0.15,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    y = np.asarray(y)
    rng = np.random.default_rng(seed)

    train_idx: list[int] = []
    val_idx: list[int] = []
    test_idx: list[int] = []

    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_train = max(1, int(round(n * train_fraction)))
        n_val = max(1, int(round(n * val_fraction)))
        if n_train + n_val >= n:
            n_train = max(1, n - 2)
            n_val = 1
        n_test = n - n_train - n_val
        if n_test < 1:
            n_test = 1
            if n_train > n_val:
                n_train -= 1
            else:
                n_val -= 1
        train_idx.extend(idx[:n_train].tolist())
        val_idx.extend(idx[n_train:n_train + n_val].tolist())
        test_idx.extend(idx[n_train + n_val:].tolist())

    for arr in (train_idx, val_idx, test_idx):
        rng.shuffle(arr)

    return {
        "train": np.array(train_idx, dtype=int),
        "val": np.array(val_idx, dtype=int),
        "test": np.array(test_idx, dtype=int),
    }


@dataclass
class Standardizer:
    lightcurve_mean: np.ndarray
    lightcurve_std: np.ndarray
    metadata_mean: np.ndarray
    metadata_std: np.ndarray

    def apply_lightcurve(self, x: np.ndarray) -> np.ndarray:
        return (x - self.lightcurve_mean) / self.lightcurve_std

    def apply_metadata(self, x: np.ndarray) -> np.ndarray:
        return (x - self.metadata_mean) / self.metadata_std


def fit_standardizer(
    lightcurve: np.ndarray,
    metadata: np.ndarray,
    lightcurve_feature_names: Iterable[str] | None = None,
    metadata_feature_names: Iterable[str] | None = None,
) -> Standardizer:
    lc = np.asarray(lightcurve, dtype=np.float32)
    md = np.asarray(metadata, dtype=np.float32)

    lc_mean = lc.mean(axis=(0, 1), keepdims=True)
    lc_std = lc.std(axis=(0, 1), keepdims=True)
    md_mean = md.mean(axis=0, keepdims=True)
    md_std = md.std(axis=0, keepdims=True)

    lc_std = np.where(lc_std < 1e-6, 1.0, lc_std)
    md_std = np.where(md_std < 1e-6, 1.0, md_std)

    if lightcurve_feature_names is not None:
        lightcurve_feature_names = list(lightcurve_feature_names)
        for i, name in enumerate(lightcurve_feature_names):
            if "mask" in name.lower():
                lc_mean[..., i] = 0.0
                lc_std[..., i] = 1.0

    if metadata_feature_names is not None:
        metadata_feature_names = list(metadata_feature_names)
        for i, name in enumerate(metadata_feature_names):
            if "mask" in name.lower():
                md_mean[..., i] = 0.0
                md_std[..., i] = 1.0

    return Standardizer(
        lightcurve_mean=lc_mean.astype(np.float32),
        lightcurve_std=lc_std.astype(np.float32),
        metadata_mean=md_mean.astype(np.float32),
        metadata_std=md_std.astype(np.float32),
    )


class PackedMultimodalDataset(Dataset):
    def __init__(
        self,
        arrays: dict[str, np.ndarray],
        indices: np.ndarray | None = None,
        standardizer: Standardizer | None = None,
    ) -> None:
        self.arrays = arrays
        self.indices = np.arange(len(arrays["y"])) if indices is None else np.asarray(indices, dtype=int)
        self.standardizer = standardizer

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        i = int(self.indices[idx])

        images = self.arrays["images"][i].astype(np.float32)
        lightcurve = self.arrays["lightcurve"][i].astype(np.float32)
        metadata = self.arrays["metadata"][i].astype(np.float32)
        time_mask = self.arrays["time_mask"][i].astype(np.float32)
        metadata_mask = self.arrays["metadata_mask"][i].astype(np.float32)
        target = np.float32(self.arrays["y"][i])

        if self.standardizer is not None:
            lightcurve = self.standardizer.apply_lightcurve(lightcurve)
            metadata = self.standardizer.apply_metadata(metadata)

        return {
            "images": torch.from_numpy(images),
            "lightcurve": torch.from_numpy(lightcurve),
            "metadata": torch.from_numpy(metadata),
            "time_mask": torch.from_numpy(time_mask),
            "metadata_mask": torch.from_numpy(metadata_mask),
            "target": torch.tensor(target, dtype=torch.float32),
            "system_id": str(self.arrays["system_id"][i]),
            "class_name": str(self.arrays["class_name"][i]),
        }


def multimodal_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    max_t = max(item["images"].shape[0] for item in batch)
    c = batch[0]["images"].shape[1]
    h = batch[0]["images"].shape[2]
    w = batch[0]["images"].shape[3]
    f = batch[0]["lightcurve"].shape[-1]
    m = batch[0]["metadata"].shape[0]

    images = torch.zeros(len(batch), max_t, c, h, w, dtype=torch.float32)
    lightcurve = torch.zeros(len(batch), max_t, f, dtype=torch.float32)
    time_mask = torch.zeros(len(batch), max_t, dtype=torch.float32)
    metadata = torch.zeros(len(batch), m, dtype=torch.float32)
    metadata_mask = torch.zeros(len(batch), m, dtype=torch.float32)
    target = torch.zeros(len(batch), dtype=torch.float32)

    system_ids: list[str] = []
    class_names: list[str] = []

    for i, item in enumerate(batch):
        t = item["images"].shape[0]
        images[i, :t] = item["images"]
        lightcurve[i, :t] = item["lightcurve"]
        time_mask[i, :t] = item["time_mask"]
        metadata[i] = item["metadata"]
        metadata_mask[i] = item["metadata_mask"]
        target[i] = item["target"]
        system_ids.append(item["system_id"])
        class_names.append(item["class_name"])

    return {
        "images": images,
        "lightcurve": lightcurve,
        "metadata": metadata,
        "time_mask": time_mask,
        "metadata_mask": metadata_mask,
        "target": target,
        "system_id": system_ids,
        "class_name": class_names,
    }

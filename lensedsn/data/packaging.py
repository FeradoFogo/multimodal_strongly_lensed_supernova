from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from lensedsn.data.schema import PackedDatasetMeta
from lensedsn.utils.io import load_json, save_json


def save_packed_dataset(
    output_root: str | Path,
    arrays: dict[str, np.ndarray],
    meta: PackedDatasetMeta | dict[str, Any],
) -> tuple[Path, Path]:
    output_root = Path(output_root)
    output_root.parent.mkdir(parents=True, exist_ok=True)

    npz_path = output_root.with_suffix(".npz")
    meta_path = output_root.parent / f"{output_root.stem}_meta.json"

    cleaned = {}
    for key, value in arrays.items():
        cleaned[key] = np.asarray(value)

    np.savez_compressed(npz_path, **cleaned)
    if isinstance(meta, PackedDatasetMeta):
        meta = meta.to_dict()
    save_json(meta, meta_path)
    return npz_path, meta_path


def load_packed_dataset(npz_path: str | Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    npz_path = Path(npz_path)
    meta_path = npz_path.parent / f"{npz_path.stem}_meta.json"
    arrays = dict(np.load(npz_path, allow_pickle=True))
    meta = load_json(meta_path)
    return arrays, meta

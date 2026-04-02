from __future__ import annotations

from pathlib import Path

import numpy as np

from lensedsn.data.packaging import save_packed_dataset
from lensedsn.data.schema import PackedDatasetMeta


def _build_time_features(requested_nites: np.ndarray, n_samples: int) -> np.ndarray:
    t = requested_nites.astype(np.float32)
    if len(t) == 1:
        t_norm = np.zeros_like(t)
        dt_norm = np.zeros_like(t)
    else:
        span = max(float(t.max() - t.min()), 1.0)
        t_norm = (t - t.mean()) / span
        dt = np.diff(t, prepend=t[0])
        dt_norm = dt / span
    base = np.stack([t_norm, dt_norm], axis=1)  # [T, 2]
    return np.repeat(base[None, :, :], n_samples, axis=0).astype(np.float32)


def convert_notebook_npz(input_path: str | Path, output_root: str | Path) -> tuple[Path, Path]:
    input_path = Path(input_path)
    obj = np.load(input_path, allow_pickle=True)

    x_img = obj["X_img"].astype(np.float32)
    x_lc = obj["X_lc"].astype(np.float32)
    y = obj["y"].astype(np.int64)
    system_id = obj["system_id"].astype(str)
    class_name = obj["class_name"].astype(str)
    requested_nites = obj["requested_nites"].astype(np.float32)
    bands = [str(x) for x in obj["bands"].astype(str)]

    n_samples, n_times, _, _, _ = x_img.shape
    n_lc_features = x_lc.shape[-1]
    time_features = _build_time_features(requested_nites, n_samples)
    lightcurve = np.concatenate([x_lc, time_features], axis=-1)

    metadata = np.zeros((n_samples, 1), dtype=np.float32)
    metadata_mask = np.zeros((n_samples, 1), dtype=np.float32)
    time_mask = np.ones((n_samples, n_times), dtype=np.float32)

    image_channel_names = [f"ch_{i}" for i in range(x_img.shape[2])]
    legacy_feature_names = [f"legacy_lc_{i}" for i in range(n_lc_features)]
    lightcurve_feature_names = legacy_feature_names + ["t_norm", "dt_norm"]

    class_names = sorted(set(class_name.tolist()))
    meta = PackedDatasetMeta(
        version="0.1.0",
        image_shape=list(x_img.shape[1:]),
        lightcurve_shape=list(lightcurve.shape[1:]),
        metadata_shape=list(metadata.shape[1:]),
        n_classes=2,
        class_names=class_names,
        image_channel_names=image_channel_names,
        lightcurve_feature_names=lightcurve_feature_names,
        metadata_feature_names=["num_source_images"],
        time_values=requested_nites.tolist(),
        bands=bands,
        id_key="system_id",
    )

    arrays = {
        "images": x_img,
        "lightcurve": lightcurve,
        "metadata": metadata,
        "time_mask": time_mask,
        "metadata_mask": metadata_mask,
        "y": y,
        "system_id": system_id,
        "class_name": class_name,
    }
    return save_packed_dataset(output_root, arrays, meta)

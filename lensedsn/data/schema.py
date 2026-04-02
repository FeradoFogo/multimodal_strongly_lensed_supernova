from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any


@dataclass
class PackedDatasetMeta:
    version: str
    image_shape: list[int]
    lightcurve_shape: list[int]
    metadata_shape: list[int]
    n_classes: int
    class_names: list[str]
    image_channel_names: list[str]
    lightcurve_feature_names: list[str]
    metadata_feature_names: list[str]
    time_values: list[float]
    bands: list[str]
    id_key: str = "system_id"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

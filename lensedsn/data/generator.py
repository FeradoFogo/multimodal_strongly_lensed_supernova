from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any
import shutil
import tempfile
import urllib.request
import zipfile

import numpy as np
import pandas as pd
import yaml

from lensedsn.data.packaging import save_packed_dataset
from lensedsn.data.schema import PackedDatasetMeta

def ensure_deeplenstronomy_timeseries_data(base_dir: str | Path | None = None) -> None:
    """
    Prepare local DeepLenstronomy time-series support files without relying on svn.
    Creates:
      filters/
      seds/ia
      seds/cc
      seds/kn
      seds/cc/SIMGEN_INCLUDE_NON1A.INPUT
    under base_dir (default: current working directory).
    """
    base = Path(base_dir) if base_dir is not None else Path.cwd()

    needed = [
        base / "filters",
        base / "seds" / "ia",
        base / "seds" / "cc",
        base / "seds" / "kn",
        base / "seds" / "cc" / "SIMGEN_INCLUDE_NON1A.INPUT",
    ]
    if all(p.exists() for p in needed):
        print("DeepLenstronomy time-series support files already present.")
        return

    url = "https://github.com/rmorgan10/deeplenstronomy_data/archive/refs/heads/master.zip"
    print("Downloading DeepLenstronomy time-series support files...")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        zip_path = tmpdir / "deeplenstronomy_data.zip"
        urllib.request.urlretrieve(url, zip_path)

        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmpdir)

        extracted = tmpdir / "deeplenstronomy_data-master"
        if not extracted.exists():
            candidates = list(tmpdir.glob("deeplenstronomy_data-*"))
            if not candidates:
                raise FileNotFoundError(
                    "Could not find extracted deeplenstronomy_data directory"
                )
            extracted = candidates[0]

        filters_dst = base / "filters"
        seds_dst = base / "seds"

        if filters_dst.exists():
            shutil.rmtree(filters_dst)
        if seds_dst.exists():
            shutil.rmtree(seds_dst)

        shutil.copytree(extracted / "filters", filters_dst)
        shutil.copytree(extracted / "seds", seds_dst)

    print(f"Prepared local filters/ and seds/ directories under: {base}")


def patch_pandas_for_deeplenstronomy() -> None:
    """
    Compatibility patches for older DeepLenstronomy releases:
      1) restore DataFrame.append using pd.concat
      2) map read_csv(delim_whitespace=True) to sep='\\s+'
    Safe to call multiple times.
    """
    # Patch DataFrame.append if missing
    if not hasattr(pd.DataFrame, "append"):
        def _df_append(self, other, ignore_index=False, verify_integrity=False, sort=False):
            if isinstance(other, list):
                objs = [self, *other]
            else:
                objs = [self, other]
            return pd.concat(
                objs,
                ignore_index=ignore_index,
                verify_integrity=verify_integrity,
                sort=sort,
            )
        pd.DataFrame.append = _df_append  # type: ignore[attr-defined]
        print("Patched pandas.DataFrame.append for DeepLenstronomy compatibility.")

    # Patch read_csv(delim_whitespace=True)
    if not getattr(pd.read_csv, "_deeplenstronomy_compat", False):
        _orig_read_csv = pd.read_csv

        def _patched_read_csv(*args, **kwargs):
            if "delim_whitespace" in kwargs:
                dw = kwargs.pop("delim_whitespace")
                if dw:
                    kwargs.setdefault("sep", r"\s+")
            return _orig_read_csv(*args, **kwargs)

        _patched_read_csv._deeplenstronomy_compat = True  # type: ignore[attr-defined]
        pd.read_csv = _patched_read_csv  # type: ignore[assignment]
        print("Patched pandas.read_csv(delim_whitespace=...) for DeepLenstronomy compatibility.")



def uniform(minimum: float, maximum: float) -> dict[str, Any]:
    return {
        "DISTRIBUTION": {
            "NAME": "uniform",
            "PARAMETERS": {"minimum": float(minimum), "maximum": float(maximum)},
        }
    }


def normal(mean: float, std: float) -> dict[str, Any]:
    return {
        "DISTRIBUTION": {
            "NAME": "normal",
            "PARAMETERS": {"mean": float(mean), "std": float(std)},
        }
    }


def tiny_mass_profile(center_x: float = 0.0, center_y: float = 0.0) -> dict[str, Any]:
    return {
        "NAME": "SIE",
        "PARAMETERS": {
            "theta_E": 1.0e-6,
            "e1": 0.0,
            "e2": 0.0,
            "center_x": float(center_x),
            "center_y": float(center_y),
        },
    }


def _apply_static_visit_noise(
    ref_adu: np.ndarray,
    read_noise_e: float,
    gain_e_per_adu: float,
    poisson_mean_e: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Generate a fresh noisy visit from a static template-like image.

    Assumption:
      - ref_adu is approximately in ADU-like units
      - gain_e_per_adu converts ADU -> electrons
      - poisson_mean_e is a simple sky/background electron mean per pixel

    We keep the reference/template fixed across epochs, but create a new
    science image each epoch with fresh Poisson + read noise.
    """
    signal_e = np.clip(ref_adu, 0.0, None) * gain_e_per_adu
    lam = np.clip(signal_e + poisson_mean_e, 0.0, None)

    noisy_e = rng.poisson(lam).astype(np.float32)

    if read_noise_e > 0.0:
        noisy_e = noisy_e + rng.normal(
            loc=0.0,
            scale=read_noise_e,
            size=ref_adu.shape,
        ).astype(np.float32)

    noisy_adu = (noisy_e - poisson_mean_e) / max(gain_e_per_adu, 1.0e-6)
    return noisy_adu.astype(np.float32)

def build_default_deeplenstronomy_config(cfg: dict[str, Any]) -> dict[str, Any]:
    sim = cfg["simulation"]
    dataset_size_total = int(sim["dataset_size_total"])
    nites = [int(x) for x in sim["nites"]]
    bands = ",".join(sim["bands"])
    num_pix = int(sim["numPix"])
    pixel_scale = float(sim["pixel_scale"])
    seed = int(sim["seed"])

    read_noise = float(sim.get("read_noise", 5.40))
    ccd_gain = float(sim.get("ccd_gain", 1.51))

    fractions = sim.get("fractions", {})
    frac_lensed = float(fractions.get("lensed_sn", 0.25))
    frac_unlensed = float(fractions.get("unlensed_sn", 0.25))
    frac_static_lens = float(fractions.get("static_lens", 0.25))
    frac_static_nonlens = float(fractions.get("static_nonlens", 0.25))

    config = {
        "DATASET": {
            "NAME": "LensedSN_Multimodal_Modular",
            "PARAMETERS": {"SIZE": dataset_size_total, "OUTDIR": str(cfg["output"]["outdir"]), "SEED": seed},
        },
        "COSMOLOGY": {"PARAMETERS": {"H0": 70.0, "Om0": 0.3}},
        "IMAGE": {
            "PARAMETERS": {
                "exposure_time": 30.0,
                "numPix": num_pix,
                "pixel_scale": pixel_scale,
                "psf_type": "GAUSSIAN",
                "read_noise": read_noise,
                "ccd_gain": ccd_gain,
            }
        },
        "SURVEY": {
            "PARAMETERS": {
                "BANDS": bands,
                "seeing": uniform(0.55, 1.05),
                "magnitude_zero_point": 30.0,
                "sky_brightness": normal(22.5, 0.6),
                "num_exposures": 1,
            }
        },
    }

    config["SPECIES"] = {
        "GALAXY_1": {
            "NAME": "LENS",
            "LIGHT_PROFILE_1": {
                "NAME": "SERSIC_ELLIPSE",
                "PARAMETERS": {
                    "magnitude": normal(19.2, 0.7),
                    "center_x": 0.0,
                    "center_y": 0.0,
                    "R_sersic": normal(1.4, 0.35),
                    "n_sersic": normal(4.0, 0.6),
                    "e1": uniform(-0.25, 0.25),
                    "e2": uniform(-0.25, 0.25),
                },
            },
            "MASS_PROFILE_1": {
                "NAME": "SIE",
                "PARAMETERS": {
                    "theta_E": uniform(0.8, 1.6),
                    "e1": uniform(-0.20, 0.20),
                    "e2": uniform(-0.20, 0.20),
                    "center_x": 0.0,
                    "center_y": 0.0,
                },
            },
            "SHEAR_PROFILE_1": {
                "NAME": "SHEAR",
                "PARAMETERS": {"gamma1": normal(0.0, 0.03), "gamma2": normal(0.0, 0.03)},
            },
        },
        "GALAXY_2": {
            "NAME": "FOREGROUND",
            "LIGHT_PROFILE_1": {
                "NAME": "SERSIC_ELLIPSE",
                "PARAMETERS": {
                    "magnitude": normal(20.0, 0.9),
                    "center_x": normal(0.0, 0.12),
                    "center_y": normal(0.0, 0.12),
                    "R_sersic": normal(1.0, 0.3),
                    "n_sersic": normal(3.0, 0.8),
                    "e1": uniform(-0.25, 0.25),
                    "e2": uniform(-0.25, 0.25),
                },
            },
            "MASS_PROFILE_1": tiny_mass_profile(),
        },
        "GALAXY_3": {
            "NAME": "SOURCE",
            "LIGHT_PROFILE_1": {
                "NAME": "SERSIC_ELLIPSE",
                "PARAMETERS": {
                    "magnitude": normal(23.0, 0.8),
                    "center_x": normal(0.0, 0.18),
                    "center_y": normal(0.0, 0.18),
                    "R_sersic": normal(0.35, 0.10),
                    "n_sersic": normal(1.2, 0.35),
                    "e1": uniform(-0.30, 0.30),
                    "e2": uniform(-0.30, 0.30),
                },
            },
            "MASS_PROFILE_1": tiny_mass_profile(),
        },
        "POINTSOURCE_1": {
            "NAME": "SUPERNOVA",
            "HOST": "SOURCE",
            "MODEL": "ia_random",
            "PARAMETERS": {
                "magnitude": normal(22.0, 0.8),
                "sep": uniform(0.0, 0.35),
                "sep_unit": "arcsec",
                "angle": uniform(0.0, 6.28318530718),
            },
        },
        "NOISE_1": {"NAME": "POISSON_NOISE", "PARAMETERS": {"mean": 2.0}},
    }

    config["GEOMETRY"] = {
        "CONFIGURATION_1": {
            "NAME": "LENSED_SN",
            "FRACTION": frac_lensed,
            "PLANE_1": {"OBJECT_1": "LENS", "PARAMETERS": {"REDSHIFT": normal(0.35, 0.05)}},
            "PLANE_2": {"OBJECT_1": "SOURCE", "OBJECT_2": "SUPERNOVA", "PARAMETERS": {"REDSHIFT": normal(0.85, 0.10)}},
            "NOISE_SOURCE_1": "POISSON_NOISE",
            "TIMESERIES": {"NITES": nites, "OBJECTS": ["SUPERNOVA"]},
        },
        "CONFIGURATION_2": {
            "NAME": "UNLENSED_SN",
            "FRACTION": frac_unlensed,
            "PLANE_1": {"OBJECT_1": "FOREGROUND", "PARAMETERS": {"REDSHIFT": normal(0.25, 0.05)}},
            "PLANE_2": {"OBJECT_1": "SOURCE", "OBJECT_2": "SUPERNOVA", "PARAMETERS": {"REDSHIFT": normal(0.70, 0.10)}},
            "NOISE_SOURCE_1": "POISSON_NOISE",
            "TIMESERIES": {"NITES": nites, "OBJECTS": ["SUPERNOVA"]},
        },
        "CONFIGURATION_3": {
            "NAME": "STATIC_LENS",
            "FRACTION": frac_static_lens,
            "PLANE_1": {"OBJECT_1": "LENS", "PARAMETERS": {"REDSHIFT": normal(0.35, 0.05)}},
            "PLANE_2": {"OBJECT_1": "SOURCE", "PARAMETERS": {"REDSHIFT": normal(0.85, 0.10)}},
            "NOISE_SOURCE_1": "POISSON_NOISE",
        },
        "CONFIGURATION_4": {
            "NAME": "STATIC_NONLENS",
            "FRACTION": frac_static_nonlens,
            "PLANE_1": {"OBJECT_1": "FOREGROUND", "PARAMETERS": {"REDSHIFT": normal(0.25, 0.05)}},
            "PLANE_2": {"OBJECT_1": "SOURCE", "PARAMETERS": {"REDSHIFT": normal(0.70, 0.10)}},
            "NOISE_SOURCE_1": "POISSON_NOISE",
        },
    }
    return config


def compress_dynamic_range(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return np.sign(x) * np.log1p(np.abs(x)).astype(np.float32)


def _first_matching_column(columns: list[str], startswith: str | None = None, contains: str | None = None) -> str | None:
    for col in columns:
        if startswith is not None and not col.startswith(startswith):
            continue
        if contains is not None and contains not in col:
            continue
        return col
    return None


def _time_features(requested_nites: np.ndarray) -> np.ndarray:
    t = requested_nites.astype(np.float32)
    if len(t) == 1:
        t_norm = np.zeros_like(t)
        dt_norm = np.zeros_like(t)
    else:
        span = max(float(t.max() - t.min()), 1.0)
        t_norm = (t - t.mean()) / span
        dt_norm = np.diff(t, prepend=t[0]) / span
    return np.stack([t_norm, dt_norm], axis=1).astype(np.float32)


def generate_raw_dataset(config_yaml_path: str | Path, verbose: bool = True):
    """
    Run DeepLenstronomy after preparing required time-series support files
    and applying pandas compatibility patches.
    """
    config_yaml_path = Path(config_yaml_path)

    # DeepLenstronomy expects filters/ and seds/ in the current working directory.
    ensure_deeplenstronomy_timeseries_data(base_dir=Path.cwd())
    patch_pandas_for_deeplenstronomy()

    try:
        import deeplenstronomy.deeplenstronomy as dl
    except Exception as exc:
        raise RuntimeError(
            "DeepLenstronomy is required for synthetic generation. "
            "Install deeplenstronomy and lenstronomy first."
        ) from exc

    return dl.make_dataset(str(config_yaml_path), verbose=verbose, return_planes=True)

def package_deeplenstronomy_dataset(
    dataset,
    cfg: dict[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, Any], pd.DataFrame]:
    sim = cfg["simulation"]
    band_list = list(sim["bands"])
    requested_nites = np.array(sim["nites"], dtype=int)
    num_pix = int(sim["numPix"])
    positive_classes = set(cfg.get("packaging", {}).get("positive_classes", ["lensed_sn"]))
    metadata_fields = cfg.get("packaging", {}).get("metadata_fields", ["num_source_images"])
    read_noise_e = float(sim.get("read_noise", 5.40))
    gain_e_per_adu = float(sim.get("ccd_gain", 1.51))
    static_noise_poisson_mean_e = float(sim.get("static_noise_poisson_mean_e", 2.0))
    rng = np.random.default_rng(int(sim.get("seed", 0)))
    
    config_to_class = {
        "CONFIGURATION_1": "lensed_sn",
        "CONFIGURATION_2": "unlensed_sn",
        "CONFIGURATION_3": "static_lens",
        "CONFIGURATION_4": "static_nonlens",
    }

    records: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []

    system_counter = 0
    for cfg_name in dataset.configurations:
        class_name = config_to_class[cfg_name]
        label = 1 if class_name in positive_classes else 0

        images = np.asarray(getattr(dataset, f"{cfg_name}_images"), dtype=np.float32)
        planes = np.asarray(getattr(dataset, f"{cfg_name}_planes"), dtype=np.float32)
        metadata = getattr(dataset, f"{cfg_name}_metadata").copy()

        objid_col = _first_matching_column(list(metadata.columns), startswith="OBJID-")
        nite_col = _first_matching_column(list(metadata.columns), contains=f"-nite-{band_list[0]}")
        num_images_col = _first_matching_column(list(metadata.columns), contains="num_source_images")

        has_timeseries = objid_col is not None and nite_col is not None
        if has_timeseries:
            grouped = []
            for _, df_group in metadata.groupby(objid_col, sort=False):
                grouped.append(df_group.sort_values(nite_col).index.to_numpy())
        else:
            grouped = [np.array([idx], dtype=int) for idx in metadata.index.to_numpy()]

        for group in grouped:
            system_id = f"SYS_{system_counter:05d}"
            system_counter += 1

            science_seq = np.zeros((len(requested_nites), len(band_list), num_pix, num_pix), dtype=np.float32)
            reference_seq = np.zeros_like(science_seq)
            difference_seq = np.zeros_like(science_seq)
            mag_seq = np.full((len(requested_nites), len(band_list)), 99.0, dtype=np.float32)
            detect_mask = np.zeros_like(mag_seq, dtype=np.float32)
            time_mask = np.zeros((len(requested_nites),), dtype=np.float32)

            first_ref = None
            n_source_images_values: list[float] = []
            per_system_metadata: dict[str, float] = {field: np.nan for field in metadata_fields}

            if has_timeseries:
                for idx in group:
                    row = metadata.loc[idx]
                    nite = int(np.round(float(row[nite_col])))
                    if nite not in requested_nites:
                        continue
                    t = int(np.where(requested_nites == nite)[0][0])
                    science = images[idx]
                    ref = planes[idx, 0] + planes[idx, 1]
                    diff = science - ref
                    if first_ref is None:
                        first_ref = ref.copy()
                    science_seq[t] = science
                    reference_seq[t] = ref
                    difference_seq[t] = diff
                    time_mask[t] = 1.0

                    for b, band in enumerate(band_list):
                        mag_col = f"PLANE_2-OBJECT_2-magnitude-{band}"
                        if mag_col in metadata.columns:
                            mag_seq[t, b] = float(row[mag_col])
                            detect_mask[t, b] = 1.0

                    if num_images_col is not None and pd.notnull(row[num_images_col]):
                        try:
                            n_source_images_values.append(float(row[num_images_col]))
                        except Exception:
                            pass

                    for field in metadata_fields:
                        if field == "num_source_images":
                            continue
                        if field in metadata.columns and pd.notnull(row[field]):
                            per_system_metadata[field] = float(row[field])

                if first_ref is not None:
                    missing = np.all(reference_seq == 0, axis=(1, 2, 3))
                    reference_seq[missing] = first_ref
                    science_seq[missing] = first_ref
                    difference_seq[missing] = 0.0
            else:
                idx = int(group[0])
                row = metadata.loc[idx]
                ref = np.asarray(planes[idx, 0] + planes[idx, 1], dtype=np.float32)

                # Keep the reference/template fixed across epochs, but generate a fresh
                # noisy science visit at every requested epoch. This fixes the old bug
                # where static objects were effectively tiled identically through time.
                reference_seq[:] = ref

                for t in range(len(requested_nites)):
                    noisy_visit = np.stack(
                        [
                            _apply_static_visit_noise(
                                ref_adu=ref[b],
                                read_noise_e=read_noise_e,
                                gain_e_per_adu=gain_e_per_adu,
                                poisson_mean_e=static_noise_poisson_mean_e,
                                rng=rng,
                            )
                            for b in range(len(band_list))
                        ],
                        axis=0,
                    ).astype(np.float32)

                    science_seq[t] = noisy_visit
                    difference_seq[t] = noisy_visit - ref
                    time_mask[t] = 1.0

                if num_images_col is not None and pd.notnull(row[num_images_col]):
                    try:
                        n_source_images_values.append(float(row[num_images_col]))
                    except Exception:
                        pass

                for field in metadata_fields:
                    if field in metadata.columns and pd.notnull(row[field]):
                        per_system_metadata[field] = float(row[field])


            num_source_images = float(np.nanmedian(n_source_images_values)) if n_source_images_values else np.nan
            if "num_source_images" in per_system_metadata:
                per_system_metadata["num_source_images"] = num_source_images

            flux_seq = np.where(mag_seq < 90, 10.0 ** (-0.4 * (mag_seq - 25.0)), 0.0).astype(np.float32)
            time_features = _time_features(requested_nites)
            time_features = np.repeat(time_features[None, :, :], 1, axis=0)[0]

            image_stack = np.concatenate(
                [compress_dynamic_range(science_seq), compress_dynamic_range(reference_seq), compress_dynamic_range(difference_seq)],
                axis=1,
            )
            lightcurve = np.concatenate([flux_seq, detect_mask, time_features], axis=1).astype(np.float32)

            metadata_vector = np.array([per_system_metadata.get(field, np.nan) for field in metadata_fields], dtype=np.float32)
            metadata_mask = np.isfinite(metadata_vector).astype(np.float32)
            metadata_vector = np.nan_to_num(metadata_vector, nan=0.0)

            records.append(
                {
                    "system_id": system_id,
                    "class_name": class_name,
                    "label": label,
                    "images": image_stack,
                    "lightcurve": lightcurve,
                    "metadata": metadata_vector,
                    "time_mask": time_mask,
                    "metadata_mask": metadata_mask,
                }
            )
            rows.append(
                {
                    "system_id": system_id,
                    "class_name": class_name,
                    "label": label,
                    **{field: float(metadata_vector[i]) for i, field in enumerate(metadata_fields)},
                }
            )

    arrays = {
        "images": np.stack([r["images"] for r in records]).astype(np.float32),
        "lightcurve": np.stack([r["lightcurve"] for r in records]).astype(np.float32),
        "metadata": np.stack([r["metadata"] for r in records]).astype(np.float32),
        "time_mask": np.stack([r["time_mask"] for r in records]).astype(np.float32),
        "metadata_mask": np.stack([r["metadata_mask"] for r in records]).astype(np.float32),
        "y": np.array([r["label"] for r in records], dtype=np.int64),
        "system_id": np.array([r["system_id"] for r in records]),
        "class_name": np.array([r["class_name"] for r in records]),
    }

    meta = PackedDatasetMeta(
        version="0.1.0",
        image_shape=list(arrays["images"].shape[1:]),
        lightcurve_shape=list(arrays["lightcurve"].shape[1:]),
        metadata_shape=list(arrays["metadata"].shape[1:]),
        n_classes=2,
        class_names=sorted(set(arrays["class_name"].astype(str).tolist())),
        image_channel_names=[
            *[f"science_{b}" for b in band_list],
            *[f"reference_{b}" for b in band_list],
            *[f"difference_{b}" for b in band_list],
        ],
        lightcurve_feature_names=[
            *[f"flux_{b}" for b in band_list],
            *[f"detect_mask_{b}" for b in band_list],
            "t_norm",
            "dt_norm",
        ],
        metadata_feature_names=list(metadata_fields),
        time_values=requested_nites.astype(float).tolist(),
        bands=list(band_list),
        id_key="system_id",
    ).to_dict()

    index_df = pd.DataFrame(rows)
    return arrays, meta, index_df


def write_deeplenstronomy_yaml(config: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    return path


def generate_and_package(cfg: dict[str, Any]) -> dict[str, Any]:
    outdir = Path(cfg["output"]["outdir"])
    outdir.mkdir(parents=True, exist_ok=True)

    dl_cfg = build_default_deeplenstronomy_config(cfg)
    dl_yaml = write_deeplenstronomy_yaml(dl_cfg, outdir / "deeplenstronomy_config.yaml")
    raw_dataset = generate_raw_dataset(dl_yaml, verbose=cfg["output"].get("verbose", True))
    arrays, meta, index_df = package_deeplenstronomy_dataset(raw_dataset, cfg)

    packed_root = outdir / cfg["output"].get("packed_name", "lensed_sn_packed")
    npz_path, meta_path = save_packed_dataset(packed_root, arrays, meta)
    csv_path = outdir / "dataset_index.csv"
    index_df.to_csv(csv_path, index=False)

    return {
        "packed_npz": npz_path,
        "meta_json": meta_path,
        "csv_index": csv_path,
        "deeplenstronomy_yaml": dl_yaml,
    }

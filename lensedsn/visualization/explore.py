from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

try:
    from astropy.visualization import make_lupton_rgb
    HAS_ASTROPY = True
except Exception:
    HAS_ASTROPY = False

from lensedsn.data.packaging import load_packed_dataset


SplitName = Literal["train", "val", "test"]


@dataclass
class RunArtifacts:
    arrays: dict
    meta: dict
    split_indices: np.ndarray
    y_true: np.ndarray
    y_prob: np.ndarray
    threshold: float
    split_name: str
    run_dir: Path

    @property
    def table(self) -> pd.DataFrame:
        idx = self.split_indices
        df = pd.DataFrame(
            {
                "split_row": np.arange(len(idx)),
                "global_index": idx,
                "system_id": self.arrays["system_id"][idx].astype(str),
                "class_name": self.arrays["class_name"][idx].astype(str),
                "y_true": self.y_true.astype(int),
                "y_prob": self.y_prob.astype(float),
            }
        )
        df["y_pred"] = (df["y_prob"] >= self.threshold).astype(int)
        df["score_margin"] = np.abs(df["y_prob"] - self.threshold)
        df["error"] = (df["y_pred"] != df["y_true"]).astype(int)

        def case_name(row):
            yt = int(row["y_true"])
            yp = int(row["y_pred"])
            if yt == 1 and yp == 1:
                return "TP"
            if yt == 0 and yp == 0:
                return "TN"
            if yt == 0 and yp == 1:
                return "FP"
            return "FN"

        df["case"] = df.apply(case_name, axis=1)
        return df


def load_run_artifacts(
    data_npz: str | Path,
    run_dir: str | Path,
    split_name: SplitName = "test",
) -> RunArtifacts:
    data_npz = Path(data_npz)
    run_dir = Path(run_dir)

    arrays, meta = load_packed_dataset(data_npz)

    with (run_dir / "splits.json").open("r", encoding="utf-8") as f:
        splits = json.load(f)

    split_indices = np.asarray(splits[split_name], dtype=int)

    pred_npz = np.load(run_dir / f"{split_name}_predictions.npz", allow_pickle=True)
    y_true = pred_npz["y_true"].astype(int)
    y_prob = pred_npz["y_prob"].astype(float)

    with (run_dir / f"{split_name}_metrics.json").open("r", encoding="utf-8") as f:
        metrics = json.load(f)
    threshold = float(metrics["threshold"])

    if len(split_indices) != len(y_true):
        raise ValueError(
            f"Mismatch: split '{split_name}' has {len(split_indices)} indices "
            f"but predictions file has {len(y_true)} rows."
        )

    return RunArtifacts(
        arrays=arrays,
        meta=meta,
        split_indices=split_indices,
        y_true=y_true,
        y_prob=y_prob,
        threshold=threshold,
        split_name=split_name,
        run_dir=run_dir,
    )


def select_examples(
    artifacts: RunArtifacts,
    mode: str = "top_predicted_positive",
    top_k: int = 24,
) -> pd.DataFrame:
    df = artifacts.table.copy()

    if mode == "top_predicted_positive":
        return df.sort_values("y_prob", ascending=False).head(top_k)
    if mode == "top_predicted_negative":
        return df.sort_values("y_prob", ascending=True).head(top_k)
    if mode == "false_positives":
        return df[df["case"] == "FP"].sort_values("y_prob", ascending=False).head(top_k)
    if mode == "false_negatives":
        return df[df["case"] == "FN"].sort_values("y_prob", ascending=True).head(top_k)
    if mode == "true_positives":
        return df[df["case"] == "TP"].sort_values("y_prob", ascending=False).head(top_k)
    if mode == "true_negatives":
        return df[df["case"] == "TN"].sort_values("y_prob", ascending=True).head(top_k)
    if mode == "most_uncertain":
        return df.sort_values("score_margin", ascending=True).head(top_k)
    if mode == "highest_error_confidence":
        return df[df["error"] == 1].sort_values("score_margin", ascending=False).head(top_k)

    raise ValueError(f"Unknown selection mode: {mode}")


def _channel_group_slices(n_channels: int, n_bands: int) -> dict[str, slice]:
    expected = 3 * n_bands
    if n_channels < expected:
        raise ValueError(
            f"Expected at least {expected} channels for science/reference/difference, "
            f"but got {n_channels}."
        )
    return {
        "science": slice(0, n_bands),
        "reference": slice(n_bands, 2 * n_bands),
        "difference": slice(2 * n_bands, 3 * n_bands),
    }


def make_rgb_epoch(
    epoch_cube: np.ndarray,
    bands: list[str],
    source: str = "science",
    rgb_band_order: tuple[str, str, str] = ("i", "r", "g"),
    q: float = 11.0,
    stretch: float = 40.0,
    flipud: bool = True,
) -> np.ndarray:
    n_channels = epoch_cube.shape[0]
    n_bands = len(bands)
    group = _channel_group_slices(n_channels, n_bands)[source]
    cube = epoch_cube[group]

    band_to_idx = {b: i for i, b in enumerate(bands)}
    for b in rgb_band_order:
        if b not in band_to_idx:
            raise ValueError(f"Band '{b}' not found in bands={bands}")

    r = cube[band_to_idx[rgb_band_order[0]]]
    g = cube[band_to_idx[rgb_band_order[1]]]
    b = cube[band_to_idx[rgb_band_order[2]]]

    if HAS_ASTROPY:
        rgb = make_lupton_rgb(r, g, b, Q=q, stretch=stretch)
    else:
        stack = np.stack([r, g, b], axis=-1)
        lo, hi = np.percentile(stack, [1, 99])
        rgb = np.clip((stack - lo) / max(hi - lo, 1e-6), 0, 1)

    if flipud:
        rgb = np.flipud(rgb)
    return rgb


def plot_cutout_grid(
    artifacts: RunArtifacts,
    selected: pd.DataFrame,
    epoch_index: int = 0,
    source: str = "science",
    rgb: bool = True,
    rgb_band_order: tuple[str, str, str] = ("i", "r", "g"),
    cols: int = 6,
    figsize_per_panel: tuple[float, float] = (3.1, 3.1),
):
    n = len(selected)
    if n == 0:
        raise ValueError("selected is empty")

    bands = list(artifacts.meta["bands"])
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(cols * figsize_per_panel[0], rows * figsize_per_panel[1]),
        squeeze=False,
    )
    axes = axes.ravel()

    for ax in axes[n:]:
        ax.axis("off")

    for ax, (_, row) in zip(axes, selected.iterrows()):
        i = int(row["global_index"])
        cube = artifacts.arrays["images"][i, epoch_index]

        if rgb:
            img = make_rgb_epoch(
                cube,
                bands=bands,
                source=source,
                rgb_band_order=rgb_band_order,
            )
            ax.imshow(img, aspect="equal")
        else:
            n_bands = len(bands)
            sl = _channel_group_slices(cube.shape[0], n_bands)[source]
            mono = cube[sl.start]
            ax.imshow(np.flipud(mono), cmap="gray", aspect="equal")

        ax.set_title(
            f"{row['system_id']}\n"
            f"p={row['y_prob']:.3f}, y={int(row['y_true'])}, pred={int(row['y_pred'])}\n"
            f"{row['case']}",
            fontsize=8,
        )
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        f"{artifacts.split_name} | epoch={epoch_index} | source={source} | n={n}",
        fontsize=14,
    )
    fig.tight_layout()
    return fig


def plot_cutout_comparison_grid(
    artifacts: RunArtifacts,
    selected: pd.DataFrame,
    epoch_index: int = 0,
    rgb_source: str = "science",
    mono_source: str = "science",
    mono_band: str = "i",
    rgb_band_order: tuple[str, str, str] = ("i", "r", "g"),
    cols: int = 4,
    figsize_per_object: tuple[float, float] = (6.2, 3.2),
):
    bands = list(artifacts.meta["bands"])
    n = len(selected)

    if n == 0:
        raise ValueError("selected is empty")

    if mono_band not in bands:
        raise ValueError(f"mono_band={mono_band!r} not found in bands={bands}")

    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(
        rows,
        cols * 2,
        figsize=(cols * figsize_per_object[0], rows * figsize_per_object[1]),
        squeeze=False,
    )
    axes = axes.ravel()

    for ax in axes:
        ax.axis("off")

    n_bands = len(bands)
    band_to_idx = {b: i for i, b in enumerate(bands)}

    for obj_idx, (_, row) in enumerate(selected.iterrows()):
        i = int(row["global_index"])
        cube = artifacts.arrays["images"][i, epoch_index]

        rgb_ax = axes[2 * obj_idx]
        mono_ax = axes[2 * obj_idx + 1]

        rgb = make_rgb_epoch(
            cube,
            bands=bands,
            source=rgb_source,
            rgb_band_order=rgb_band_order,
        )
        rgb_ax.imshow(rgb, aspect="equal")
        rgb_ax.set_title(
            f"{row['system_id']}\nRGB ({rgb_source})\n"
            f"p={row['y_prob']:.3f}, y={int(row['y_true'])}, pred={int(row['y_pred'])}\n"
            f"{row['case']}",
            fontsize=8,
        )
        rgb_ax.set_xticks([])
        rgb_ax.set_yticks([])

        sl = _channel_group_slices(cube.shape[0], n_bands)[mono_source]
        mono = cube[sl.start + band_to_idx[mono_band]]
        mono = np.flipud(mono)

        mono_ax.imshow(mono, cmap="bone", aspect="equal")
        mono_ax.set_title(f"{mono_source} {mono_band}-band", fontsize=8)
        mono_ax.set_xticks([])
        mono_ax.set_yticks([])

    fig.suptitle(
        f"{artifacts.split_name} | epoch={epoch_index} | RGB={rgb_source} | mono={mono_source}:{mono_band}",
        fontsize=14,
    )
    fig.tight_layout()
    return fig


def plot_lightcurves(
    artifacts: RunArtifacts,
    selected: pd.DataFrame,
    cols: int = 4,
    figsize_per_panel: tuple[float, float] = (4.2, 3.2),
):
    n = len(selected)
    if n == 0:
        raise ValueError("selected is empty")

    bands = list(artifacts.meta["bands"])
    time_values = np.asarray(artifacts.meta["time_values"], dtype=float)

    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(cols * figsize_per_panel[0], rows * figsize_per_panel[1]),
        squeeze=False,
    )
    axes = axes.ravel()

    for ax in axes[n:]:
        ax.axis("off")

    n_bands = len(bands)

    for ax, (_, row) in zip(axes, selected.iterrows()):
        i = int(row["global_index"])
        lc = artifacts.arrays["lightcurve"][i]

        flux = lc[:, :n_bands]
        detect = lc[:, n_bands : 2 * n_bands]

        for b_idx, band in enumerate(bands):
            mask = detect[:, b_idx] > 0.5
            ax.plot(time_values, flux[:, b_idx], marker="o", label=band, alpha=0.8)
            if mask.any():
                ax.scatter(time_values[mask], flux[mask, b_idx], s=25)

        ax.axhline(0.0, lw=0.8, alpha=0.5)
        ax.set_title(
            f"{row['system_id']}\n"
            f"p={row['y_prob']:.3f}, y={int(row['y_true'])}, pred={int(row['y_pred'])}",
            fontsize=8,
        )
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Flux-like value")

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper right")
    fig.tight_layout()
    return fig


def plot_roc_curve(artifacts: RunArtifacts):
    y_true = artifacts.y_true
    y_prob = artifacts.y_prob
    thr = artifacts.threshold

    fpr, tpr, _ = roc_curve(y_true, y_prob)

    y_pred = (y_prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    point_fpr = fp / max(fp + tn, 1)
    point_tpr = tp / max(tp + fn, 1)

    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.plot(fpr, tpr, lw=2, label="ROC")
    ax.plot([0, 1], [0, 1], "--", lw=1)
    ax.scatter([point_fpr], [point_tpr], s=80, label=f"threshold={thr:.2f}")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"{artifacts.split_name} ROC")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_pr_curve(artifacts: RunArtifacts):
    y_true = artifacts.y_true
    y_prob = artifacts.y_prob
    thr = artifacts.threshold

    precision, recall, _ = precision_recall_curve(y_true, y_prob)

    y_pred = (y_prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    point_precision = tp / max(tp + fp, 1)
    point_recall = tp / max(tp + fn, 1)

    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.plot(recall, precision, lw=2, label="PR")
    ax.scatter([point_recall], [point_precision], s=80, label=f"threshold={thr:.2f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"{artifacts.split_name} Precision-Recall")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_confusion(artifacts: RunArtifacts):
    y_pred = (artifacts.y_prob >= artifacts.threshold).astype(int)
    cm = confusion_matrix(artifacts.y_true, y_pred, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    im = ax.imshow(cm, cmap="Blues")
    for (r, c), v in np.ndenumerate(cm):
        ax.text(c, r, str(v), ha="center", va="center", fontsize=14)
    ax.set_xticks([0, 1], labels=["pred 0", "pred 1"])
    ax.set_yticks([0, 1], labels=["true 0", "true 1"])
    ax.set_title(f"{artifacts.split_name} confusion @ {artifacts.threshold:.2f}")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig
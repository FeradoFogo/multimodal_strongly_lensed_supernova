#!/usr/bin/env python
from __future__ import annotations

from pathlib import Path
import sys
import json
import copy
import argparse
import subprocess

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lensedsn.data.packaging import load_packed_dataset, save_packed_dataset


def clone_arrays(arrays: dict) -> dict:
    out = {}
    for k, v in arrays.items():
        if isinstance(v, np.ndarray):
            out[k] = np.array(v, copy=True)
        else:
            out[k] = copy.deepcopy(v)
    return out


def make_ablated_arrays(arrays: dict, keep_modalities: set[str]) -> dict:
    out = clone_arrays(arrays)

    if "image" not in keep_modalities and "images" in out:
        out["images"] = np.zeros_like(out["images"])

    if "lightcurve" not in keep_modalities and "lightcurve" in out:
        out["lightcurve"] = np.zeros_like(out["lightcurve"])

    if "metadata" not in keep_modalities and "metadata" in out:
        out["metadata"] = np.zeros_like(out["metadata"])
        if "metadata_mask" in out:
            out["metadata_mask"] = np.zeros_like(out["metadata_mask"])

    return out


def save_ablation_dataset(
    base_npz: Path,
    ablation_name: str,
    keep_modalities: set[str],
    out_root: Path,
) -> tuple[Path, Path]:
    arrays, meta = load_packed_dataset(base_npz)
    ablated_arrays = make_ablated_arrays(arrays, keep_modalities)

    meta_out = copy.deepcopy(meta)
    meta_out["ablation_name"] = ablation_name
    meta_out["kept_modalities"] = sorted(list(keep_modalities))

    npz_path, meta_path = save_packed_dataset(out_root, ablated_arrays, meta_out)
    return Path(npz_path), Path(meta_path)


def run_train(
    python_exe: str,
    train_script: Path,
    data_npz: Path,
    model_config: Path,
    train_config: Path,
    run_dir: Path,
) -> None:
    cmd = [
        python_exe,
        str(train_script),
        "--data",
        str(data_npz),
        "--model-config",
        str(model_config),
        "--train-config",
        str(train_config),
        "--outdir",
        str(run_dir),
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def read_run_summary(run_dir: Path) -> dict:
    summary_path = run_dir / "run_summary.json"
    with summary_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_predictions_and_metrics(run_dir: Path, split: str = "test") -> tuple[np.ndarray, np.ndarray, float, dict]:
    pred_path = run_dir / f"{split}_predictions.npz"
    metrics_path = run_dir / f"{split}_metrics.json"

    pred = np.load(pred_path, allow_pickle=True)
    with metrics_path.open("r", encoding="utf-8") as f:
        metrics = json.load(f)

    y_true = pred["y_true"].astype(int)
    y_prob = pred["y_prob"].astype(float)
    threshold = float(metrics["threshold"])
    return y_true, y_prob, threshold, metrics


def save_single_score_histogram(
    run_dir: Path,
    outdir: Path,
    ablation_name: str,
    model_name: str,
    split: str = "test",
    bins: int = 25,
) -> dict:
    y_true, y_prob, threshold, metrics = load_predictions_and_metrics(run_dir, split=split)

    neg = y_prob[y_true == 0]
    pos = y_prob[y_true == 1]

    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    if len(neg) > 0:
        ax.hist(neg, bins=bins, alpha=0.6, label="true 0")
    if len(pos) > 0:
        ax.hist(pos, bins=bins, alpha=0.6, label="true 1")

    ax.axvline(threshold, linestyle="--", linewidth=2, label=f"thr={threshold:.2f}")
    ax.set_title(
        f"{ablation_name} | {model_name} | {split}\n"
        f"AUROC={metrics.get('auroc', float('nan')):.3f}, "
        f"AUPRC={metrics.get('auprc', float('nan')):.3f}, "
        f"F1={metrics.get('f1', float('nan')):.3f}"
    )
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Count")
    ax.legend()
    fig.tight_layout()

    outpath = outdir / f"{ablation_name}__{model_name}__{split}_score_hist.png"
    fig.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close(fig)

    return {
        "ablation_name": ablation_name,
        "model_name": model_name,
        "split": split,
        "threshold": threshold,
        "n_true_0": int((y_true == 0).sum()),
        "n_true_1": int((y_true == 1).sum()),
        "mean_score_true_0": float(np.mean(neg)) if len(neg) else np.nan,
        "mean_score_true_1": float(np.mean(pos)) if len(pos) else np.nan,
        "median_score_true_0": float(np.median(neg)) if len(neg) else np.nan,
        "median_score_true_1": float(np.median(pos)) if len(pos) else np.nan,
        "auroc": float(metrics.get("auroc", np.nan)),
        "auprc": float(metrics.get("auprc", np.nan)),
        "f1": float(metrics.get("f1", np.nan)),
        "precision": float(metrics.get("precision", np.nan)),
        "recall": float(metrics.get("recall", np.nan)),
        "histogram_path": str(outpath),
    }


def save_combined_histogram_panel(
    run_info: list[dict],
    outdir: Path,
    split: str = "test",
    bins: int = 25,
) -> None:
    if not run_info:
        return

    n = len(run_info)
    ncols = 2
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 4.8 * nrows), squeeze=False)
    axes = axes.ravel()

    for ax in axes[n:]:
        ax.axis("off")

    for ax, info in zip(axes, run_info):
        run_dir = Path(info["run_dir"])
        ablation_name = info["ablation_name"]
        model_name = info["model_name"]

        y_true, y_prob, threshold, metrics = load_predictions_and_metrics(run_dir, split=split)

        neg = y_prob[y_true == 0]
        pos = y_prob[y_true == 1]

        if len(neg) > 0:
            ax.hist(neg, bins=bins, alpha=0.6, label="true 0")
        if len(pos) > 0:
            ax.hist(pos, bins=bins, alpha=0.6, label="true 1")

        ax.axvline(threshold, linestyle="--", linewidth=2, label=f"thr={threshold:.2f}")
        ax.set_title(
            f"{ablation_name} | {model_name}\n"
            f"AUROC={metrics.get('auroc', float('nan')):.3f}, "
            f"AUPRC={metrics.get('auprc', float('nan')):.3f}, "
            f"F1={metrics.get('f1', float('nan')):.3f}"
        )
        ax.set_xlabel("Predicted probability")
        ax.set_ylabel("Count")
        ax.legend(fontsize=8)

    fig.suptitle(f"Score histograms across ablations ({split})", fontsize=16)
    fig.tight_layout()
    fig.savefig(outdir / f"combined_{split}_score_histograms.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run modality ablations by creating ablated packed datasets and training models on them."
    )
    parser.add_argument("--data", type=str, required=True, help="Base packed dataset NPZ")
    parser.add_argument("--train-config", type=str, required=True, help="Training YAML")
    parser.add_argument("--model-configs", type=str, nargs="+", required=True, help="One or more model YAML files")
    parser.add_argument("--outdir", type=str, required=True, help="Root output directory")
    parser.add_argument("--python-executable", type=str, default=sys.executable, help="Python executable to use")
    parser.add_argument("--include-metadata-only", action="store_true", help="Also run metadata-only ablation")
    parser.add_argument(
        "--hist-split",
        type=str,
        default="both",
        choices=["val", "test", "both"],
        help="Which split(s) to use for score histogram outputs"
    )
    parser.add_argument("--hist-bins", type=int, default=25)
    args = parser.parse_args()

    base_npz = Path(args.data).resolve()
    train_config = Path(args.train_config).resolve()
    model_configs = [Path(p).resolve() for p in args.model_configs]
    outdir = Path(args.outdir).resolve()

    datasets_dir = outdir / "datasets"
    runs_dir = outdir / "runs"
    hist_dir = outdir / "score_histograms"
    datasets_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
    hist_dir.mkdir(parents=True, exist_ok=True)

    train_script = ROOT / "scripts" / "train.py"

    ablations: list[tuple[str, set[str]]] = [
        ("multimodal", {"image", "lightcurve", "metadata"}),
        ("image_only", {"image"}),
        ("lightcurve_only", {"lightcurve"}),
        ("image_lightcurve_only", {"image", "lightcurve"}),
    ]

    if args.include_metadata_only:
        ablations.append(("metadata_only", {"metadata"}))

    manifest = {
        "base_dataset": str(base_npz),
        "train_config": str(train_config),
        "model_configs": [str(p) for p in model_configs],
        "ablations": [],
    }

    rows = []
    all_run_info = []

    for ablation_name, keep_modalities in ablations:
        dataset_root = datasets_dir / ablation_name
        data_npz, data_meta = save_ablation_dataset(
            base_npz=base_npz,
            ablation_name=ablation_name,
            keep_modalities=keep_modalities,
            out_root=dataset_root,
        )

        manifest["ablations"].append(
            {
                "ablation_name": ablation_name,
                "kept_modalities": sorted(list(keep_modalities)),
                "dataset_npz": str(data_npz),
                "dataset_meta": str(data_meta),
            }
        )

        for model_config in model_configs:
            model_name = model_config.stem
            run_dir = runs_dir / ablation_name / model_name

            run_train(
                python_exe=args.python_executable,
                train_script=train_script,
                data_npz=data_npz,
                model_config=model_config,
                train_config=train_config,
                run_dir=run_dir,
            )

            summary = read_run_summary(run_dir)
            row = {
                "ablation_name": ablation_name,
                "kept_modalities": ",".join(sorted(list(keep_modalities))),
                "model_name": model_name,
                "device": summary.get("device"),
                "best_threshold": summary.get("best_threshold"),
                "val_auroc": summary.get("val_metrics", {}).get("auroc"),
                "val_auprc": summary.get("val_metrics", {}).get("auprc"),
                "val_f1": summary.get("val_metrics", {}).get("f1"),
                "test_auroc": summary.get("test_metrics", {}).get("auroc"),
                "test_auprc": summary.get("test_metrics", {}).get("auprc"),
                "test_f1": summary.get("test_metrics", {}).get("f1"),
                "test_precision": summary.get("test_metrics", {}).get("precision"),
                "test_recall": summary.get("test_metrics", {}).get("recall"),
                "test_accuracy": summary.get("test_metrics", {}).get("accuracy"),
                "test_tn": summary.get("test_metrics", {}).get("tn"),
                "test_fp": summary.get("test_metrics", {}).get("fp"),
                "test_fn": summary.get("test_metrics", {}).get("fn"),
                "test_tp": summary.get("test_metrics", {}).get("tp"),
                "run_dir": str(run_dir),
            }
            rows.append(row)
            all_run_info.append(row)

    manifest_path = outdir / "ablation_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(
            by=["model_name", "test_auprc", "test_auroc", "test_f1"],
            ascending=[True, False, False, False],
        )
    csv_path = outdir / "ablation_results.csv"
    df.to_csv(csv_path, index=False)

    score_rows = []

    splits_to_make = []
    if args.hist_split == "both":
        splits_to_make = ["val", "test"]
    else:
        splits_to_make = [args.hist_split]

    for split in splits_to_make:
        for info in all_run_info:
            score_row = save_single_score_histogram(
                run_dir=Path(info["run_dir"]),
                outdir=hist_dir,
                ablation_name=info["ablation_name"],
                model_name=info["model_name"],
                split=split,
                bins=args.hist_bins,
            )
            score_rows.append(score_row)

        save_combined_histogram_panel(
            run_info=all_run_info,
            outdir=hist_dir,
            split=split,
            bins=args.hist_bins,
        )

    score_df = pd.DataFrame(score_rows)
    score_csv_path = outdir / "ablation_score_summary.csv"
    score_df.to_csv(score_csv_path, index=False)

    print(f"Saved manifest to: {manifest_path}")
    print(f"Saved results table to: {csv_path}")
    print(f"Saved score summary to: {score_csv_path}")
    print(f"Saved score histograms under: {hist_dir}")

    if not df.empty:
        print("\nTop rows:")
        print(df.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
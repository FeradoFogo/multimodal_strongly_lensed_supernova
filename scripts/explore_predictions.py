#!/usr/bin/env python
from __future__ import annotations

from pathlib import Path
import sys
import json
import argparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lensedsn.visualization.explore import (
    load_run_artifacts,
    plot_cutout_grid,
    plot_cutout_comparison_grid,
    plot_lightcurves,
    plot_roc_curve,
    plot_pr_curve,
    plot_confusion,
    select_examples,
)


def resolve_epoch_index(artifacts, epoch_name: str) -> int:
    time_values = artifacts.meta.get("time_values", [])
    n_t = len(time_values)

    if n_t <= 0:
        return 0
    if epoch_name == "first":
        return 0
    if epoch_name == "mid":
        return n_t // 2
    if epoch_name == "last":
        return n_t - 1

    try:
        idx = int(epoch_name)
        return max(0, min(idx, n_t - 1))
    except ValueError as exc:
        raise ValueError(
            f"Invalid --epoch value: {epoch_name}. Use first, mid, last, or an integer."
        ) from exc


def save_score_histogram(artifacts, outdir: Path) -> None:
    df = artifacts.table

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    vals0 = df.loc[df["y_true"] == 0, "y_prob"].to_numpy()
    vals1 = df.loc[df["y_true"] == 1, "y_prob"].to_numpy()

    if len(vals0) > 0:
        ax.hist(vals0, bins=25, alpha=0.6, label="true 0")
    if len(vals1) > 0:
        ax.hist(vals1, bins=25, alpha=0.6, label="true 1")

    ax.axvline(
        artifacts.threshold,
        linestyle="--",
        linewidth=2,
        label=f"threshold={artifacts.threshold:.2f}",
    )
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Count")
    ax.set_title(f"{artifacts.split_name} score distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / f"{artifacts.split_name}_score_hist.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_case_count_plot(artifacts, outdir: Path) -> None:
    df = artifacts.table
    counts = df["case"].value_counts()
    order = ["TP", "TN", "FP", "FN"]
    vals = [int(counts.get(k, 0)) for k in order]

    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    ax.bar(order, vals)
    ax.set_xlabel("Case type")
    ax.set_ylabel("Count")
    ax.set_title(f"{artifacts.split_name} case counts @ threshold={artifacts.threshold:.2f}")
    for i, v in enumerate(vals):
        ax.text(i, v, str(v), ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(outdir / f"{artifacts.split_name}_case_counts.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_standard_plots(artifacts, outdir: Path) -> None:
    fig = plot_roc_curve(artifacts)
    fig.savefig(outdir / f"{artifacts.split_name}_roc.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig = plot_pr_curve(artifacts)
    fig.savefig(outdir / f"{artifacts.split_name}_pr.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig = plot_confusion(artifacts)
    fig.savefig(outdir / f"{artifacts.split_name}_confusion.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    save_score_histogram(artifacts, outdir)
    save_case_count_plot(artifacts, outdir)

    artifacts.table.to_csv(outdir / f"{artifacts.split_name}_prediction_table.csv", index=False)


def save_gallery(
    artifacts,
    outdir: Path,
    mode: str,
    top_k: int,
    epoch_index: int,
    source: str,
    rgb: bool,
    extended_view: bool = False,
    mono_source: str = "science",
    mono_band: str = "i",
) -> dict:
    selected = select_examples(artifacts, mode=mode, top_k=top_k)
    stem = f"{artifacts.split_name}_{mode}_k{top_k}_epoch{epoch_index}_{source}"

    selected.to_csv(outdir / f"{stem}_table.csv", index=False)

    if selected.empty:
        print(f"[skip] {mode}: no objects found")
        return {
            "mode": mode,
            "count": 0,
            "status": "empty",
            "epoch_index": epoch_index,
            "source": source,
            "rgb": rgb,
            "extended_view": extended_view,
            "mono_source": mono_source,
            "mono_band": mono_band,
        }

    if extended_view:
        fig = plot_cutout_comparison_grid(
            artifacts,
            selected,
            epoch_index=epoch_index,
            rgb_source=source,
            mono_source=mono_source,
            mono_band=mono_band,
        )
        fig.savefig(outdir / f"{stem}_cutouts_comparison.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
    else:
        fig = plot_cutout_grid(
            artifacts,
            selected,
            epoch_index=epoch_index,
            source=source,
            rgb=rgb,
        )
        fig.savefig(outdir / f"{stem}_cutouts.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    fig = plot_lightcurves(artifacts, selected)
    fig.savefig(outdir / f"{stem}_lightcurves.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    return {
        "mode": mode,
        "count": int(len(selected)),
        "status": "ok",
        "epoch_index": epoch_index,
        "source": source,
        "rgb": rgb,
        "extended_view": extended_view,
        "mono_source": mono_source,
        "mono_band": mono_band,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a curated exploration report for one trained run."
    )
    parser.add_argument("--data", type=str, required=True, help="Packed dataset NPZ")
    parser.add_argument("--run-dir", type=str, required=True, help="Run directory")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--save-dir", type=str, default=None, help="Output directory")
    parser.add_argument("--epoch", type=str, default="mid", help="first, mid, last, or integer")
    parser.add_argument("--top-k-main", type=int, default=24)
    parser.add_argument("--top-k-errors", type=int, default=16)
    parser.add_argument("--extended", action="store_true", help="Include extra galleries")
    parser.add_argument("--mono-source", type=str, default="science", choices=["science", "reference", "difference"])
    parser.add_argument("--mono-band", type=str, default="i")
    args = parser.parse_args()

    artifacts = load_run_artifacts(
        data_npz=args.data,
        run_dir=args.run_dir,
        split_name=args.split,
    )

    outdir = Path(args.save_dir) if args.save_dir else Path(args.run_dir) / "exploration"
    outdir.mkdir(parents=True, exist_ok=True)

    epoch_index = resolve_epoch_index(artifacts, args.epoch)

    save_standard_plots(artifacts, outdir)

    jobs = [
        {
            "mode": "top_predicted_positive",
            "top_k": args.top_k_main,
            "source": "science",
            "rgb": True,
        },
        {
            "mode": "most_uncertain",
            "top_k": args.top_k_main,
            "source": "science",
            "rgb": True,
        },
        {
            "mode": "false_positives",
            "top_k": args.top_k_errors,
            "source": "science",
            "rgb": True,
        },
        {
            "mode": "false_negatives",
            "top_k": args.top_k_errors,
            "source": "science",
            "rgb": True,
        },
    ]

    if args.extended:
        jobs.extend(
            [
                {
                    "mode": "true_positives",
                    "top_k": args.top_k_main,
                    "source": "science",
                    "rgb": True,
                },
                {
                    "mode": "top_predicted_negative",
                    "top_k": args.top_k_main,
                    "source": "science",
                    "rgb": True,
                },
            ]
        )

    manifest = {
        "split": artifacts.split_name,
        "threshold": float(artifacts.threshold),
        "epoch_index": int(epoch_index),
        "jobs": [],
    }

    for job in jobs:
        info = save_gallery(
            artifacts=artifacts,
            outdir=outdir,
            mode=job["mode"],
            top_k=job["top_k"],
            epoch_index=epoch_index,
            source=job["source"],
            rgb=job["rgb"],
            extended_view=args.extended,
            mono_source=args.mono_source,
            mono_band=args.mono_band,
        )
        manifest["jobs"].append(info)

    with (outdir / f"{artifacts.split_name}_report_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Saved report to: {outdir}")


if __name__ == "__main__":
    main()
#!/usr/bin/env python
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
import csv
import subprocess
import sys
from pathlib import Path

from lensedsn.config import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and compare multiple model configs.")
    parser.add_argument("--data", type=str, required=True, help="Packed dataset NPZ.")
    parser.add_argument("--train-config", type=str, required=True, help="Training YAML.")
    parser.add_argument("--model-configs", type=str, nargs="+", required=True, help="One or more model YAML configs.")
    parser.add_argument("--outdir", type=str, required=True, help="Root output directory.")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    rows = []
    for model_config in args.model_configs:
        model_cfg = load_yaml(model_config)
        run_name = Path(model_config).stem
        run_dir = outdir / run_name
        cmd = [
            sys.executable,
            "scripts/train.py",
            "--data", args.data,
            "--model-config", model_config,
            "--train-config", args.train_config,
            "--outdir", str(run_dir),
        ]
        print("Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)

        import json
        summary = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
        row = {
            "model_name": run_name,
            "fusion": model_cfg["fusion"],
            "hidden_dim": model_cfg["hidden_dim"],
            "test_auprc": summary["test_metrics"].get("auprc"),
            "test_auroc": summary["test_metrics"].get("auroc"),
            "test_f1": summary["test_metrics"].get("f1"),
            "test_recall": summary["test_metrics"].get("recall"),
            "test_precision": summary["test_metrics"].get("precision"),
            "threshold": summary["test_metrics"].get("threshold"),
            "run_dir": summary["run_dir"],
        }
        rows.append(row)

    rows.sort(key=lambda x: (float("-inf") if x["test_auprc"] is None else x["test_auprc"]), reverse=True)

    summary_csv = outdir / "model_comparison.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("Saved comparison table to:", summary_csv)
    print("Best model:", rows[0]["model_name"])
    print(rows[0])


if __name__ == "__main__":
    main()

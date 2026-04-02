#!/usr/bin/env python
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
from pathlib import Path

from lensedsn.config import load_yaml
from lensedsn.data.generator import generate_and_package


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and package synthetic lensed-SN multimodal data.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--outdir", type=str, default=None, help="Optional override for output directory.")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    if args.outdir is not None:
        cfg.setdefault("output", {})
        cfg["output"]["outdir"] = str(Path(args.outdir).resolve())

    outputs = generate_and_package(cfg)
    print("Generation complete.")
    for key, value in outputs.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()

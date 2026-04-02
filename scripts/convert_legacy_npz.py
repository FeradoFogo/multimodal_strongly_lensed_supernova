#!/usr/bin/env python
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse

from lensedsn.data.legacy import convert_notebook_npz


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert legacy notebook NPZ to packed multimodal schema.")
    parser.add_argument("--input", type=str, required=True, help="Legacy NPZ produced by the original notebook.")
    parser.add_argument("--output-root", type=str, required=True, help="Root path for converted packed dataset.")
    args = parser.parse_args()

    npz_path, meta_path = convert_notebook_npz(args.input, args.output_root)
    print("Converted successfully.")
    print("NPZ :", npz_path)
    print("META:", meta_path)


if __name__ == "__main__":
    main()

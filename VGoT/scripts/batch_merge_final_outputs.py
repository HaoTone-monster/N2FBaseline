#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Batch merge all final_outputs result dirs.")
    parser.add_argument("--root", default="final_outputs")
    parser.add_argument("--skip", action="append", default=[])
    return parser.parse_args()


def main():
    args = parse_args()
    root = Path(args.root)
    merge_py = Path(__file__).with_name("merge.py")
    skip = {Path(p).as_posix() for p in args.skip}

    sample_dirs = sorted(root.glob("**/Shot_Videos/samples_separate"), key=lambda p: p.as_posix())
    if not sample_dirs:
        raise FileNotFoundError(f"No samples_separate dirs under {root}")

    for sample_dir in sample_dirs:
        result_dir = sample_dir.parent.parent
        result_key = result_dir.as_posix()
        if result_key in skip:
            print(f"SKIP {result_key}", flush=True)
            continue

        print(f"START {result_key}", flush=True)
        subprocess.run(
            [sys.executable, str(merge_py), "--result_dir", str(result_dir), "--overwrite"],
            check=True,
        )
        print(f"END {result_key}", flush=True)


if __name__ == "__main__":
    main()

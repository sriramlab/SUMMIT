"""Compare SUMMIT result tables from two runs: text columns exactly, numbers to a relative tolerance.

Usage: python compare_results.py LEFT_DIR RIGHT_DIR --files GLOB [--files GLOB ...] [--rtol 1e-9]
Numbers are compared as |a - b| <= rtol * max(|a|, |b|, scale), where scale is the column's largest magnitude,
so that values near zero are judged against the size of their column.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--files", action="append", required=True)
    parser.add_argument("--rtol", type=float, default=1e-9)
    args = parser.parse_args()
    names = sorted({path.name for pattern in args.files for path in args.left.glob(pattern)})
    if not names:
        print(f"no files match {args.files} in {args.left}")
        return 1
    failed = False
    for name in names:
        other = args.right / name
        if not other.exists():
            print(f"{name}: missing in {args.right}")
            failed = True
            continue
        left = pd.read_csv(args.left / name, sep=r"\s+")
        right = pd.read_csv(other, sep=r"\s+")
        if list(left.columns) != list(right.columns) or left.shape != right.shape:
            print(f"{name}: columns or shape differ {left.shape} {right.shape}")
            failed = True
            continue
        worst = 0.0
        for column in left.columns:
            a, b = left[column], right[column]
            if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
                x, y = a.to_numpy(np.float64), b.to_numpy(np.float64)
                if not np.array_equal(np.isnan(x), np.isnan(y)):
                    print(f"{name}:{column}: missing values differ")
                    failed = True
                    continue
                keep = ~np.isnan(x)
                scale = max(float(np.max(np.abs(x[keep]), initial=0.0)), 1e-300)
                error = np.abs(x[keep] - y[keep]) / np.maximum(np.maximum(np.abs(x[keep]), np.abs(y[keep])), scale * 1e-6)
                worst = max(worst, float(np.max(error, initial=0.0)))
            elif not a.astype(str).equals(b.astype(str)):
                print(f"{name}:{column}: text differs")
                failed = True
        status = "ok" if worst <= args.rtol else "FAIL"
        failed |= worst > args.rtol
        print(f"{name}: max relative difference {worst:.3g} ({status}, rtol {args.rtol:g})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

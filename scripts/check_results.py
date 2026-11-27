"""Compare result tables in the working tree with the committed ones (git HEAD), within a tolerance.

CI regenerates the tables that need no long calculation (the error ranges and the table steps of the pair, benchmark
and closed-loop calculations, which read the stored CHGNet and GPAW energies) and runs this script, so a change of
code that moves a published number fails the job. Numeric columns must agree within --atol (default 1e-9; another
platform's last-bit rounding stays far below it), every other column exactly. Distances to the training data are the
exception: the nearest-neighbour search sums squared differences of 238 standardized features in an order that depends
on the platform's linear algebra, which moves them by up to a few 1e-8 (seen between Windows desktop and the CI
runners), so they are compared within DIST_ATOL = 1e-6, the tolerance of the page's own distance test; the light they
give (red/green) must still match exactly. summary.json files are not compared: they carry the commit and the time
of the run.

Usage: python scripts/check_results.py [--atol A] [files ...]   (default: the files listed below)
"""

import argparse
import io
import subprocess
import sys

import _path  # noqa: F401
import numpy as np
import pandas as pd

from intercalation_voltage import paths

FILES = [
    "results/uncertainty/uncertainty.csv",
    "results/pairs_chgnet/pairs_chgnet.csv",
    "results/pairs_chgnet/pairs_chgnet_fmax0.05.csv",
    "results/benchmark/benchmark_calc.csv",
    "results/benchmark/benchmark_summary.csv",
    "results/benchmark/benchmark_supplement.csv",
    "results/benchmark/pairs_exp.csv",
    "results/closed_loop/closed_loop.csv",
    "results/chgnet_repeats/structures.csv",
    "results/chgnet_repeats/pairs.csv",
    *sorted(f"results/figure_data/{p.name}" for p in (paths.RESULTS / "figure_data").glob("*.csv")),
]
DIST_COLUMNS = {"dist", "distance", "distance_low", "distance_high"}  # distance to the Li training data
DIST_ATOL = 1e-6


def committed(path):
    out = subprocess.run(["git", "-C", str(paths.ROOT), "show", f"HEAD:{path}"], capture_output=True, text=True)
    if out.returncode:
        return None
    return pd.read_csv(io.StringIO(out.stdout))


def compare(path, atol):
    """List of differences between the working-tree file and HEAD (empty = same)."""
    old, new = committed(path), pd.read_csv(paths.ROOT / path)
    if old is None:
        return [f"{path}: not in HEAD"]
    if list(old.columns) != list(new.columns) or len(old) != len(new):
        return [f"{path}: columns or row count changed"]
    bad = []
    for c in old.columns:
        a, b = old[c], new[c]
        if a.isna().ne(b.isna()).any():
            bad.append(f"{path}:{c}: missing values differ")
        elif a.dtype.kind in "fi" and b.dtype.kind in "fi":
            tol = max(atol, DIST_ATOL) if c in DIST_COLUMNS else atol
            d = np.abs(a.astype(float) - b.astype(float)).max()
            if d > tol:
                bad.append(f"{path}:{c}: max |diff| {d:.3g} > {tol:g}")
        elif not (a.astype(str) == b.astype(str)).all():
            bad.append(f"{path}:{c}: values differ")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*", default=FILES)
    ap.add_argument("--atol", type=float, default=1e-9)
    a = ap.parse_args()
    bad = [m for f in a.files for m in compare(f, a.atol)]
    for f in a.files:
        print(f"{'DIFF' if any(m.startswith(f) for m in bad) else 'same'}  {f}")
    for m in bad:
        print("  " + m)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

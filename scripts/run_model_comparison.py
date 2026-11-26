"""Model comparison: five models, three tests, four 90 % intervals (about 15 min on 16 threads; resumable from the
checkpoints in results/model_comparison/checkpoints/).

Usage: python scripts/run_model_comparison.py [--force]   -> results/model_comparison/*.csv and summary.json
"""

import argparse

import _path  # noqa: F401

from intercalation_voltage import model_comparison

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="recompute every fit, ignoring the checkpoints")
    model_comparison.run(force=ap.parse_args().force)

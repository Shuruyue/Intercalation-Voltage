"""Error ranges of the headline numbers (a few seconds; no model is refitted).

Usage: python scripts/run_uncertainty.py      -> results/uncertainty/uncertainty.csv, results/uncertainty/summary.json
"""

import _path  # noqa: F401

from intercalation_voltage import uncertainty

if __name__ == "__main__":
    uncertainty.run()

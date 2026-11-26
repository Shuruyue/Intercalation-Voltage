"""Na-fraction curve: Na data added to the Li training set, at random or farthest first (about 10 min on 6 cores).

Usage: python scripts/run_na_fraction.py   -> results/na_fraction/na_fraction.csv, na_fraction_summary.csv, summary.json
"""

import _path  # noqa: F401

from intercalation_voltage import na_fraction

if __name__ == "__main__":
    na_fraction.run()

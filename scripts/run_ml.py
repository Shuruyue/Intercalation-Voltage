"""All machine-learning experiments, the distance check and the screening (about 25 min on one core: about 85
boosted-tree fits).

Usage: python scripts/run_ml.py [--time]
       -> results/learning.json, distance.json, screening.json, li_na_pairs.csv (+ .npz)

The model's speed (a wall-clock time per reaction) is measured once and kept on later runs, since no rerun reproduces
a wall-clock time; --time measures it again (on an idle machine: other jobs running made it 10.8 ms instead of 2.3).
"""

import argparse

import _path  # noqa: F401

from intercalation_voltage import distance, learning, screening

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--time", action="store_true", help="measure the model's speed again instead of keeping it")
    a = ap.parse_args()
    learning.run(time_speed=a.time)
    distance.run()
    screening.run()

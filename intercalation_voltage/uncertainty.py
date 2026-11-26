"""Error ranges of the headline numbers: per-fold MAE of the two Li cross-validations and bootstrap 95 % intervals.

Quantities: li_group_mae (5-fold GroupKFold by host), li_random_mae (random 5-fold), li_to_na_mae (Li model on every Na
reaction), pair_gap_dft and pair_gap_model (mean Na - Li over the 127 matched hosts, DFT labels and model).
Bootstrap: 2,000 resamples, percentiles 2.5 and 97.5. The grouped Li test resamples whole host systems (resampling
rows would ignore that reactions on one host are correlated and give too narrow an interval); the others resample
rows, as the work order asks. The Na quantities are given resampled by host as well, as extra rows.

Inputs: data/features.npz, results/learning_arrays.npz, results/li_na_pairs.csv (no model is refitted).
Output: results/uncertainty/uncertainty.csv, results/uncertainty/summary.json.
"""

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold

from . import data as dt
from . import learning as ln
from . import paths, provenance

OUT = paths.RESULTS / "uncertainty"
N_BOOT, SEED, LEVEL = 2000, 0, 95


def boot_rows(values, stat, rng):
    n = len(values)
    return np.array([stat(values[rng.integers(0, n, n)]) for _ in range(N_BOOT)])


def boot_hosts(values, groups, stat, rng):
    """Resample host systems with replacement; every reaction of a drawn host enters (as often as it is drawn)."""
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == k)[0] for k in range(len(uniq))]
    out = np.empty(N_BOOT)
    for b in range(N_BOOT):
        idx = np.concatenate([members[k] for k in rng.integers(0, len(uniq), len(uniq))])
        out[b] = stat(values[idx])
    return out


def ci(samples):
    lo, hi = np.percentile(samples, [(100 - LEVEL) / 2, 100 - (100 - LEVEL) / 2])
    return float(lo), float(hi)


def fold_maes(y, p, folds):
    return np.array([np.mean(np.abs(p[te] - y[te])) for _, te in folds])


def run(verbose=True):
    d = dt.load()
    A = np.load(paths.result("learning_arrays.npz"))
    clean = dt.load_clean()
    li, na = d["ion"] == "Li", d["ion"] == "Na"
    yl, gl, gn = d["y"][li], d["group"][li], d["group"][na]
    abs_group = np.abs(A["cv_pred_group"] - yl)
    abs_random = np.abs(A["cv_pred_random"] - yl)
    abs_na = np.abs(A["p_na"] - A["y_na"])
    P = pd.read_csv(ln.LI_NA_PAIRS_CSV)
    gap_dft = (P.v_na - P.v_li).values
    gap_model = (P.pred_na - P.v_li).values
    na_host = dict(
        zip(
            zip(clean.formula_charge, clean.formula_discharge, clean.working_ion, strict=True), clean.group, strict=True
        )
    )
    g_pairs = np.array([na_host[(c, f, "Na")] for c, f in zip(P.na_charged, P.na, strict=True)])
    folds_group = list(GroupKFold(n_splits=5).split(yl, yl, gl))
    folds_random = list(KFold(n_splits=5, shuffle=True, random_state=ln.SEED).split(yl))

    rows = []

    def add(quantity, values, resample, groups=None, folds=None, y=None, p=None):
        rng = np.random.default_rng(SEED)
        s = boot_hosts(values, groups, np.mean, rng) if resample == "by_host" else boot_rows(values, np.mean, rng)
        lo, hi = ci(s)
        fm = fold_maes(y, p, folds) if folds is not None else None
        rows.append(
            {
                "quantity": quantity,
                "value_V": float(np.mean(values)),
                "ci_low_V": lo,
                "ci_high_V": hi,
                "fold_mean_V": float(fm.mean()) if fm is not None else None,
                "fold_sd_V": float(fm.std(ddof=1)) if fm is not None else None,
                "resample": resample,
                "n": int(len(values)),
                "n_hosts": int(len(set(groups))) if groups is not None else None,
                "boot_sd_V": float(s.std(ddof=1)),
                "folds_V": " ".join(f"{v:.6f}" for v in fm) if fm is not None else "",
            }
        )

    add("li_group_mae", abs_group, "by_host", gl, folds_group, yl, A["cv_pred_group"])
    add("li_random_mae", abs_random, "by_row", None, folds_random, yl, A["cv_pred_random"])
    add("li_to_na_mae", abs_na, "by_row")
    add("pair_gap_dft", gap_dft, "by_row")
    add("pair_gap_model", gap_model, "by_row")
    # extra: the Na quantities resampled by host system (reactions on one host are correlated there too)
    add("li_to_na_mae", abs_na, "by_host", gn)
    add("pair_gap_dft", gap_dft, "by_host", g_pairs)
    add("pair_gap_model", gap_model, "by_host", g_pairs)
    # the pair gap difference model - DFT, paired (same resample for both)
    add("pair_gap_model_minus_dft", gap_model - gap_dft, "by_row")

    T = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    T.to_csv(OUT / "uncertainty.csv", index=False, lineterminator="\n")
    L = json.loads(ln.LEARNING_JSON.read_text(encoding="utf-8"))
    ref = {
        "li_group_mae": L["li_cv"]["group_mae"],
        "li_random_mae": L["li_cv"]["random_mae"],
        "li_to_na_mae": L["li_to_na"]["mae"],
        "pair_gap_dft": L["pairs"]["data_mean_vna_minus_vli"],
        "pair_gap_model": L["pairs"]["pred_na_minus_data_li"],
    }
    checks = []
    for r in rows:
        if r["quantity"] in ref:
            checks.append(
                {
                    "quantity": r["quantity"],
                    "resample": r["resample"],
                    "value_matches_stored": bool(abs(r["value_V"] - ref[r["quantity"]]) <= 0.002),
                    "interval_contains_value": bool(r["ci_low_V"] <= r["value_V"] <= r["ci_high_V"]),
                }
            )
    summary = {
        "what": "error ranges of the headline numbers (bootstrap 95 % intervals, per-fold MAE)",
        "n_boot": N_BOOT,
        "seed": SEED,
        "percentiles": [2.5, 97.5],
        "fold_sd": "sample standard deviation (ddof = 1) of the 5 fold MAEs",
        "checks": checks,
        "all_ok": all(c["value_matches_stored"] and c["interval_contains_value"] for c in checks),
        "versions": provenance.versions(),
        "commit": provenance.commit(),
        "finished_utc": provenance.now(),
    }
    with open(OUT / "summary.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=1)
    if verbose:
        pd.set_option("display.width", 200)
        print(T.drop(columns=["folds_V"]).to_string())
        print("all checks:", summary["all_ok"])
    return T

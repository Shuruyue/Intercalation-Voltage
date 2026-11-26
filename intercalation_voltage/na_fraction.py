"""How much Na data does the model need, and does adding the Na hosts farthest from the Li data first help more than
adding them at random?

Outer loop: the 327 Na reactions in 5-fold GroupKFold by host system; each fold's Na reactions are the test. Inner:
the other Na host systems are the pool; a share frac = 0, 0.05, 0.10, 0.25, 0.50 of them is added, whole hosts at a
time, either at random (seeds 0-4) or farthest first (hosts ranked by the mean distance to the Li data, d_na of the
distance check, largest first; one run, seed -1). Training set: every Li reaction plus the added Na reactions; model
learning.model() (boosted trees, seed 0). frac = 0 is the Li-only model and is fitted once per fold; strategy "all"
(frac = 1) adds every Na host of the pool, once per fold.

The same out-of-fold predictions answer a second question. A force field that sees the structure (CHGNet) gets the
Na - Li shift of the 127 matched hosts about right where the composition model trained on Li overshoots it; CHGNet has
also seen Na compounds in training, so that comparison alone cannot say whether the model lacks structure or lacks Na
data. The control: the same composition model and features with Na data added (strategy "all"), scored on the same
pairs with predictions for Na hosts outside its training folds. Its pair shift, and a paired bootstrap of its
difference from the DFT shift (2,000 resamples of the pairs, seed 0), are in summary.json under na_data_control.

Outputs in results/na_fraction/: na_fraction.csv (one row per strategy, frac, seed, outer fold),
na_fraction_summary.csv (for each strategy and frac: the MAE over the five folds pooled, mean and standard deviation
over seeds, and the mean Na - Li shift of the matched hosts), na_oof.csv (every Na reaction: the out-of-fold prediction
of the Li-only model and of the model with every other Na host added), summary.json.
"""

import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold

from . import data as dt
from . import learning as ln
from . import paths, provenance
from . import uncertainty as un

OUT = paths.RESULTS / "na_fraction"
FRACS = (0.0, 0.05, 0.10, 0.25, 0.50)
SEEDS = (0, 1, 2, 3, 4)


def plan(group_na, d_na, folds):
    """Every (strategy, frac, seed, fold, Na rows to add) to fit; frac 0 once per fold."""
    jobs = []
    for k, (pool_idx, _) in enumerate(folds):
        hosts = np.array(sorted(set(group_na[pool_idx])))
        mean_d = np.array([d_na[pool_idx][group_na[pool_idx] == h].mean() for h in hosts])
        far_order = hosts[np.argsort(-mean_d, kind="stable")]
        jobs.append(("none", 0.0, -1, k, np.array([], dtype=int)))
        for frac in FRACS[1:]:
            n = int(round(frac * len(hosts)))
            for seed in SEEDS:
                chosen = set(np.random.default_rng(seed).permutation(hosts)[:n])
                jobs.append(("random", frac, seed, k, pool_idx[np.isin(group_na[pool_idx], list(chosen))]))
            chosen = set(far_order[:n])
            jobs.append(("farthest", frac, -1, k, pool_idx[np.isin(group_na[pool_idx], list(chosen))]))
        jobs.append(("all", 1.0, -1, k, pool_idx))
    return jobs


def pair_positions(clean, pairs, na):
    """Position, among the Na reactions, of the Na reaction of each matched pair (order of li_na_pairs.csv)."""
    cols = zip(clean.formula_charge, clean.formula_discharge, clean.working_ion, strict=True)
    row_of = {(c, f): i for i, (c, f, ion) in enumerate(cols) if ion == "Na"}
    pos = {r: k for k, r in enumerate(np.where(na)[0])}
    return np.array([pos[row_of[(c, f)]] for c, f in zip(pairs.na_charged, pairs.na, strict=True)])


def fit_one(Xl, yl, Xn, yn, add, test):
    X = np.vstack([Xl, Xn[add]])
    y = np.concatenate([yl, yn[add]])
    p = ln.model().fit(X, y).predict(Xn[test])
    return p


def run(n_jobs=6, verbose=True):
    t0 = time.time()
    d = dt.load()
    li, na = d["ion"] == "Li", d["ion"] == "Na"
    Xl, yl, Xn, yn, gn = d["X"][li], d["y"][li], d["X"][na], d["y"][na], d["group"][na]
    d_na = np.load(paths.result("distance_arrays.npz"))["d_na"]
    folds = list(GroupKFold(n_splits=5).split(Xn, yn, gn))
    jobs = plan(gn, d_na, folds)
    preds = Parallel(n_jobs=n_jobs)(delayed(fit_one)(Xl, yl, Xn, yn, add, folds[k][1]) for _, _, _, k, add in jobs)

    rows, pooled, full = [], {}, {}
    base = {}
    for (strategy, frac, seed, k, add), p in zip(jobs, preds, strict=True):
        test = folds[k][1]
        if strategy == "none":
            base[k] = (p, add)
            continue
        rows.append((strategy, frac, seed, k, add, p))
    for strategy, seeds in (("random", SEEDS), ("farthest", (-1,))):  # frac 0 belongs to both strategies
        for seed in seeds:
            for k in range(len(folds)):
                rows.append((strategy, 0.0, seed, k, base[k][1], base[k][0]))
    table = []
    for strategy, frac, seed, k, add, p in rows:
        test = folds[k][1]
        err = p - yn[test]
        table.append(
            {
                "strategy": strategy,
                "frac": frac,
                "seed": seed,
                "outer_fold": k,
                "n_na_hosts_train": int(len(set(gn[add]))),
                "n_na_train": int(len(add)),
                "n_na_test": int(len(test)),
                "mae_V": float(np.mean(np.abs(err))),
                "bias_V": float(err.mean()),
            }
        )
        pooled.setdefault((strategy, frac, seed), []).append(err)
        full.setdefault((strategy, frac, seed), np.full(len(yn), np.nan))[test] = p
    T = pd.DataFrame(table).sort_values(["strategy", "frac", "seed", "outer_fold"], kind="stable")
    OUT.mkdir(parents=True, exist_ok=True)
    T.to_csv(OUT / "na_fraction.csv", index=False, lineterminator="\n")

    clean = dt.load_clean()
    P = pd.read_csv(ln.LI_NA_PAIRS_CSV)
    ppos = pair_positions(clean, P, na)
    summ = []
    for strategy, frac in sorted({(s, f) for s, f, _ in pooled}):
        seeds = sorted({s for st, f, s in pooled if st == strategy and f == frac})
        maes = [float(np.mean(np.abs(np.concatenate(pooled[(strategy, frac, s)])))) for s in seeds]
        gaps = [float(np.mean(full[(strategy, frac, s)][ppos] - P.v_li.values)) for s in seeds]
        sub = T[(T.strategy == strategy) & (T.frac == frac)]
        summ.append(
            {
                "strategy": strategy,
                "frac": frac,
                "n_runs": len(maes),
                "mae_mean_V": float(np.mean(maes)),
                "mae_sd_V": float(np.std(maes, ddof=1)) if len(maes) > 1 else 0.0,
                "n_na_train_mean": float(sub.groupby("seed").n_na_train.sum().mean() / len(folds)),
                "pair_gap_mean_V": float(np.mean(gaps)),
                "pair_gap_sd_V": float(np.std(gaps, ddof=1)) if len(gaps) > 1 else 0.0,
            }
        )
    S = pd.DataFrame(summ)
    S.to_csv(OUT / "na_fraction_summary.csv", index=False, lineterminator="\n")

    p0, pall = full[("farthest", 0.0, -1)], full[("all", 1.0, -1)]
    pd.DataFrame(
        {
            "row": np.where(na)[0],
            "group": gn,
            "y_V": yn,
            "pred_li_only_V": p0,
            "pred_li_plus_other_na_hosts_V": pall,
        }
    ).to_csv(OUT / "na_oof.csv", index=False, lineterminator="\n")
    gap_dft = (P.v_na - P.v_li).values
    gap_li, gap_all = p0[ppos] - P.v_li.values, pall[ppos] - P.v_li.values
    lo, hi = un.ci(un.boot_rows(gap_all - gap_dft, np.mean, np.random.default_rng(un.SEED)))
    control = {
        "question": "does the composition model overshoot the Na - Li shift for lack of structure or of Na data?",
        "n_pairs": int(len(P)),
        "gap_dft_V": float(gap_dft.mean()),
        "gap_li_only_V": float(gap_li.mean()),
        "gap_li_plus_other_na_hosts_V": float(gap_all.mean()),
        "excess_li_only_V": float((gap_li - gap_dft).mean()),
        "excess_li_plus_na_V": float((gap_all - gap_dft).mean()),
        "excess_li_plus_na_ci95_V": [lo, hi],
        "share_of_excess_removed": float(1 - (gap_all - gap_dft).mean() / (gap_li - gap_dft).mean()),
        "na_mae_li_only_V": float(np.mean(np.abs(p0 - yn))),
        "na_mae_li_plus_other_na_hosts_V": float(np.mean(np.abs(pall - yn))),
        "note": "predictions for Na hosts outside the training folds (GroupKFold(5) by Na host); the Li partner of "
        "each pair is in the training data of both models",
    }

    L = json.loads(ln.LEARNING_JSON.read_text(encoding="utf-8"))
    mae0 = S[(S.frac == 0.0)].mae_mean_V.unique()
    checks = {
        "frac0_equals_li_to_na_mae": {
            "now": [float(v) for v in mae0],
            "stored": L["li_to_na"]["mae"],
            "ok": bool(np.all(np.abs(mae0 - L["li_to_na"]["mae"]) <= 0.002)),
        },
        "no_missing_values": bool(T.notna().all().all() and S.notna().all().all()),
        "frac0_pair_gap_equals_learning": {
            "now": control["gap_li_only_V"],
            "stored": L["pairs"]["pred_na_minus_data_li"],
            "ok": bool(abs(control["gap_li_only_V"] - L["pairs"]["pred_na_minus_data_li"]) <= 1e-9),
        },
    }
    summary = {
        "what": "Na-fraction curve: Na data added to the Li training set, at random or farthest first",
        "fracs": FRACS,
        "seeds_random": SEEDS,
        "outer": "GroupKFold(5) by host over the 327 Na reactions",
        "n_pool_hosts_per_fold": [int(len(set(gn[f[0]]))) for f in folds],
        "mae_sd_note": "standard deviation over the 5 random seeds (ddof 1); 0 for farthest and all, single runs",
        "na_data_control": control,
        "checks": checks,
        "versions": provenance.versions(),
        "commit": provenance.commit(),
        "finished_utc": provenance.now(),
        "seconds": time.time() - t0,
    }
    with open(OUT / "summary.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=1)
    if verbose:
        print(S.to_string())
        print(json.dumps({"na_data_control": control, "checks": checks}, indent=1))
    return S

"""Recompute the published headline numbers in memory and compare them with the stored results (nothing is written to
results/). Run it before any extension, so that a different environment shows up before new numbers are built on it.

Checks: Li group and random 5-fold MAE, the Li -> Na MAE and bias, the 127 matched pairs, the distance threshold and
the share of Na reactions flagged, and the CHGNet voltages of LiCoO2 and NaCoO2 (cell relaxed, CPU, as stored).

Usage: python scripts/check_baseline.py [--skip-chgnet] [--json <report.json>]
"""

import argparse
import json
import platform
import time

import _path  # noqa: F401
import numpy as np
from sklearn.model_selection import KFold

from intercalation_voltage import data as dt
from intercalation_voltage import distance as ds
from intercalation_voltage import learning as ln
from intercalation_voltage import paths

# (label, stored value getter, tolerance; 0 = must be identical to the last printed digit)
TOL = {
    "li_group_mae": 0.002,
    "li_random_mae": 0.002,
    "li_to_na_mae": 0.002,
    "li_to_na_bias": 0.002,
    "pairs_dft_gap": 0.0,
    "pairs_model_gap": 0.002,
    "distance_threshold": 0.01,
    "frac_na_flagged": 0.005,
    "chgnet_V_Li": 0.01,
    "chgnet_V_Na": 0.01,
}


def versions():
    import importlib.metadata as md

    out = {"python": platform.python_version()}
    for name, dist in [
        ("numpy", "numpy"),
        ("scikit-learn", "scikit-learn"),
        ("pymatgen", "pymatgen"),
        ("chgnet", "chgnet"),
        ("torch", "torch"),
        ("gpaw", "gpaw"),
    ]:
        try:
            out[name] = md.version(dist)
        except md.PackageNotFoundError:
            out[name] = None
    return out


def stored():
    L = json.loads(paths.result("learning.json").read_text(encoding="utf-8"))
    D = json.loads(paths.result("distance.json").read_text(encoding="utf-8"))
    C = json.loads((paths.CALC / "chgnet" / "chgnet_voltage.json").read_text(encoding="utf-8"))
    return {
        "li_group_mae": L["li_cv"]["group_mae"],
        "li_random_mae": L["li_cv"]["random_mae"],
        "li_to_na_mae": L["li_to_na"]["mae"],
        "li_to_na_bias": L["li_to_na"]["bias"],
        "pairs_dft_gap": L["pairs"]["data_mean_vna_minus_vli"],
        "pairs_model_gap": L["pairs"]["pred_na_minus_data_li"],
        "distance_threshold": D["threshold"],
        "frac_na_flagged": D["frac_na_flagged"],
        "chgnet_V_Li": C["cell_relaxed"]["V_Li"],
        "chgnet_V_Na": C["cell_relaxed"]["V_Na"],
    }


def recompute_ml():
    d, clean = dt.load(), dt.load_clean()
    X, y, ion, group = d["X"], d["y"], d["ion"], d["group"]
    li, na = ion == "Li", ion == "Na"
    Xl, yl, gl = X[li], y[li], group[li]
    cv_group, _ = ln.group_cv(Xl, yl, gl)
    cv_random = np.zeros_like(yl)
    for tr, te in KFold(n_splits=5, shuffle=True, random_state=ln.SEED).split(Xl):
        cv_random[te] = ln.model().fit(Xl[tr], yl[tr]).predict(Xl[te])
    m_li = ln.model().fit(Xl, yl)
    p_na = m_li.predict(X[na])
    P = ln.matched_pairs(clean, m_li.predict(X), cv_group)
    keep, sc, nn = ds.fit_reference(Xl)
    cv_dist = ds.cv_distances(Xl, yl, gl)
    thr = float(np.percentile(cv_dist, ds.PERCENTILE))
    d_na = nn.kneighbors(sc.transform(X[na][:, keep]))[0].mean(axis=1)
    return {
        "li_group_mae": ln.mae(yl, cv_group),
        "li_random_mae": ln.mae(yl, cv_random),
        "li_to_na_mae": ln.mae(y[na], p_na),
        "li_to_na_bias": float((p_na - y[na]).mean()),
        "pairs_dft_gap": float((P.v_na - P.v_li).mean()),
        "pairs_model_gap": float((P.pred_na - P.v_li).mean()),
        "n_pairs": int(len(P)),
        "distance_threshold": thr,
        "frac_na_flagged": float((d_na > thr).mean()),
    }


def recompute_chgnet():
    import sys

    sys.path.insert(0, str(paths.CALC / "chgnet"))
    import chgnet_voltage as cv
    import torch
    from chgnet.model import CHGNet, StructOptimizer

    from intercalation_voltage import structures as S

    torch.set_num_threads(4)
    model = CHGNet.load(verbose=False)
    opt = StructOptimizer(model=model, use_device="cpu")
    E = {n: cv.relax(opt, S.BUILDERS[n](), True) for n in cv.NAMES}
    V = cv.voltages(E)
    return {"chgnet_V_Li": V["V_Li"], "chgnet_V_Na": V["V_Na"], "chgnet_model": model.version}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-chgnet", action="store_true")
    ap.add_argument("--json")
    a = ap.parse_args()
    t0 = time.time()
    now = recompute_ml()
    if not a.skip_chgnet:
        now.update(recompute_chgnet())
    ref = stored()
    rows, ok_all = [], True
    for k, tol in TOL.items():
        if k not in now:
            continue
        diff = now[k] - ref[k]
        ok = abs(diff) <= tol if tol > 0 else now[k] == ref[k]
        ok_all &= ok
        rows.append({"quantity": k, "stored": ref[k], "now": now[k], "diff": diff, "tol": tol, "ok": bool(ok)})
        print(f"{k:20s} stored {ref[k]: .6f}  now {now[k]: .6f}  diff {diff: .2e}  {'OK' if ok else 'FAIL'}")
    report = {
        "all_ok": bool(ok_all),
        "rows": rows,
        "n_pairs": now["n_pairs"],
        "versions": versions(),
        "chgnet_model": now.get("chgnet_model"),
        "seconds": time.time() - t0,
    }
    print("ALL OK" if ok_all else "SOME CHECKS FAILED", f"({report['seconds']:.0f} s)")
    if a.json:
        with open(a.json, "w", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()

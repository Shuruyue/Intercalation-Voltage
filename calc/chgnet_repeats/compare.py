"""CHGNet run to run: the stored relaxations (fmax 0.02) against repeats with the same code, settings and structures.

CHGNet on a GPU is not bit-for-bit reproducible (the order of floating-point sums varies), and a relaxation that starts
on a flat energy surface can end in another local minimum. Each repeat ran the relax steps of calc/pairs_chgnet,
calc/benchmark and calc/closed_loop at commit fe7a3ba, in a copy of the repository whose energies files had been
removed; calc/chgnet_repeats/rep<k>/ holds the energies files they wrote.

Compared: the total energy of every structure (spread over the runs, and how far the stored one lies above the lowest
found), the Na - Li shift of every matched host, the summary numbers of the pairs, and the voltages of the benchmark
and the closed loop. "lowest" takes, for each structure, the lowest converged energy of all runs: the better estimate
of the minimum, against which the stored results are checked.

    python calc/chgnet_repeats/compare.py   -> results/chgnet_repeats/structures.csv, pairs.csv, summary.json
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "calc" / "pairs_chgnet"))
sys.path.insert(0, str(ROOT / "calc" / "closed_loop"))

import numpy as np  # noqa: E402
import pairs_chgnet as pc  # noqa: E402
import pandas as pd  # noqa: E402
from pymatgen.core import Structure  # noqa: E402

from intercalation_voltage import chgnet_relax as cr  # noqa: E402
from intercalation_voltage import provenance  # noqa: E402

OUT = ROOT / "results" / "chgnet_repeats"
SETS = ("pairs_chgnet", "benchmark", "closed_loop")
SPREAD_MEV = (1.0, 10.0)  # thresholds reported for the spread of a structure's energy and of a shift (meV, mV)


def load_runs():
    runs = {"stored": {s: json.loads((ROOT / "calc" / s / "energies.json").read_text(encoding="utf-8")) for s in SETS}}
    for d in sorted(p for p in HERE.iterdir() if p.is_dir() and p.name.startswith("rep")):
        runs[d.name] = {s: json.loads((d / f"{s}.json").read_text(encoding="utf-8")) for s in SETS}
    for name, r in runs.items():
        for s in SETS:
            assert r[s]["settings"] == runs["stored"][s]["settings"], (name, s)
    return {n: {s: r[s]["records"] for s in SETS} for n, r in runs.items()}


def structure_table(R):
    rows = []
    names = list(R)
    for s in SETS:
        for k, rec in R["stored"][s].items():
            e = {n: R[n][s].get(k, {}).get("E_total_eV") for n in names}
            if any(v is None for v in e.values()):
                continue
            lo = min(e.values())
            rows.append(
                {
                    "set": s,
                    "key": k,
                    "formula": rec["formula"],
                    "n_atoms": rec["n_atoms"],
                    **{f"E_{n}_eV": e[n] for n in names},
                    "spread_meV": 1000 * (max(e.values()) - lo),
                    "stored_above_lowest_meV": 1000 * (e["stored"] - lo),
                    "converged_in_every_run": all(R[n][s][k].get("converged") for n in names),
                }
            )
    return pd.DataFrame(rows)


def lowest(R, s):
    out = {}
    for k in R["stored"][s]:
        cands = [R[n][s][k] for n in R if k in R[n][s] and R[n][s][k].get("converged") and "E_total_eV" in R[n][s][k]]
        out[k] = min(cands, key=lambda r: r["E_total_eV"]) if cands else R["stored"][s][k]
    return out


def pair_shifts(recs):
    M = json.loads((ROOT / "calc" / "pairs_chgnet" / "manifest.json").read_text(encoding="utf-8"))
    e_ion = {"Li": recs["Li-bcc"]["E_per_atom_eV"], "Na": recs["Na-bcc"]["E_per_atom_eV"]}
    out = []
    for it in M["pairs"]:
        ids = {f"{a}_{b}": it[f"{a}_{b}_id"] for a in ("na", "li") for b in ("charged", "discharged")}
        rec = {k: recs.get(v) for k, v in ids.items()}
        ok = all(r is not None and r.get("converged") for r in rec.values())
        out.append(pc.side_voltage(rec, ids, e_ion, "na") - pc.side_voltage(rec, ids, e_ion, "li") if ok else np.nan)
    return np.array(out)


def benchmark_voltages(recs, metals):
    M = json.loads((ROOT / "calc" / "benchmark" / "manifest.json").read_text(encoding="utf-8"))
    sup = ROOT / "calc" / "benchmark" / "manifest_supplement.json"
    rows = M["rows"] + (json.loads(sup.read_text(encoding="utf-8"))["rows"] if sup.exists() else [])
    e_ion = {"Li": metals["Li-bcc"]["E_per_atom_eV"], "Na": metals["Na-bcc"]["E_per_atom_eV"]}
    out = {}
    for r in rows:
        d, c = r["mp_discharge"], r["mp_charge"]
        if not (d and c and d in recs and c in recs and recs[d].get("converged") and recs[c].get("converged")):
            continue
        sd, sc = (
            Structure.from_dict(json.loads((ROOT / "calc/benchmark/structures" / f"{m}.json").read_text()))
            for m in (d, c)
        )
        ion = "Li" if r["id"].startswith("L") else "Na"
        tag = r["id"] + ("s" if r in rows[len(M["rows"]) :] else "")
        out[tag] = cr.insertion_voltage(
            recs[d]["E_total_eV"], sd.composition, recs[c]["E_total_eV"], sc.composition, e_ion[ion], ion
        )
    return out


def closed_voltages(recs):
    import closed_loop as cl

    structs, keys = cl.na_structures()
    comps = {k: v[0].composition for k, v in structs.items()}
    return {
        cid: cr.insertion_voltage(
            recs[dk]["E_total_eV"], comps[dk], recs[ck]["E_total_eV"], comps[ck], recs["Na-bcc"]["E_per_atom_eV"], "Na"
        )
        for cid, (dk, ck) in keys.items()
        if all(k in recs and recs[k].get("converged") for k in (dk, ck, "Na-bcc"))
    }


def run():
    R = load_runs()
    names = list(R)
    S = structure_table(R)
    OUT.mkdir(parents=True, exist_ok=True)
    S.to_csv(OUT / "structures.csv", index=False, lineterminator="\n")

    P = pd.read_csv(ROOT / "results" / "li_na_pairs.csv")
    gap_dft = (P.v_na - P.v_li).values
    shifts = {n: pair_shifts(R[n]["pairs_chgnet"]) for n in names}
    shifts["lowest"] = pair_shifts(lowest(R, "pairs_chgnet"))
    G = pd.DataFrame({f"shift_{n}_V": v for n, v in shifts.items()})
    G.insert(0, "pair", np.arange(len(P)))
    G.insert(1, "li_discharged", P.li.values)
    G.insert(2, "shift_database_V", gap_dft)
    runs_only = G[[f"shift_{n}_V" for n in names]]
    G["spread_mV"] = 1000 * (runs_only.max(axis=1) - runs_only.min(axis=1))
    G.to_csv(OUT / "pairs.csv", index=False, lineterminator="\n")

    common = np.all([~np.isnan(shifts[n]) for n in names], axis=0)  # pairs complete in every run

    def pair_stats(v, ok=None):
        ok = ~np.isnan(v) if ok is None else ok
        d, g = v[ok], gap_dft[ok]
        return {
            "n_complete": int(ok.sum()),
            "mean_shift_V": float(d.mean()),
            "mean_shift_database_V": float(g.mean()),
            "mae_vs_database_V": float(np.abs(d - g).mean()),
            "spearman": float(pd.Series(d).corr(pd.Series(g), method="spearman")),
        }

    metals = R["stored"]["pairs_chgnet"]
    bench = pd.DataFrame({n: benchmark_voltages(R[n]["benchmark"], metals) for n in names})
    closed = pd.DataFrame({n: closed_voltages(R[n]["closed_loop"]) for n in names})
    by_set = {}
    for s, g in S.groupby("set"):
        by_set[s] = {
            "n_structures": int(len(g)),
            "spread_median_meV": float(g.spread_meV.median()),
            **{f"n_spread_above_{t:g}_meV": int((g.spread_meV > t).sum()) for t in SPREAD_MEV},
            "n_stored_above_lowest_by_1_meV": int((g.stored_above_lowest_meV > 1).sum()),
            "max_stored_above_lowest_meV": float(g.stored_above_lowest_meV.max()),
        }
    gs = G.spread_mV.dropna()
    summary = {
        "what": "CHGNet run to run: stored relaxations against repeats with the same code, settings and structures",
        "runs": names,
        "settings": json.loads((ROOT / "calc" / "pairs_chgnet" / "energies.json").read_text(encoding="utf-8"))[
            "settings"
        ],
        "structures": by_set,
        "pair_shift_spread": {
            "n_pairs": int(len(gs)),
            "median_mV": float(gs.median()),
            **{f"n_above_{t:g}_mV": int((gs > t).sum()) for t in SPREAD_MEV},
            "max_mV": float(gs.max()),
            "max_pair": str(P.li.values[int(G.spread_mV.idxmax())]),
        },
        "pairs_by_run": {n: pair_stats(v) for n, v in shifts.items()},
        "n_pairs_complete_in_every_run": int(common.sum()),
        "pairs_by_run_common": {n: pair_stats(v, common) for n, v in shifts.items()},
        "mean_shift_range_over_runs_mV": float(
            1000 * np.ptp([pair_stats(shifts[n], common)["mean_shift_V"] for n in names])
        ),
        "benchmark_max_spread_mV": float(1000 * (bench.max(axis=1) - bench.min(axis=1)).max()),
        "closed_loop_max_spread_mV": float(1000 * (closed.max(axis=1) - closed.min(axis=1)).max()),
        "commit": provenance.commit(),
        "finished_utc": provenance.now(),
    }
    with open(OUT / "summary.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: summary[k] for k in ("structures", "pair_shift_spread", "pairs_by_run")}, indent=1))
    print("mean shift range over runs (mV):", round(summary["mean_shift_range_over_runs_mV"], 3))
    print(
        "benchmark / closed loop max spread (mV):",
        summary["benchmark_max_spread_mV"],
        summary["closed_loop_max_spread_mV"],
    )
    return summary


if __name__ == "__main__":
    run()

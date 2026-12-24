"""Closed loop. Does the model point to Na cathodes that hold up when they are computed, and do the red
light and the interval width say beforehand which ones will not?

    python calc/closed_loop/closed_loop.py pool     calc/closed_loop/candidate_pool.csv: every candidate with its
                                                    prediction, interval, distance, light and eligible stratum
    (mp env) calc/closed_loop/fetch_structures.py   4 per stratum with Materials Project structures, <= 50 atoms
    python calc/closed_loop/closed_loop.py select   results/closed_loop/candidates.csv and selected.csv (time-stamped,
                                                    written before any energy)
    python calc/closed_loop/closed_loop.py relax [--fmax F]   CHGNet relaxations (settings of calc/pairs_chgnet)
    (WSL)    bash calc/closed_loop/run_dft.sh <keys>   GPAW energies, calc/closed_loop/dft_closed_loop.py
    python calc/closed_loop/closed_loop.py table    results/closed_loop/closed_loop.csv and summary.json

Candidates: each Li reaction of the snapshot written with Na in place of Li (features.swap_ion, charged state too);
dropped when the Na data already has that reaction (same charged and discharged compositions), and duplicates kept
once. Prediction: the boosted trees trained on every Li reaction (the model of the web page). Interval: the method of
the model comparison whose Li coverage came closest to 90 % (results/model_comparison/summary.json), here the
Gaussian process, mean +- 1.645 sigma; its centre is the GP mean (pred_gp_V), not the trees' prediction. Distance and
light: distance.py with the stored threshold.

Strata (fixed before any calculation): green with width in the narrowest third of the green candidates
(green_narrow), green with width in the widest third (green_wide), red. In each, candidates in order of decreasing
predicted voltage; the first 4 whose Li electrode is in the Materials Project with both structures and a discharged
cell of at most 50 atoms are taken (fetch_structures.py; the limit and why it is 50 are described there).

Red against green: with 2 to 4 candidates per stratum no difference can be shown, so summary.json carries an exact
one-sided permutation test of "the model errs more on red than on green" (every split of the candidates into a red and
a green group of the observed sizes; p = the share of splits with a difference of mean absolute errors at least the
observed one), against CHGNet and against DFT. Two things limit any comparison of the strata: each takes the
candidates the model ranks highest (from 1,825 red but 30 green ones, so the red picks sit further out in the tail of
the predictions), and the Gaussian-process interval is several volts wide for red candidates, so that it covers the
reference says little.

DFT mode per candidate: relaxed (every structure relaxed, final energy within 10 meV of the lowest step),
relaxed_energy_rose (a relaxation ended more than 10 meV above its lowest step: the stress and the energy disagree or
the SCF changed solution, so the relaxed value is not to be trusted; v_dft_start_V and v_dft_lowest_V stay valid),
single_point.
"""

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from intercalation_voltage import provenance  # noqa: E402

POOL = HERE / "candidate_pool.csv"
MANIFEST = HERE / "manifest.json"
STRUCT_DIR = HERE / "structures"
OUT = ROOT / "results" / "closed_loop"
PER_STRATUM = 4
STRATA = ("green_narrow", "green_wide", "red")


def interval_method():
    s = json.loads((ROOT / "results" / "model_comparison" / "summary.json").read_text(encoding="utf-8"))
    m = s["interval_for_closed_loop"]["closest_to_nominal"]
    if m == "conformal":  # one width per fold: cannot rank by width, take the closest adaptive method
        m = s["interval_for_closed_loop"]["closest_adaptive"]
    return m, s["li_coverage"]


def cmd_pool():
    from intercalation_voltage import data as dt
    from intercalation_voltage import distance as ds
    from intercalation_voltage import features as ft
    from intercalation_voltage import learning as ln
    from intercalation_voltage import model_comparison as mc

    t0 = time.time()
    d, clean = dt.load(), dt.load_clean()
    X, y, ion = d["X"], d["y"], d["ion"]
    li = ion == "Li"
    Xl, yl = X[li], y[li]
    na_keys = {
        (ft.swap_ion(c, "Na", "Li"), ft.swap_ion(f, "Na", "Li"))
        for c, f in zip(
            clean.formula_charge[clean.working_ion == "Na"],
            clean.formula_discharge[clean.working_ion == "Na"],
            strict=True,
        )
    }
    rows, seen, n_in_na, n_dup = [], set(), 0, 0
    for i in np.where(li)[0]:
        fc, fd = clean.formula_charge[i], clean.formula_discharge[i]
        key = (ft.swap_ion(fc, "Li", "Li"), ft.swap_ion(fd, "Li", "Li"))
        if key in na_keys:
            n_in_na += 1
            continue
        nc, nd = ft.swap_ion(fc, "Li", "Na"), ft.swap_ion(fd, "Li", "Na")
        if (nc, nd) in seen:
            n_dup += 1
            continue
        seen.add((nc, nd))
        rows.append(
            {
                "id": int(i),
                "battery_id": clean.battery_id[i],
                "li_charge": fc,
                "li_discharge": fd,
                "formula_charge": nc,
                "na_discharge": nd,
                "v_li_dft_V": float(clean.average_voltage[i]),
            }
        )
    C = pd.DataFrame(rows)
    Xc = np.vstack([ft.reaction_vector(r.na_discharge, r.formula_charge, "Na") for r in C.itertuples()])
    ok = np.isfinite(Xc).all(axis=1)
    C, Xc = C[ok].reset_index(drop=True), Xc[ok]

    gbr = ln.fit_li(d)
    C["pred_V"] = gbr.predict(Xc)
    method, cov = interval_method()
    if method != "gp_std":
        raise NotImplementedError(f"interval method {method}: only gp_std is wired here")
    gp = mc.make("gp").fit(Xl, yl)
    mu, sd = gp.predict(Xc, return_std=True)
    C["pred_gp_V"], C["lo90_V"], C["hi90_V"] = mu, mu - mc.Z90 * sd, mu + mc.Z90 * sd
    C["width_V"] = C.hi90_V - C.lo90_V
    keep, sc, nn = ds.fit_reference(Xl)
    C["dist"] = nn.kneighbors(sc.transform(Xc[:, keep]))[0].mean(axis=1)
    thr = float(json.loads((ROOT / "results" / "distance.json").read_text(encoding="utf-8"))["threshold"])
    C["flag"] = np.where(C.dist > thr, "red", "green")
    g = C.flag == "green"
    q1, q2 = np.quantile(C.width_V[g], [1 / 3, 2 / 3])
    C["eligible"] = ""
    C.loc[g & (C.width_V <= q1), "eligible"] = "green_narrow"
    C.loc[g & (C.width_V >= q2), "eligible"] = "green_wide"
    C.loc[~g, "eligible"] = "red"
    C["rank"] = pd.NA
    for s in STRATA:
        idx = C.index[C.eligible == s][np.argsort(-C.pred_V[C.eligible == s].values, kind="stable")]
        C.loc[idx, "rank"] = np.arange(1, len(idx) + 1)
    C["rank"] = C["rank"].astype("Int64")
    C.to_csv(POOL, index=False, lineterminator="\n")
    meta = {
        "n_li_reactions": int(li.sum()),
        "n_dropped_in_na_data": n_in_na,
        "n_dropped_duplicate": n_dup,
        "n_dropped_nonfinite_features": int((~ok).sum()),
        "n_candidates": int(len(C)),
        "n_green": int(g.sum()),
        "n_red": int((~g).sum()),
        "green_width_tertiles_V": [float(q1), float(q2)],
        "n_eligible": {s: int((C.eligible == s).sum()) for s in STRATA},
        "interval_method": method,
        "li_coverage_model_comparison": cov,
        "distance_threshold": thr,
        "gp_kernel": str(gp[-1].kernel_),
        "seconds": time.time() - t0,
        "versions": provenance.versions(),
    }
    (HERE / "candidate_pool.json").write_text(json.dumps(meta, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(meta, indent=1))


def cmd_select():
    C = pd.read_csv(POOL)
    M = json.loads(MANIFEST.read_text(encoding="utf-8"))
    chosen = {int(it["id"]): s for s in STRATA for it in M["accepted"][s]}
    if len(chosen) != PER_STRATUM * len(STRATA):
        sys.exit(f"{len(chosen)} accepted, need {PER_STRATUM * len(STRATA)}")
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "selected.csv").exists():
        sys.exit("results/closed_loop/selected.csv exists: the selection is fixed; delete it by hand to redo it")
    C["stratum"] = [chosen.get(int(i), "") for i in C.id]
    cols = [
        "id",
        "formula_charge",
        "li_discharge",
        "na_discharge",
        "pred_V",
        "lo90_V",
        "hi90_V",
        "width_V",
        "dist",
        "flag",
        "stratum",
        "pred_gp_V",
        "li_charge",
        "battery_id",
    ]
    C[cols].to_csv(OUT / "candidates.csv", index=False, lineterminator="\n")
    saved = provenance.now()
    S = C[C.stratum != ""][["id", "stratum"]].copy()
    S["saved_utc"] = saved
    S.to_csv(OUT / "selected.csv", index=False, lineterminator="\n")
    print(S.merge(C[["id", "na_discharge", "formula_charge", "pred_V", "width_V", "dist"]], on="id").to_string())


def na_structures():
    """{key: (structure, role, candidate id, material id)}: the Na version of each selected candidate's discharged and
    charged structures (Li -> Na wherever Li occurs) and bcc Na."""
    from pymatgen.core import Structure

    from intercalation_voltage import structures as S

    M = json.loads(MANIFEST.read_text(encoding="utf-8"))
    out = {"Na-bcc": (S.na_metal(), "metal", None, None)}
    keys = {}
    for s in STRATA:
        for it in M["accepted"][s]:
            pair = []
            for role, mid in (("na_discharge", it["mp_li_discharge"]), ("charge", it["mp_charge"])):
                st = Structure.from_dict(json.loads((STRUCT_DIR / f"{mid}.json").read_text(encoding="utf-8")))
                if "Li" in st.symbol_set:
                    st.replace_species({"Li": "Na"})
                    key = f"{mid}-Na"
                else:
                    key = mid
                out.setdefault(key, (st, role, it["id"], mid))
                pair.append(key)
            keys[int(it["id"])] = tuple(pair)
    return out, keys


def energies_path(fmax):
    from intercalation_voltage import chgnet_relax as cr

    sfx = "" if fmax == cr.MAIN_FMAX else f"_fmax{fmax:g}"
    return HERE / f"energies{sfx}.json", HERE / f"relaxed{sfx}"


def cmd_relax(fmax):
    from intercalation_voltage import chgnet_relax as cr

    sel = OUT / "selected.csv"
    if not sel.exists():
        sys.exit("save the selection first (select)")
    path, cif_dir = energies_path(fmax)
    E = cr.load_records(path, cr.settings(fmax))
    E["selection_saved_utc"] = pd.read_csv(sel).saved_utc.iloc[0]
    opt, version, device = cr.optimizer()
    E["chgnet_model"], E["device"] = version, device
    E["versions"] = provenance.versions(chgnet_model=version)
    for key, (st, role, cid, mid) in na_structures()[0].items():
        if key in E["records"]:
            continue
        # taken before the relaxation; the stored records of 2026-11-26 hold the time it ended (0.8 s for the first)
        started = provenance.now()
        r = cr.relax(opt, key, st, fmax, cif_dir)
        r.update(role=role, candidate=cid, source_material_id=mid, started_utc=started)
        E["records"][key] = r
        cr.save_records(path, E)
        print(
            f"{key} {r['formula']} n={r['n_atoms']} steps={r.get('steps')} conv={r['converged']} "
            f"dV={r.get('dvol_pct', float('nan')):+.1f}% {r['seconds']:.0f}s",
            flush=True,
        )


def dft_record(key):
    f = HERE / "dft" / f"{key}.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def dft_voltage(dis_key, ch_key, comps):
    """GPAW voltage and its mode from calc/closed_loop/dft/*.json (None when a structure is missing)."""
    from intercalation_voltage import chgnet_relax as cr

    r = {k: dft_record(k) for k in (dis_key, ch_key, "Na-bcc")}
    if any(v is None for v in r.values()):
        return None, None, None, None, ""
    lows = {k: lowest_energy(k, r[k]) for k in (dis_key, ch_key)}

    def mode_of(k):
        v = r[k]
        if v["mode"] == "single":
            return "single"
        if not v["relax_converged"]:
            return "relax_unconverged"
        return "relaxed_energy_rose" if v["E_total_eV"] - lows[k] > JUMP_EV else "relaxed"

    modes = {mode_of(k) for k in (dis_key, ch_key)}
    mode = "single_point" if modes == {"single"} else ("relaxed" if modes == {"relaxed"} else "+".join(sorted(modes)))
    e_na = r["Na-bcc"]["E_per_atom_eV"]

    def volt(field_dis, field_ch):
        return cr.insertion_voltage(field_dis, comps[dis_key], field_ch, comps[ch_key], e_na, "Na")

    v = volt(r[dis_key]["E_total_eV"], r[ch_key]["E_total_eV"])
    v_start = volt(r[dis_key]["E_start_eV"], r[ch_key]["E_start_eV"])
    v_low = volt(lows[dis_key], lows[ch_key])
    jumps = [
        f"{k}: final energy {r[k]['E_total_eV'] - lows[k]:+.3f} eV above the lowest step (another SCF solution, "
        "or a stress that does not match the energy)"
        for k in (dis_key, ch_key)
        if r[k]["E_total_eV"] - lows[k] > JUMP_EV
    ]
    return v, mode, v_start, v_low, "; ".join(jumps)


JUMP_EV = 0.010


def permutation_p(err_red, err_green):
    """Exact one-sided permutation p of mean(err_red) - mean(err_green) >= the observed value, over every split of the
    pooled values into groups of the observed sizes."""
    from itertools import combinations

    a, b = np.asarray(err_red, float), np.asarray(err_green, float)
    pool, n = np.concatenate([a, b]), len(a)
    obs = a.mean() - b.mean()
    hits = total = 0
    for idx in combinations(range(len(pool)), n):
        m = np.zeros(len(pool), dtype=bool)
        m[list(idx)] = True
        hits += pool[m].mean() - pool[~m].mean() >= obs - 1e-12
        total += 1
    return {
        "n_red": int(n),
        "n_green": int(len(b)),
        "diff_mae_V": float(obs),
        "p_one_sided": hits / total,
        "n_splits": total,
    }


def lowest_energy(key, rec):
    """Lowest energy along the relaxation. Older records lack step_energies_eV: then the BFGS log is read (its
    energies are the force-consistent ones, so the drop below the last step is taken from the log)."""
    if rec.get("step_energies_eV"):
        return min([rec["E_start_eV"], *rec["step_energies_eV"]])
    log = HERE / "dft" / f"relax_{key}.log"
    if not log.exists():
        return rec["E_total_eV"]
    e = [float(line.split()[3]) for line in log.read_text(encoding="utf-8").splitlines() if line.startswith("BFGS:")]
    return rec["E_total_eV"] - (e[-1] - min(e)) if e else rec["E_total_eV"]


def cmd_table():
    from intercalation_voltage import chgnet_relax as cr

    structs, keys = na_structures()
    comps = {k: v[0].composition for k, v in structs.items()}
    C = pd.read_csv(OUT / "candidates.csv")
    S = pd.read_csv(OUT / "selected.csv")
    M = json.loads(MANIFEST.read_text(encoding="utf-8"))
    acc = {int(it["id"]): it for s in STRATA for it in M["accepted"][s]}
    runs = {}
    for fmax in (cr.MAIN_FMAX, 0.05):
        path, _ = energies_path(fmax)
        runs[fmax] = cr.load_records(path, cr.settings(fmax))["records"]
    rows = []
    for sel in S.itertuples():
        c = C[C.id == sel.id].iloc[0]
        it = acc[int(sel.id)]
        dk, ck = keys[int(sel.id)]
        R = runs[cr.MAIN_FMAX]
        notes = []
        v_ch = {}
        for fmax, Rf in runs.items():
            if all(k in Rf and Rf[k].get("converged") for k in (dk, ck, "Na-bcc")):
                v_ch[fmax] = cr.insertion_voltage(
                    Rf[dk]["E_total_eV"],
                    comps[dk],
                    Rf[ck]["E_total_eV"],
                    comps[ck],
                    Rf["Na-bcc"]["E_per_atom_eV"],
                    "Na",
                )
        for k in (dk, ck):
            if k in R and abs(R[k]["dvol_pct"]) > cr.DVOL_FLAG:
                notes.append(f"{k}: CHGNet volume {R[k]['dvol_pct']:+.0f} % from the Materials Project start")
        if "Na" in c.formula_charge:
            notes.append("charged state contains Na (Li -> Na in the Li charged structure too)")
        v_dft, mode, v_dft_start, v_dft_low, jump_note = dft_voltage(dk, ck, comps)
        if jump_note:
            notes.append(jump_note)
        rows.append(
            {
                "id": int(sel.id),
                "stratum": sel.stratum,
                "formula_charge": c.formula_charge,
                "na_discharge": c.na_discharge,
                "li_discharge": c.li_discharge,
                "mp_li_discharge": it["mp_li_discharge"],
                "mp_charge": it["mp_charge"],
                "n_atoms": int(it["n_atoms"]),
                "pred_V": c.pred_V,
                "lo90_V": c.lo90_V,
                "hi90_V": c.hi90_V,
                "dist": c.dist,
                "flag": c.flag,
                "v_chgnet_V": v_ch.get(cr.MAIN_FMAX),
                "v_chgnet_fmax005_V": v_ch.get(0.05),
                "v_dft_V": v_dft,
                "dft_mode": mode or "",
                "v_dft_start_V": v_dft_start,
                "v_dft_lowest_V": v_dft_low,
                "dvol_pct": R[dk]["dvol_pct"] if dk in R else None,
                "pred_gp_V": c.pred_gp_V,
                "v_li_dft_mp2019_V": None,
                "note": "; ".join(notes),
            }
        )
    T = pd.DataFrame(rows)
    pool = pd.read_csv(POOL)
    T["v_li_dft_mp2019_V"] = [float(pool.loc[pool.id == i, "v_li_dft_V"].iloc[0]) for i in T.id]
    T.to_csv(OUT / "closed_loop.csv", index=False, lineterminator="\n")

    def group_stats(df, ref):
        d = df[df[ref].notna()]
        if not len(d):
            return None
        err = d.pred_V - d[ref]
        inside = (d[ref] >= d.lo90_V) & (d[ref] <= d.hi90_V)
        return {
            "n": int(len(d)),
            "mae_model_V": float(err.abs().mean()),
            "bias_model_V": float(err.mean()),
            "interval_coverage": float(inside.mean()),
            "mean_ref_V": float(d[ref].mean()),
        }

    summary = {
        "what": "closed loop on 12 Na candidates chosen before any calculation",
        "selection_saved_utc": S.saved_utc.iloc[0],
        "first_energy_utc": min(r.get("started_utc", "9") for r in runs[cr.MAIN_FMAX].values()),
        "rule": M["rule"],
        "interval_method": json.loads((HERE / "candidate_pool.json").read_text(encoding="utf-8"))["interval_method"],
        "by_stratum_chgnet": {s: group_stats(T[T.stratum == s], "v_chgnet_V") for s in STRATA},
        # one definition for every candidate with DFT: one SCF at the CHGNet structure; relaxed values where they exist
        "dft_reference": "v_dft_start_V (single point at the CHGNet structure)",
        "by_stratum_dft": {s: group_stats(T[T.stratum == s], "v_dft_start_V") for s in STRATA},
        "by_stratum_dft_relaxed_or_single": {s: group_stats(T[T.stratum == s], "v_dft_V") for s in STRATA},
        "chgnet_vs_dft": None,
        "case_study_note": "12 candidates: a case study, not a statistical result",
        "versions": provenance.versions(
            chgnet_model=cr.load_records(energies_path(cr.MAIN_FMAX)[0], cr.settings(cr.MAIN_FMAX)).get("chgnet_model"),
            gpaw=(dft_record("Na-bcc") or {}).get("gpaw_version"),
        ),
        "commit": provenance.commit(),
        "finished_utc": provenance.now(),
    }
    red_vs_green = {}
    for ref in ("v_chgnet_V", "v_dft_start_V"):
        d = T[T[ref].notna()]
        e = (d.pred_V - d[ref]).abs()
        red_vs_green[ref] = permutation_p(e[d.flag == "red"].values, e[d.flag == "green"].values)
    summary["red_vs_green_permutation"] = red_vs_green
    both = T[T.v_dft_start_V.notna() & T.v_chgnet_V.notna()]
    if len(both):
        summary["chgnet_vs_dft"] = {
            "n": int(len(both)),
            "mae_V": float((both.v_chgnet_V - both.v_dft_start_V).abs().mean()),
            "bias_V": float((both.v_chgnet_V - both.v_dft_start_V).mean()),
        }
    with open(OUT / "summary.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=1)
    pd.set_option("display.width", 200)
    print(
        T[
            [
                "id",
                "stratum",
                "na_discharge",
                "n_atoms",
                "pred_V",
                "lo90_V",
                "hi90_V",
                "flag",
                "v_chgnet_V",
                "v_chgnet_fmax005_V",
                "v_dft_V",
                "dft_mode",
            ]
        ].to_string()
    )
    print(json.dumps({k: summary[k] for k in ("by_stratum_chgnet", "by_stratum_dft", "chgnet_vs_dft")}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["pool", "select", "relax", "table"])
    ap.add_argument("--fmax", type=float, default=0.02)
    a = ap.parse_args()
    if a.step == "relax":
        cmd_relax(a.fmax)
    else:
        {"pool": cmd_pool, "select": cmd_select, "table": cmd_table}[a.step]()

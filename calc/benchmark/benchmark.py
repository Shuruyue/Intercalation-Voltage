"""Experimental benchmark, steps 3 to 5: how far are DFT, CHGNet and the composition model from measured voltages?

    python calc/benchmark/benchmark.py relax [--fmax F]   CHGNet relaxations of calc/benchmark/manifest.json
    python calc/benchmark/benchmark.py table              results/benchmark/benchmark_calc.csv,
                                                          benchmark_summary.csv, pairs_exp.csv, summary.json

CHGNet: the settings of the pair calculation (calc/pairs_chgnet/pairs_chgnet.py): cell and atoms relaxed, at most
1000 steps, main fmax 0.02 eV/A (the LiCoO2 check of 3.45 V needs it), fmax 0.05 as a second run; the Li and Na metal
energies of the pair calculation at the same fmax. Model: the boosted trees trained on every Li reaction, features of
the listed formulas; distance and light as distance.py with the stored threshold.

Further columns: v_mp_dft_energies_V (the Materials Project GGA/GGA+U energies, with its corrections, of exactly the
two structures of the row and of the lowest-energy metal: the electrode data matches only a few rows),
v_label_2019_V (the label of the same reaction in the 2019 snapshot the model is trained on: the DFT value whose error
against experiment bounds the model), in_li_training (exact: the Li training data hold this reaction; same_discharged:
they hold its discharged composition with another charged state; no), v_chgnet_fmax005_V, v_exp_low_V / v_exp_high_V,
note. Summary groups beyond ok / ok_li / ok_na / all_computed: common (quality ok and a value from the Materials
Project energies, CHGNet and the model, so the three are compared on the same rows) and with_label (quality ok and a
label in the snapshot).

Supplement (calc/benchmark/manifest_supplement.json, from fetch_supplement.py): the NASICON rows L10 and N02 with
structures matched by framework instead of space group, one of them constructed. They go to
results/benchmark/benchmark_supplement.csv and to the V2(PO4)3 pair of pairs_exp.csv (source = supplement), never into
the averages of benchmark_summary.csv.
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from pymatgen.core import Structure  # noqa: E402

from intercalation_voltage import chgnet_relax as cr  # noqa: E402
from intercalation_voltage import provenance  # noqa: E402

LIST = ROOT / "data" / "benchmark_list.csv"
MANIFEST = HERE / "manifest.json"
SUPPLEMENT = HERE / "manifest_supplement.json"
STRUCT_DIR = HERE / "structures"
OUT = ROOT / "results" / "benchmark"
PAIRS_DIR = ROOT / "calc" / "pairs_chgnet"
PAIRS = {"FePO4": ("L05", "N01"), "V2(PO4)3": ("L10", "N02")}


def paths_for(fmax):
    sfx = "" if fmax == cr.MAIN_FMAX else f"_fmax{fmax:g}"
    return HERE / f"energies{sfx}.json", HERE / f"relaxed{sfx}", PAIRS_DIR / f"energies{sfx}.json"


def structure(mid):
    return Structure.from_dict(json.loads((STRUCT_DIR / f"{mid}.json").read_text(encoding="utf-8")))


def supplement():
    if not SUPPLEMENT.exists():
        return {"rows": [], "thermo_energy_per_atom_eV": {}}
    return json.loads(SUPPLEMENT.read_text(encoding="utf-8"))


def cmd_relax(fmax):
    M = json.loads(MANIFEST.read_text(encoding="utf-8"))
    path, cif_dir, _ = paths_for(fmax)
    E = cr.load_records(path, cr.settings(fmax))
    opt, version, device = cr.optimizer()
    E["chgnet_model"], E["device"] = version, device
    E["versions"] = provenance.versions(chgnet_model=version)
    rows = M["rows"] + supplement()["rows"]
    ids = sorted({r[f"mp_{e}"] for r in rows for e in ("discharge", "charge") if r[f"mp_{e}"]})
    for mid in ids:
        if mid in E["records"]:
            continue
        E["records"][mid] = cr.relax(opt, mid, structure(mid), fmax, cif_dir)
        cr.save_records(path, E)
        r = E["records"][mid]
        print(
            f"{mid} {r['formula']} n={r['n_atoms']} steps={r.get('steps')} conv={r['converged']} "
            f"dV={r.get('dvol_pct', float('nan')):+.1f}% {r['seconds']:.0f}s",
            flush=True,
        )


def chgnet_voltages(fmax, rows):
    path, _, pairs_energies = paths_for(fmax)
    R = cr.load_records(path, cr.settings(fmax))["records"]
    metals = cr.load_records(pairs_energies, cr.settings(fmax))["records"]
    e_ion = {"Li": metals["Li-bcc"]["E_per_atom_eV"], "Na": metals["Na-bcc"]["E_per_atom_eV"]}
    out = {}
    for r in rows:
        d, c = r["mp_discharge"], r["mp_charge"]
        if not (d and c and d in R and c in R and R[d].get("converged") and R[c].get("converged")):
            continue
        ion = "Li" if r["id"].startswith("L") else "Na"
        out[r["id"]] = cr.insertion_voltage(
            R[d]["E_total_eV"], structure(d).composition, R[c]["E_total_eV"], structure(c).composition, e_ion[ion], ion
        )
    return out, R


def model_row(b, gbr, keep, sc, nn, thr, ft):
    x = ft.reaction_vector(b["formula_discharge"], b["formula_charge"], b["ion"])[None, :]
    dist = float(nn.kneighbors(sc.transform(x[:, keep]))[0].mean())
    return float(gbr.predict(x)[0]), dist, "red" if dist > thr else "green"


def mp_energy_voltage(th, dk, ck, ion):
    """Voltage from the Materials Project energies of exactly these two structures (None when one is missing)."""
    if not (dk and ck and dk in th and ck in th):
        return None
    sd, sc_ = structure(dk), structure(ck)
    return cr.insertion_voltage(
        th[dk] * len(sd), sd.composition, th[ck] * len(sc_), sc_.composition, th[f"{ion}-metal"], ion
    )


def relax_notes(R, keys):
    notes = []
    for k in keys:
        if k and k in R and abs(R[k].get("dvol_pct", 0)) > cr.DVOL_FLAG:
            notes.append(f"{k}: CHGNet volume {R[k]['dvol_pct']:+.0f} % (possibly another phase)")
        if k and k in R and not R[k].get("converged"):
            notes.append(f"{k}: CHGNet not converged in {cr.MAX_STEPS} steps")
    return notes


def cmd_table():
    from intercalation_voltage import data as dt
    from intercalation_voltage import distance as ds
    from intercalation_voltage import features as ft
    from intercalation_voltage import learning as ln

    B = pd.read_csv(LIST)
    M = json.loads(MANIFEST.read_text(encoding="utf-8"))
    SP = supplement()
    man = {r["id"]: r for r in M["rows"]}
    th = M["thermo_energy_per_atom_eV"]
    # strict rows and supplement rows share ids (L10, N02): their voltages are kept apart
    has005 = paths_for(0.05)[0].exists()
    v_ch, R = chgnet_voltages(cr.MAIN_FMAX, M["rows"])
    v_ch005 = chgnet_voltages(0.05, M["rows"])[0] if has005 else {}
    vs_ch = chgnet_voltages(cr.MAIN_FMAX, SP["rows"])[0]
    vs_ch005 = chgnet_voltages(0.05, SP["rows"])[0] if has005 else {}

    d, clean = dt.load(), dt.load_clean()
    li = d["ion"] == "Li"
    gbr = ln.fit_li(d)
    keep, sc, nn = ds.fit_reference(d["X"][li])
    thr = float(json.loads((ROOT / "results" / "distance.json").read_text(encoding="utf-8"))["threshold"])

    rows = []
    for b in B.itertuples():
        m = man[b.id]
        v_model, dist, flag = model_row(b._asdict(), gbr, keep, sc, nn, thr, ft)
        dk, ck = m["mp_discharge"], m["mp_charge"]
        v_en = mp_energy_voltage(th, dk, ck, b.ion)
        v_lab = dt.snapshot_label(clean, b.formula_discharge, b.formula_charge, b.ion)
        notes = list(m["notes"]) + relax_notes(R, (dk, ck))
        v_c = v_ch.get(b.id)
        rows.append(
            {
                "id": b.id,
                "material": b.material,
                "ion": b.ion,
                "quality": b.quality,
                "pair": b.pair if isinstance(b.pair, str) else "",
                "formula_discharge": b.formula_discharge,
                "formula_charge": b.formula_charge,
                "mp_discharge": dk,
                "mp_charge": ck,
                "sg_found_discharge": m["sg_found_discharge"],
                "sg_found_charge": m["sg_found_charge"],
                "v_exp_V": b.v_exp_V,
                "v_mp_dft_V": m["v_mp_dft_V"],
                "v_chgnet_V": v_c,
                "v_model_V": v_model,
                "dist": dist,
                "flag": flag,
                "err_mp_dft_V": m["v_mp_dft_V"] - b.v_exp_V if m["v_mp_dft_V"] is not None else None,
                "err_chgnet_V": v_c - b.v_exp_V if v_c is not None else None,
                "err_model_V": v_model - b.v_exp_V,
                "dvol_discharge_pct": R[dk]["dvol_pct"] if dk in R else None,
                "dvol_charge_pct": R[ck]["dvol_pct"] if ck in R else None,
                "converged": bool(dk in R and ck in R and R[dk].get("converged") and R[ck].get("converged")),
                "v_mp_dft_energies_V": v_en,
                "err_mp_dft_energies_V": v_en - b.v_exp_V if v_en is not None else None,
                "v_chgnet_fmax005_V": v_ch005.get(b.id),
                "v_exp_low_V": b.v_exp_low_V,
                "v_exp_high_V": b.v_exp_high_V,
                "v_label_2019_V": v_lab,
                "err_label_2019_V": v_lab - b.v_exp_V if v_lab is not None else None,
                "in_li_training": dt.training_overlap(clean, b.formula_discharge, b.formula_charge, b.ion),
                "note": "; ".join(notes),
            }
        )
    T = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    T.to_csv(OUT / "benchmark_calc.csv", index=False, lineterminator="\n")

    ok = T.quality == "ok"
    methods = {
        "mp_dft": "v_mp_dft_V",
        "chgnet": "v_chgnet_V",
        "model": "v_model_V",
        "mp_dft_energies": "v_mp_dft_energies_V",
        "label": "v_label_2019_V",
    }
    groups = {
        "ok": ok,
        "ok_li": ok & (T.ion == "Li"),
        "ok_na": ok & (T.ion == "Na"),
        "all_computed": T.quality != "lower_bound",
        "common": ok & T.v_mp_dft_energies_V.notna() & T.v_chgnet_V.notna() & T.v_model_V.notna(),
        "with_label": ok & T.v_label_2019_V.notna(),
    }
    summ = []
    for meth, col in methods.items():
        for g, mask in groups.items():
            s = T[mask & T[col].notna()]
            e = (s[col].astype(float) - s.v_exp_V).values
            summ.append(
                {
                    "method": meth,
                    "group": g,
                    "n": int(len(s)),
                    "mae_V": float(np.mean(np.abs(e))) if len(e) else None,
                    "rmse_V": float(np.sqrt(np.mean(e**2))) if len(e) else None,
                    "bias_V": float(np.mean(e)) if len(e) else None,
                }
            )
    S = pd.DataFrame(summ)
    S.to_csv(OUT / "benchmark_summary.csv", index=False, lineterminator="\n")

    # supplement: the NASICON rows with structures matched by framework (never in the averages above)
    Bi = B.set_index("id")
    sth = SP["thermo_energy_per_atom_eV"]
    sup = []
    for m in SP["rows"]:
        b = Bi.loc[m["id"]]
        dk, ck = m["mp_discharge"], m["mp_charge"]
        v_model, dist, flag = model_row(b.to_dict(), gbr, keep, sc, nn, thr, ft)
        both_mp = m["source_discharge"] == m["source_charge"] == "materials_project"
        v_en = mp_energy_voltage(sth, dk, ck, b.ion) if both_mp else None
        v_c = vs_ch.get(m["id"])
        sup.append(
            {
                "id": m["id"],
                "material": b.material,
                "ion": b.ion,
                "formula_discharge": b.formula_discharge,
                "formula_charge": b.formula_charge,
                "mp_discharge": dk,
                "mp_charge": ck,
                "source_discharge": m["source_discharge"],
                "source_charge": m["source_charge"],
                "sg_found_discharge": m["sg_found_discharge"],
                "sg_found_charge": m["sg_found_charge"],
                "v_exp_V": b.v_exp_V,
                "v_mp_dft_energies_V": v_en,
                "v_chgnet_V": v_c,
                "v_chgnet_fmax005_V": vs_ch005.get(m["id"]),
                "v_model_V": v_model,
                "dist": dist,
                "flag": flag,
                "err_mp_dft_energies_V": v_en - b.v_exp_V if v_en is not None else None,
                "err_chgnet_V": v_c - b.v_exp_V if v_c is not None else None,
                "err_model_V": v_model - b.v_exp_V,
                "dvol_discharge_pct": R[dk]["dvol_pct"] if dk in R else None,
                "dvol_charge_pct": R[ck]["dvol_pct"] if ck in R else None,
                "converged": bool(dk in R and ck in R and R[dk].get("converged") and R[ck].get("converged")),
                "note": "; ".join(list(m["notes"]) + relax_notes(R, (dk, ck))),
            }
        )
    U = pd.DataFrame(sup)
    U.to_csv(OUT / "benchmark_supplement.csv", index=False, lineterminator="\n")

    prs = []
    by, bys = T.set_index("id"), (U.set_index("id") if len(U) else None)
    for name, (li_id, na_id) in PAIRS.items():
        for source, tab in (("strict", by), ("supplement", bys)):
            if tab is None or li_id not in tab.index or na_id not in tab.index:
                continue

            def gap(col, tab=tab, li_id=li_id, na_id=na_id):
                if col not in tab.columns:
                    return None
                a, b_ = tab.loc[li_id, col], tab.loc[na_id, col]
                return float(b_ - a) if pd.notna(a) and pd.notna(b_) else None

            prs.append(
                {
                    "pair": name,
                    "source": source,
                    "li": li_id,
                    "na": na_id,
                    "v_exp_li_V": tab.loc[li_id, "v_exp_V"],
                    "v_exp_na_V": tab.loc[na_id, "v_exp_V"],
                    "gap_exp_V": gap("v_exp_V"),
                    "gap_mp_dft_V": gap("v_mp_dft_V"),
                    "gap_chgnet_V": gap("v_chgnet_V"),
                    "gap_model_V": gap("v_model_V"),
                    "gap_mp_dft_energies_V": gap("v_mp_dft_energies_V"),
                }
            )
    P = pd.DataFrame(prs)
    P.to_csv(OUT / "pairs_exp.csv", index=False, lineterminator="\n")

    l01 = by.loc["L01"]
    checks = {
        "L01_model_equals_demo_3.50": {"now": float(l01.v_model_V), "ok": bool(abs(l01.v_model_V - 3.50) <= 0.005)},
        "L01_chgnet_3.45": {
            "now": None if pd.isna(l01.v_chgnet_V) else float(l01.v_chgnet_V),
            "ok": bool(pd.notna(l01.v_chgnet_V) and abs(l01.v_chgnet_V - 3.45) <= 0.01),
        },
        "at_least_16_rows_with_chgnet": {
            "now": int(T.v_chgnet_V.notna().sum()),
            "ok": bool(T.v_chgnet_V.notna().sum() >= 16),
        },
        "lower_bound_rule": "every group of benchmark_summary.csv excludes quality lower_bound by construction",
        "volume_flags": [n for n in T.note if "CHGNet volume" in n],
    }
    summary = {
        "what": "experimental benchmark: Materials Project DFT, the 2019 labels, CHGNet and the model against measured "
        "voltages (21 materials; a supplement of 2 NASICON rows matched by framework, outside every average)",
        "chgnet_settings": cr.settings(cr.MAIN_FMAX),
        "second_run_fmax": 0.05,
        "metal_reference_thermo": {k: v for k, v in th.items() if "metal" in k},
        "distance_threshold": thr,
        "in_li_training_counts": {k: int(v) for k, v in T.in_li_training.value_counts().items()},
        "checks": checks,
        "structures_retrieved_utc": M["retrieved_utc"],
        "supplement_retrieved_utc": SP.get("retrieved_utc"),
        "versions": provenance.versions(chgnet_model="0.3.0"),
        "commit": provenance.commit(),
        "finished_utc": provenance.now(),
    }
    with open(OUT / "summary.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=1)
    pd.set_option("display.width", 220)
    cols = ["id", "quality", "v_exp_V", "v_label_2019_V", "v_mp_dft_energies_V", "v_chgnet_V", "v_model_V", "flag"]
    print(T[cols + ["in_li_training"]].to_string())
    print(S.to_string())
    if len(U):
        print(U[["id", "source_charge", "v_exp_V", "v_mp_dft_energies_V", "v_chgnet_V", "v_model_V"]].to_string())
    print(P.to_string())
    print(json.dumps(checks, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["relax", "table"])
    ap.add_argument("--fmax", type=float, default=cr.MAIN_FMAX)
    a = ap.parse_args()
    cmd_relax(a.fmax) if a.step == "relax" else cmd_table()

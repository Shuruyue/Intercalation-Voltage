"""Li/Na pairs with CHGNet, step 1: Materials Project structures for the 127 matched Li/Na hosts
(results/li_na_pairs.csv).

For each pair: the Na reaction's row of data/clean.csv and, of the Li rows on the same host, the one whose voltage is
nearest the median that li_na_pairs.csv stores (ties: the first). Each row's battery_id is looked up in
mpr.materials.insertion_electrodes; the charge and discharge material ids are taken from the electrode (or from the
adjacent voltage pair) whose reduced formulas match the row. Where no electrode matches, the structure of that
formula with the lowest energy above hull in mpr.materials.summary is used. The route of every structure is stored.

Needs the Materials Project client (not in the locked environment, so run it in a throw-away one) and the key in the
environment variable MP_API_KEY; the key is never written anywhere:

    uv run --no-project --python 3.12 --with mp-api --with pandas python calc/pairs_chgnet/fetch_structures.py

Writes calc/pairs_chgnet/structures/<material_id>.json (pymatgen Structure.as_dict) and calc/pairs_chgnet/manifest.json.
"""

import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
from mp_api.client import MPRester  # noqa: E402

from intercalation_voltage.features import swap_ion  # noqa: E402
from intercalation_voltage.mp_electrodes import (  # noqa: E402
    SUMMARY_FIELDS,
    client_versions,
    electrode_docs,
    match_electrode,
    rf,
    summary_docs,
)

STRUCT_DIR = HERE / "structures"
MANIFEST = HERE / "manifest.json"


def pick_rows(P, C):
    """(Na row, Li row, note) of clean.csv for each pair."""
    C = C.copy()
    C["chg_as_li"] = [swap_ion(f, i, "Li") for f, i in zip(C.formula_charge, C.working_ion, strict=True)]
    C["dis_as_li"] = [swap_ion(f, i, "Li") for f, i in zip(C.formula_discharge, C.working_ion, strict=True)]
    out = []
    for p in P.itertuples():
        na = C.index[(C.working_ion == "Na") & (C.formula_charge == p.na_charged) & (C.formula_discharge == p.na)]
        assert len(na) == 1, p
        na = int(na[0])
        cand = C[(C.working_ion == "Li") & (C.chg_as_li == C.chg_as_li[na]) & (C.dis_as_li == C.dis_as_li[na])]
        assert len(cand) >= 1, p
        k = (cand.average_voltage - p.v_li).abs().values.argmin()
        note = "" if len(cand) == 1 else f"{len(cand)} Li rows on this host; used the one nearest the median voltage"
        out.append((na, int(cand.index[k]), note))
    return out


def main():
    key = os.environ.get("MP_API_KEY")
    if not key:
        sys.exit("MP_API_KEY is not set")
    t0 = time.time()
    P = pd.read_csv(ROOT / "results" / "li_na_pairs.csv")
    C = pd.read_csv(ROOT / "data" / "clean.csv")
    rows = pick_rows(P, C)
    STRUCT_DIR.mkdir(parents=True, exist_ok=True)
    with MPRester(key) as mpr:
        bids = sorted({C.battery_id[i] for na, li, _ in rows for i in (na, li)})
        docs = electrode_docs(mpr, bids)
        print(f"{len(docs)} of {len(bids)} battery ids found", flush=True)

        # wanted structures: (role, formula, material id or None, route)
        plan = []
        for p, (na, li, note) in zip(P.itertuples(), rows, strict=True):
            item = {
                "pair": int(p.Index),
                "na_row": na,
                "li_row": li,
                "note": note,
                "battery_id_na": C.battery_id[na],
                "battery_id_li": C.battery_id[li],
            }
            for side, i in (("na", na), ("li", li)):
                fc, fd = C.formula_charge[i], C.formula_discharge[i]
                m = match_electrode(docs.get(C.battery_id[i]), fc, fd)
                item[f"{side}_charged_formula"], item[f"{side}_discharged_formula"] = fc, fd
                item[f"{side}_charged_id"], item[f"{side}_discharged_id"] = m if m else (None, None)
            plan.append(item)

        # summary documents of every material id named by an electrode
        ids = sorted(
            {it[f"{s}_{e}_id"] for it in plan for s in ("na", "li") for e in ("charged", "discharged")} - {None}
        )
        summ = summary_docs(mpr, ids)
        print(f"{len(summ)} of {len(ids)} material ids found in summary", flush=True)

        # lowest-ehull fallback, by reduced formula
        def lowest(formula, cache={}):  # noqa: B006 - deliberate per-run cache
            f = rf(formula)
            if f not in cache:
                hits = mpr.materials.summary.search(formula=f, fields=SUMMARY_FIELDS)
                cache[f] = min(hits, key=lambda d: d.energy_above_hull) if hits else None
            return cache[f]

        for it in plan:
            for s in ("na", "li"):
                for e in ("charged", "discharged"):
                    mid = it[f"{s}_{e}_id"]
                    if mid is not None and mid in summ:
                        it[f"{s}_{e}_route"] = "battery_id"
                        continue
                    d = lowest(it[f"{s}_{e}_formula"])
                    it[f"{s}_{e}_route"] = "lowest_ehull" if d is not None else "missing"
                    it[f"{s}_{e}_id"] = str(d.material_id) if d is not None else None
                    if d is not None:
                        summ[str(d.material_id)] = d

        # trial set: LiCoO2 and O1 CoO2 (P-3m1), lowest energy above hull of each
        trial = {}
        for name, formula, sg in (("LiCoO2", "LiCoO2", "R-3m"), ("CoO2-O1", "CoO2", "P-3m1")):
            hits = [
                d
                for d in mpr.materials.summary.search(formula=formula, fields=SUMMARY_FIELDS)
                if d.symmetry.symbol == sg
            ]
            d = min(hits, key=lambda d: d.energy_above_hull)
            summ[str(d.material_id)] = d
            trial[name] = str(d.material_id)

    materials = {}
    for mid, d in summ.items():
        s = d.structure
        (STRUCT_DIR / f"{mid}.json").write_text(json.dumps(s.as_dict()), encoding="utf-8", newline="\n")
        materials[mid] = {
            "formula": s.composition.reduced_formula,
            "nsites": len(s),
            "energy_above_hull": d.energy_above_hull,
            "spacegroup": d.symmetry.symbol,
        }
    # every structure must have the formula of its row
    for it in plan:
        bad = []
        for s in ("na", "li"):
            for e in ("charged", "discharged"):
                mid = it[f"{s}_{e}_id"]
                if mid is None:
                    bad.append(f"{s} {e}: no structure")
                elif materials[mid]["formula"] != rf(it[f"{s}_{e}_formula"]):
                    bad.append(f"{s} {e}: {mid} is {materials[mid]['formula']}")
        it["formula_mismatch"] = "; ".join(bad)
    out = {
        "source": "Materials Project (materials.insertion_electrodes, materials.summary), CC BY 4.0",
        "retrieved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_battery_ids": len(bids),
        "n_battery_ids_found": len(docs),
        "trial": trial,
        "pairs": plan,
        "materials": materials,
        "seconds": time.time() - t0,
        "versions": client_versions(),
    }
    MANIFEST.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    print(f"{len(materials)} structures written, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

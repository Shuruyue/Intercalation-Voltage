"""Experimental benchmark, supplement: the two NASICON rows (L10 Li3V2(PO4)3, N02 Na3V2(PO4)3) that the strict rule of
fetch_structures.py leaves without a structure, so that the V2(PO4)3 Li/Na pair can be compared with experiment.

A voltage is the energy of moving ions in and out of one framework, so the structures are matched by framework, not by
space group. The framework of a structure is its V-P-O part (Li and Na removed); two frameworks are the same when
pymatgen's StructureMatcher fits them with the volume scaled and supercells allowed (scale=True,
attempt_supercell=True; ltol 0.3, stol 0.5, angle_tol 10). The reference is the rhombohedral NASICON of L10's
discharged structure (mp-831152, R-3, the space group the list asks for).

Rules, fixed before any energy of these structures was computed:
  - every end: the Materials Project entries of the composition with the reference framework; among them the space
    group of the list if present, else the rhombohedral one (R-3c), else the lowest energy above hull;
  - when no entry of a charged composition has the framework (NaV2(PO4)3: the only entry, P2_1/c, has another), the
    charged state is made from the chosen discharged structure by removing the Na on the eightfold-coordinated M2
    sites and keeping the sixfold M1 sites (CrystalNN coordination), the composition of NaV2(PO4)3 as cycled
    (Na3 -> Na1). Such a structure has no Materials Project energy, so the row has CHGNet and the model only.
Every entry examined and the result of its framework match are stored in the manifest. These rows are a supplement:
they are listed apart from the strict table and enter none of its averages.

    uv run --no-project --python 3.12 --with mp-api --with pandas python calc/benchmark/fetch_supplement.py

Needs MP_API_KEY in the environment (never written anywhere). Writes calc/benchmark/structures/<material_id>.json,
calc/benchmark/structures/N02-charge-constructed.json and calc/benchmark/manifest_supplement.json.
"""

import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import pandas as pd  # noqa: E402
from fetch_structures import FIELDS, electrode_voltage, integer_formula, norm_sg, thermo_energies  # noqa: E402
from mp_api.client import MPRester  # noqa: E402
from pymatgen.analysis.local_env import CrystalNN  # noqa: E402
from pymatgen.analysis.structure_matcher import StructureMatcher  # noqa: E402
from pymatgen.core import Composition, Structure  # noqa: E402

from intercalation_voltage.mp_electrodes import client_versions  # noqa: E402

LIST = ROOT / "data" / "benchmark_list.csv"
STRUCT_DIR = HERE / "structures"
MANIFEST = HERE / "manifest_supplement.json"
REFERENCE = "mp-831152"  # L10 discharged, R-3 rhombohedral NASICON (the strict table's structure)
ROWS = ("L10", "N02")
CONSTRUCTED = "N02-charge-constructed"
MATCHER = {"ltol": 0.3, "stol": 0.5, "angle_tol": 10, "scale": True, "attempt_supercell": True}


def framework(s):
    t = s.copy()
    t.remove_species([e for e in ("Li", "Na") if e in t.symbol_set])
    return t


def same_framework(a, b):
    return bool(StructureMatcher(**MATCHER).fit(framework(a), framework(b)))


def na_coordination(s):
    nn = CrystalNN()
    return {i: nn.get_cn(s, i) for i, site in enumerate(s) if site.specie.symbol == "Na"}


def construct_charged(discharged):
    """NaV2(PO4)3 from Na3V2(PO4)3: keep the Na of the sixfold M1 sites, remove those of the eightfold M2 sites."""
    cn = na_coordination(discharged)
    remove = [i for i, c in cn.items() if c >= 7]
    s = discharged.copy()
    s.remove_sites(remove)
    return s, {"na_cn": sorted(cn.values()), "removed": len(remove), "kept": len(cn) - len(remove)}


def pick(docs, ref, sg):
    """(doc or None, examined) among the entries with the reference framework: listed space group, else R-3c, else the
    lowest energy above hull."""
    examined, ok = [], []
    for d in sorted(docs, key=lambda d: d.energy_above_hull):
        match = same_framework(d.structure, ref)
        examined.append(
            {
                "material_id": str(d.material_id),
                "spacegroup": d.symmetry.symbol,
                "energy_above_hull": float(d.energy_above_hull),
                "nsites": len(d.structure),
                "same_framework": match,
            }
        )
        if match:
            ok.append(d)
    for want in (sg, "R-3c"):
        hit = [d for d in ok if norm_sg(d.symmetry.symbol) == norm_sg(want)]
        if hit:
            return hit[0], examined
    return (ok[0] if ok else None), examined


def main():
    key = os.environ.get("MP_API_KEY")
    if not key:
        sys.exit("MP_API_KEY is not set")
    t0 = time.time()
    B = pd.read_csv(LIST).set_index("id")
    ref = Structure.from_dict(json.loads((STRUCT_DIR / f"{REFERENCE}.json").read_text(encoding="utf-8")))
    rows, keep = [], {}
    with MPRester(key) as mpr:
        for rid in ROWS:
            r = B.loc[rid]
            rec = {"id": rid, "notes": []}
            chosen = {}
            for end in ("discharge", "charge"):
                docs = mpr.materials.summary.search(formula=integer_formula(r[f"formula_{end}"]), fields=FIELDS)
                d, examined = pick(docs, ref, r[f"sg_{end}"])
                rec[f"examined_{end}"] = examined
                if d is not None:
                    mid = str(d.material_id)
                    keep[mid] = d
                    chosen[end] = d.structure
                    rec[f"mp_{end}"], rec[f"sg_found_{end}"] = mid, d.symmetry.symbol
                    rec[f"source_{end}"] = "materials_project"
                    if norm_sg(d.symmetry.symbol) != norm_sg(r[f"sg_{end}"]):
                        rec["notes"].append(
                            f"{r[f'formula_{end}']}: no {r[f'sg_{end}']} entry; {d.symmetry.symbol} {mid} has the "
                            "NASICON framework of the reference"
                        )
                else:
                    rec[f"mp_{end}"], rec[f"sg_found_{end}"], rec[f"source_{end}"] = None, None, None
                    others = ", ".join(f"{e['material_id']} {e['spacegroup']}" for e in examined) or "none"
                    rec["notes"].append(
                        f"{r[f'formula_{end}']}: no entry with the NASICON framework (examined: {others})"
                    )
            if rec["mp_charge"] is None and "discharge" in chosen and rid == "N02":
                s, info = construct_charged(chosen["discharge"])
                want = Composition(r["formula_charge"]).reduced_composition
                assert s.composition.reduced_composition == want, s.composition
                (STRUCT_DIR / f"{CONSTRUCTED}.json").write_text(json.dumps(s.as_dict()), encoding="utf-8", newline="\n")
                rec.update(mp_charge=CONSTRUCTED, sg_found_charge=None, source_charge="constructed")
                rec["construction"] = info
                rec["notes"].append(
                    f"charged state constructed from {rec['mp_discharge']}: the {info['removed']} Na of the eightfold "
                    f"M2 sites removed, the {info['kept']} of the sixfold M1 sites kept"
                )
            v, how = (None, "")
            if rec["source_discharge"] == "materials_project" and rec["source_charge"] == "materials_project":
                v, how = electrode_voltage(mpr, r["ion"], r["formula_discharge"], rec["mp_discharge"], rec["mp_charge"])
            rec["v_mp_dft_V"], rec["v_mp_dft_from"] = v, how
            rows.append(rec)
            print(rid, rec["mp_discharge"], rec["mp_charge"], v, "; ".join(rec["notes"]), flush=True)
        energies = thermo_energies(mpr, keep)
    for mid, d in keep.items():
        (STRUCT_DIR / f"{mid}.json").write_text(json.dumps(d.structure.as_dict()), encoding="utf-8", newline="\n")
    out = {
        "source": "Materials Project (materials.summary, materials.insertion_electrodes, materials.thermo), CC BY 4.0",
        "retrieved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "reference_framework": REFERENCE,
        "matcher": MATCHER,
        "rows": rows,
        "thermo_energy_per_atom_eV": energies,
        "versions": client_versions(),
        "seconds": time.time() - t0,
    }
    MANIFEST.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

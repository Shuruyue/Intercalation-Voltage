"""Experimental benchmark, steps 1 and 2: Materials Project structures and DFT voltages for the experimental benchmark
(data/benchmark_list.csv, 21 rows: the list of measured voltages and their sources compiled for this work; its notes
were translated to English, every other field is as compiled).

Structures: for each row, the discharged and the charged composition (fractional ones written as integers first:
Na0.5FeO2 -> NaFe2O4) are searched in mpr.materials.summary; only entries in the listed space group are kept
(sg_discharge, sg_charge; compared without underscores, so I41/amd = I4_1/amd), and the lowest energy above hull is
taken. Nothing is substituted when none is found: the cell is left empty with the reason. The per-row notes of the
list add three rules: N01 must be olivine, not maricite (both Pnma; the candidate must match the olivine LiFePO4 of
L05 with Li -> Na, pymatgen StructureMatcher); N03 records whatever space group the Materials Project has when
P4_2/mnm is missing; N04's charged NaFeP2O7 may be P2_1/c when P-1 is missing (noted). N06 and N07 have no space
group for the charged state: the lowest energy above hull of that composition, if the composition exists.

DFT voltage: mpr.materials.insertion_electrodes for the row's ion and elements; the electrode (or adjacent voltage
pair) whose charge and discharge ids are exactly the two structures above; empty when none matches exactly.

    uv run --no-project --python 3.12 --with mp-api --with pandas python calc/benchmark/fetch_structures.py

Needs MP_API_KEY in the environment (never written anywhere). Writes calc/benchmark/structures/<material_id>.json and
calc/benchmark/manifest.json.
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
from pymatgen.analysis.structure_matcher import StructureMatcher  # noqa: E402
from pymatgen.core import Composition  # noqa: E402

from intercalation_voltage.mp_electrodes import _get, client_versions  # noqa: E402

LIST = ROOT / "data" / "benchmark_list.csv"
STRUCT_DIR = HERE / "structures"
MANIFEST = HERE / "manifest.json"
FIELDS = ["material_id", "structure", "energy_above_hull", "symmetry"]
ANY_SG_IF_MISSING = {("N03", "discharge"), ("N03", "charge"), ("N04", "charge")}


def integer_formula(f):
    return Composition(f).get_integer_formula_and_factor()[0]


def norm_sg(sg):
    return str(sg).replace("_", "").replace(" ", "")


def is_olivine(s, ref_li_olivine):
    """True when s (NaFePO4) has the olivine framework of ref (LiFePO4 olivine, Li written as Na)."""
    ref = ref_li_olivine.copy()
    ref.replace_species({"Li": "Na"})
    return StructureMatcher(ltol=0.3, stol=0.5, angle_tol=10, scale=True).fit(s, ref)


def pick(mpr, row, end, cache, ref_olivine=None):
    """(summary doc or None, note) for one end of one row."""
    formula = row[f"formula_{end}"]
    sg = row[f"sg_{end}"] if isinstance(row[f"sg_{end}"], str) else None
    f = integer_formula(formula)
    if f not in cache:
        cache[f] = mpr.materials.summary.search(formula=f, fields=FIELDS)
    hits = cache[f]
    if not hits:
        return None, f"{formula}: composition not in the Materials Project"
    note = ""
    if sg is None:
        cand, note = hits, f"{formula}: no space group in the list; lowest energy above hull of the composition"
    else:
        cand = [d for d in hits if norm_sg(d.symmetry.symbol) == norm_sg(sg)]
        if not cand and (row["id"], end) in ANY_SG_IF_MISSING:
            cand = hits
            note = f"{formula}: no {sg} entry; used the space group the Materials Project has (per the list's note)"
        elif not cand:
            found = sorted({d.symmetry.symbol for d in hits})
            return None, f"{formula}: no {sg} entry (the Materials Project has {', '.join(found)})"
    if row["id"] == "N01" and end == "discharge":
        oliv = [d for d in cand if is_olivine(d.structure, ref_olivine)]
        if not oliv:
            return None, "NaFePO4: no Pnma entry with the olivine framework"
        n_other = len(cand) - len(oliv)
        note = f"olivine chosen by structure match with LiFePO4 (L05); {n_other} other Pnma entries (maricite) left out"
        cand = oliv
    d = min(cand, key=lambda x: x.energy_above_hull)
    if not note and d.symmetry.symbol != sg:
        note = f"{formula}: space group {d.symmetry.symbol}"
    return d, note


def electrode_voltage(mpr, ion, comp_dis, id_dis, id_ch):
    """(average voltage, 'electrode' / 'adj_pair') of the electrode whose two ids are exactly these, else (None, '')."""
    elements = sorted({str(e) for e in Composition(comp_dis).elements})
    fields = ["id_charge", "id_discharge", "average_voltage", "adj_pairs"]
    docs = mpr.materials.insertion_electrodes.search(working_ion=ion, elements=elements, fields=fields)
    for d in docs:
        if str(d.id_discharge) == id_dis and str(d.id_charge) == id_ch:
            return float(d.average_voltage), "electrode"
    for d in docs:
        for a in d.adj_pairs or []:
            if str(_get(a, "id_discharge")) == id_dis and str(_get(a, "id_charge")) == id_ch:
                return float(_get(a, "average_voltage")), "adj_pair"
    return None, ""


def thermo_energies(mpr, ids):
    """Energy per atom (eV, GGA/GGA+U mixing scheme, with the Materials Project corrections) of each material id and
    of the lowest-energy Li and Na metal entries. Used for an extra column: the Materials Project DFT voltage of exactly
    the two structures of a row, which the electrode data has for only a few rows."""
    out = {}
    fields = ["material_id", "energy_per_atom", "thermo_type"]
    for d in mpr.materials.thermo.search(material_ids=sorted(ids), thermo_types=["GGA_GGA+U"], fields=fields):
        out[str(d.material_id)] = float(d.energy_per_atom)
    for el in ("Li", "Na"):
        docs = mpr.materials.thermo.search(formula=el, thermo_types=["GGA_GGA+U"], fields=fields)
        best = min(docs, key=lambda d: d.energy_per_atom)
        out[f"{el}-metal"] = float(best.energy_per_atom)
        out[f"{el}-metal-id"] = str(best.material_id)
    return out


def main():
    key = os.environ.get("MP_API_KEY")
    if not key:
        sys.exit("MP_API_KEY is not set")
    t0 = time.time()
    B = pd.read_csv(LIST)
    STRUCT_DIR.mkdir(parents=True, exist_ok=True)
    rows, cache, keep = [], {}, {}
    with MPRester(key) as mpr:
        l05, _ = pick(mpr, B[B.id == "L05"].iloc[0], "discharge", cache)
        for _, r in B.iterrows():
            rec = {"id": r["id"], "notes": []}
            for end in ("discharge", "charge"):
                d, note = pick(mpr, r, end, cache, l05.structure if l05 else None)
                rec[f"mp_{end}"] = str(d.material_id) if d else None
                rec[f"sg_found_{end}"] = d.symmetry.symbol if d else None
                rec[f"ehull_{end}"] = float(d.energy_above_hull) if d else None
                rec[f"nsites_{end}"] = len(d.structure) if d else None
                if note:
                    rec["notes"].append(note)
                if d:
                    keep[str(d.material_id)] = d
            v, how = (None, "")
            if rec["mp_discharge"] and rec["mp_charge"]:
                v, how = electrode_voltage(mpr, r["ion"], r["formula_discharge"], rec["mp_discharge"], rec["mp_charge"])
            rec["v_mp_dft_V"], rec["v_mp_dft_from"] = v, how
            if rec["mp_discharge"] and rec["mp_charge"] and v is None:
                rec["notes"].append("no Materials Project electrode with exactly these two structures")
            rows.append(rec)
            print(r["id"], rec["mp_discharge"], rec["mp_charge"], v, "; ".join(rec["notes"]), flush=True)
        energies = thermo_energies(mpr, keep)
    for mid, d in keep.items():
        (STRUCT_DIR / f"{mid}.json").write_text(json.dumps(d.structure.as_dict()), encoding="utf-8", newline="\n")
    out = {
        "source": "Materials Project (materials.summary, materials.insertion_electrodes), CC BY 4.0",
        "retrieved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "rows": rows,
        "thermo_energy_per_atom_eV": energies,
        "versions": client_versions(),
        "seconds": time.time() - t0,
    }
    MANIFEST.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

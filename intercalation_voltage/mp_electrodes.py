"""Materials Project lookups shared by calc/pairs_chgnet/fetch_structures.py and calc/closed_loop/fetch_structures.py.

The client (mp-api) is not part of the locked environment; the fetch scripts run in a throw-away one
(``uv run --no-project --with mp-api --with pandas``) and pass in an open MPRester. Only pymatgen is imported here.
"""

from pymatgen.core import Composition

ELECTRODE_FIELDS = [
    "formula_charge",
    "formula_discharge",
    "id_charge",
    "id_discharge",
    "adj_pairs",
    "working_ion",
    "average_voltage",
]
SUMMARY_FIELDS = ["material_id", "structure", "energy_above_hull", "formula_pretty", "nsites", "symmetry"]


def rf(formula):
    return Composition(formula).reduced_formula


def _get(obj, key):
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def electrode_docs(mpr, battery_ids):
    """{battery_id: fields} of the insertion electrodes that exist; one query per id, because the documents do not
    return their battery_id. Attributes are read directly: model_dump() writes material ids in another (alpha) form
    that does not match the summary documents."""
    docs = {}
    for b in battery_ids:
        hits = mpr.materials.insertion_electrodes.search(battery_ids=[b], fields=ELECTRODE_FIELDS)
        if hits:
            docs[b] = {f: getattr(hits[0], f, None) for f in ELECTRODE_FIELDS}
    return docs


def match_electrode(doc, fc, fd):
    """(id_charge, id_discharge) of the electrode or adjacent pair whose reduced formulas are (fc, fd), else None."""
    if doc is None:
        return None
    want = (rf(fc), rf(fd))
    if (rf(doc["formula_charge"]), rf(doc["formula_discharge"])) == want:
        return str(doc["id_charge"]), str(doc["id_discharge"])
    for a in doc.get("adj_pairs") or []:
        if (rf(_get(a, "formula_charge")), rf(_get(a, "formula_discharge"))) == want:
            return str(_get(a, "id_charge")), str(_get(a, "id_discharge"))
    return None


def summary_docs(mpr, material_ids, chunk=200):
    """{material_id: summary document} for the ids that exist."""
    ids, out = sorted(set(material_ids)), {}
    for k in range(0, len(ids), chunk):
        for d in mpr.materials.summary.search(material_ids=ids[k : k + chunk], fields=SUMMARY_FIELDS):
            out[str(d.material_id)] = d
    return out


def client_versions():
    """Versions of the throw-away environment the fetch scripts run in (mp-api is not in the locked one)."""
    import importlib.metadata as md
    import platform

    out = {"python": platform.python_version()}
    for p in ("mp-api", "pymatgen", "emmet-core", "pandas", "numpy"):
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = None
    return out

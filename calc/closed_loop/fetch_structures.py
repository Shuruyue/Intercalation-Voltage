"""Closed loop, step 2: walk each stratum of calc/closed_loop/candidate_pool.csv in order of decreasing predicted
voltage and take the first 4 candidates whose Li electrode (battery_id of the snapshot) is in the Materials Project
with both end structures and a discharged cell of at most 50 atoms. Only the electrode's own structures are used (no
lowest-ehull fallback): the Na version is made from the Li discharged structure, so charged and discharged must share
a framework.

Atom limit: the plan was 20 atoms. Too few green candidates pass it: most are hydrous phosphates and borates whose
2019 electrodes are no longer in the Materials Project, or have 29-48 atoms (among the candidates examined here a
limit of 20 keeps one green_narrow and no green_wide candidate; manifest key with_order_limit_20). The limit of 50
applies to all three strata alike and was set before any energy was computed. GPAW runs only on the smallest of the
12 (the five with at most 29 atoms).

    uv run --no-project --python 3.12 --with mp-api --with pandas python calc/closed_loop/fetch_structures.py

Needs MP_API_KEY in the environment (never written anywhere). Writes calc/closed_loop/structures/<material_id>.json and
calc/closed_loop/manifest.json (accepted candidates and the reason each skipped one was skipped).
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

from intercalation_voltage.mp_electrodes import client_versions, electrode_docs, match_electrode, rf, summary_docs  # noqa: E402,E501

POOL = HERE / "candidate_pool.csv"
STRUCT_DIR = HERE / "structures"
MANIFEST = HERE / "manifest.json"
STRATA = ("green_narrow", "green_wide", "red")
PER_STRATUM, MAX_ATOMS, ORDER_LIMIT, BATCH = 4, 50, 20, 25


def main():
    key = os.environ.get("MP_API_KEY")
    if not key:
        sys.exit("MP_API_KEY is not set")
    t0 = time.time()
    C = pd.read_csv(POOL)
    STRUCT_DIR.mkdir(parents=True, exist_ok=True)
    accepted, examined = {s: [] for s in STRATA}, {s: [] for s in STRATA}
    with MPRester(key) as mpr:
        for s in STRATA:
            ranked = C[C.eligible == s].sort_values("rank")
            for k in range(0, len(ranked), BATCH):
                if len(accepted[s]) >= PER_STRATUM:
                    break
                chunk = ranked.iloc[k : k + BATCH]
                docs = electrode_docs(mpr, sorted(set(chunk.battery_id)))
                ids = {
                    r.id: match_electrode(docs.get(r.battery_id), r.li_charge, r.li_discharge)
                    for r in chunk.itertuples()
                }
                summ = summary_docs(mpr, [m for v in ids.values() if v for m in v])
                for r in chunk.itertuples():
                    if len(accepted[s]) >= PER_STRATUM:
                        break
                    rec = {
                        "id": int(r.id),
                        "rank": int(r.rank),
                        "battery_id": r.battery_id,
                        "na_discharge": r.na_discharge,
                        "formula_charge": r.formula_charge,
                    }
                    m = ids[r.id]
                    if r.battery_id not in docs:
                        rec["skipped"] = "battery_id not in the Materials Project"
                    elif m is None:
                        rec["skipped"] = "no electrode step with these formulas"
                    elif m[0] not in summ or m[1] not in summ:
                        rec["skipped"] = "a material id has no summary document"
                    elif rf(summ[m[0]].structure.composition.formula) != rf(r.li_charge) or rf(
                        summ[m[1]].structure.composition.formula
                    ) != rf(r.li_discharge):
                        rec["skipped"] = "structure formula differs from the reaction"
                    elif summ[m[1]].nsites > MAX_ATOMS:
                        rec["skipped"] = f"discharged cell has {summ[m[1]].nsites} atoms"
                    else:
                        rec.update(
                            mp_charge=m[0],
                            mp_li_discharge=m[1],
                            n_atoms=int(summ[m[1]].nsites),
                            n_atoms_charge=int(summ[m[0]].nsites),
                        )
                        for mid in m:
                            (STRUCT_DIR / f"{mid}.json").write_text(
                                json.dumps(summ[mid].structure.as_dict()), encoding="utf-8", newline="\n"
                            )
                        accepted[s].append(rec)
                    if m and m[1] in summ:
                        rec["n_atoms"] = int(summ[m[1]].nsites)
                    examined[s].append(rec)
            print(f"{s}: {len(accepted[s])} accepted after {len(examined[s])} examined", flush=True)
    out = {
        "source": "Materials Project (materials.insertion_electrodes, materials.summary), CC BY 4.0",
        "retrieved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "rule": f"first {PER_STRATUM} per stratum by predicted voltage; electrode found, both structures, "
        f"discharged cell <= {MAX_ATOMS} atoms",
        "accepted": accepted,
        "with_order_limit_20": {
            s: [r["id"] for r in examined[s] if "skipped" not in r and r["n_atoms"] <= ORDER_LIMIT] for s in STRATA
        },
        "examined": examined,
        "seconds": time.time() - t0,
        "versions": client_versions(),
    }
    MANIFEST.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

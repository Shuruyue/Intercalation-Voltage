"""Li/Na pairs with CHGNet, steps 2 and 3: CHGNet voltages of the 127 matched Li/Na hosts, and the Na - Li gap.

Does a force field that sees the structure get the gap the DFT labels give (Na 0.21 V below Li on average) where the
composition model gives 0.53 V?

    python calc/pairs_chgnet/pairs_chgnet.py trial [--fmax F]   LiCoO2 / O1 CoO2 / Li; at fmax 0.02: 3.45 +- 0.01 V
    python calc/pairs_chgnet/pairs_chgnet.py relax [--fmax F]   every structure of the manifest (resumable)
    python calc/pairs_chgnet/pairs_chgnet.py table [--fmax F]   results/pairs_chgnet/pairs_chgnet[_fmax<F>].csv and
                                                                summary[_fmax<F>].json

Settings: CHGNet 0.4.2 with its default weights (0.3.0), StructOptimizer (FIRE with FrechetCellFilter), cell and atoms
relaxed together, at most 1000 steps, on the GPU when there is one. Li and Na metal: bcc, relaxed the same way. A
structure counts as converged when the optimizer stopped before the step limit.

fmax: the main run uses 0.02 eV/A, the setting of calc/chgnet/chgnet_voltage.json (3.45 V for LiCoO2). The plan
was 0.05, but at 0.05 the O1 CoO2 of the trial stops at +7 % volume instead of swelling +64 % along c (CHGNet has no
van der Waals binding, so that direction is almost flat), and LiCoO2 comes out at 3.50 V, outside the 3.45 +- 0.01 V
check against the main result. The 3.45 V itself contains that swelling, so passing the check means reproducing the
main result, not a better voltage. Both are run; fmax 0.05 writes to files with the suffix _fmax0.05, and the Na - Li
shifts of the two agree within 0.02 V.

Each side of a pair uses its own charged structure, the one that came with its electrode (so the voltage is the one
the DFT label describes). When both sides name the same material the charged state is relaxed once. When the
charged formulas agree but the materials differ, gap_chgnet_shared_host_V repeats the gap with the lower-energy of the
two charged structures for both sides.

Outputs: calc/pairs_chgnet/energies.json (one record per structure, written after each relaxation) and
calc/pairs_chgnet/relaxed/*.cif.
"""

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from pymatgen.core import Composition, Structure  # noqa: E402

from intercalation_voltage import chgnet_relax as cr  # noqa: E402
from intercalation_voltage import provenance  # noqa: E402
from intercalation_voltage import structures as S  # noqa: E402
from intercalation_voltage import uncertainty as un  # noqa: E402

MANIFEST = HERE / "manifest.json"
STRUCT_DIR = HERE / "structures"
OUT = ROOT / "results" / "pairs_chgnet"
PAIRS_CSV = ROOT / "results" / "li_na_pairs.csv"
MAIN_FMAX, MAX_STEPS, DVOL_FLAG = cr.MAIN_FMAX, cr.MAX_STEPS, cr.DVOL_FLAG
FMAX = MAIN_FMAX
SFX = ""
ENERGIES = HERE / "energies.json"
RELAXED = HERE / "relaxed"
SETTINGS = cr.settings(MAIN_FMAX)
TRIAL_TARGET, TRIAL_TOL = 3.4477, 0.01  # calc/chgnet/chgnet_voltage.json cell_relaxed V_Li (O1 CoO2)
METALS = {"Li-bcc": S.li_metal, "Na-bcc": S.na_metal}
avg_voltage = cr.insertion_voltage
optimizer = cr.optimizer


def configure(fmax):
    """Set the force criterion and the file names that go with it."""
    global FMAX, SFX, ENERGIES, RELAXED, SETTINGS
    FMAX = fmax
    SFX = "" if fmax == MAIN_FMAX else f"_fmax{fmax:g}"
    ENERGIES = HERE / f"energies{SFX}.json"
    RELAXED = HERE / f"relaxed{SFX}"
    SETTINGS = cr.settings(fmax)


def load_energies():
    return cr.load_records(ENERGIES, SETTINGS)


def save_energies(d):
    cr.save_records(ENERGIES, d)


def relax_one(opt, name, structure):
    return cr.relax(opt, name, structure, FMAX, RELAXED, MAX_STEPS)


def mp_structure(mid):
    return Structure.from_dict(json.loads((STRUCT_DIR / f"{mid}.json").read_text(encoding="utf-8")))


_COMP = {}


def composition(mid):
    """Composition of the cell that was relaxed (relaxation keeps it)."""
    if mid not in _COMP:
        _COMP[mid] = mp_structure(mid).composition
    return _COMP[mid]


def trial(opt=None):
    """LiCoO2 / O1 CoO2 / Li with these settings, from the Materials Project structures and from the builders."""
    M = json.loads(MANIFEST.read_text(encoding="utf-8"))
    opt = opt or optimizer()[0]
    out = {}
    li = relax_one(opt, "trial-Li-bcc", S.li_metal())
    for label, lco, coo2 in (
        ("materials_project", mp_structure(M["trial"]["LiCoO2"]), mp_structure(M["trial"]["CoO2-O1"])),
        ("builders", S.licoo2(), S.coo2_o1()),
    ):
        a, b = relax_one(opt, f"trial-{label}-LiCoO2", lco), relax_one(opt, f"trial-{label}-CoO2-O1", coo2)
        V = avg_voltage(a["E_total_eV"], lco.composition, b["E_total_eV"], coo2.composition, li["E_per_atom_eV"], "Li")
        out[label] = {"V_Li": V, "ok": bool(abs(V - TRIAL_TARGET) <= TRIAL_TOL), "LiCoO2": a, "CoO2-O1": b}
        print(f"trial {label}: V = {V:.4f} V ({'OK' if out[label]['ok'] else 'outside +-0.01'})", flush=True)
    out["Li-bcc"] = li
    out["target"], out["tol"] = TRIAL_TARGET, TRIAL_TOL
    out["mp_ids"] = M["trial"]
    return out


def load_main_trial():
    f = HERE / "energies.json"
    d = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    if "trial" not in d:
        sys.exit("run the trial at the main fmax first")
    return d["trial"]


def needed(M):
    ids = {it[f"{s}_{e}_id"] for it in M["pairs"] for s in ("na", "li") for e in ("charged", "discharged")}
    ids.discard(None)
    return sorted(ids, key=lambda m: (M["materials"][m]["nsites"], m))


def cmd_trial():
    opt, version, device = optimizer()
    E = load_energies()
    E["trial"] = trial(opt)
    E["trial"]["device"], E["trial"]["chgnet_model"] = device, version
    save_energies(E)
    if FMAX == MAIN_FMAX and not (E["trial"]["materials_project"]["ok"] or E["trial"]["builders"]["ok"]):
        sys.exit("trial voltage outside 3.45 +- 0.01 V: stop and check the settings")


def cmd_relax():
    M = json.loads(MANIFEST.read_text(encoding="utf-8"))
    E = load_energies()
    if "trial" not in E:
        sys.exit("run the trial first")
    main = load_main_trial()
    if not (main["materials_project"]["ok"] or main["builders"]["ok"]):
        sys.exit("the trial at the main fmax must pass first")
    opt, version, device = optimizer()
    E["chgnet_model"], E["device"] = version, device
    E["versions"] = provenance.versions(chgnet_model=version)
    todo = list(METALS) + needed(M)
    t0 = time.time()
    for k, mid in enumerate(todo):
        if mid in E["records"]:
            continue
        s = METALS[mid]() if mid in METALS else mp_structure(mid)
        E["records"][mid] = relax_one(opt, mid, s)
        save_energies(E)
        r = E["records"][mid]
        print(
            f"[{k + 1}/{len(todo)}] {mid} {r['formula']} n={r['n_atoms']} steps={r.get('steps')} "
            f"conv={r['converged']} dV={r.get('dvol_pct', float('nan')):.1f}% {r['seconds']:.0f}s "
            f"(total {time.time() - t0:.0f}s)",
            flush=True,
        )


def side_voltage(recs, ids, e_ion, side, ch_key=None):
    """Voltage of one side of a pair; ch_key names the charged structure to use (default: the side's own)."""
    ion = {"li": "Li", "na": "Na"}[side]
    ch_key = ch_key or f"{side}_charged"
    dis, ch = recs[f"{side}_discharged"], recs[ch_key]
    if dis is None or ch is None or "error" in dis or "error" in ch:
        return None
    cd, cc = composition(ids[f"{side}_discharged"]), composition(ids[ch_key])
    return avg_voltage(dis["E_total_eV"], cd, ch["E_total_eV"], cc, e_ion[ion], ion)


def cmd_table():
    M = json.loads(MANIFEST.read_text(encoding="utf-8"))
    E = load_energies()
    R = E["records"]
    P = pd.read_csv(PAIRS_CSV)
    e_ion = {"Li": R["Li-bcc"]["E_per_atom_eV"], "Na": R["Na-bcc"]["E_per_atom_eV"]}
    rows = []
    for it, p in zip(M["pairs"], P.itertuples(), strict=True):
        ids = {f"{s}_{e}": it[f"{s}_{e}_id"] for s in ("na", "li") for e in ("charged", "discharged")}
        routes = {k: it[f"{k}_route"] for k in ids}
        recs = {k: R.get(v) for k, v in ids.items()}
        notes = [it["note"]] if it["note"] else []
        ok = all(r is not None and r.get("converged") for r in recs.values())
        for k, r in recs.items():
            if r is None:
                notes.append(f"{k} not relaxed")
            elif "error" in r:
                notes.append(f"{k} failed: {r['error']}")
            elif not r["converged"]:
                notes.append(f"{k} not converged in {MAX_STEPS} steps")
            elif abs(r["dvol_pct"]) > DVOL_FLAG:
                notes.append(f"{k} volume changed {r['dvol_pct']:+.0f} % (possibly another phase)")
        if ids["na_charged"] != ids["li_charged"]:
            notes.append(f"Li side uses its own charged structure {ids['li_charged']}")

        v_li, v_na = side_voltage(recs, ids, e_ion, "li"), side_voltage(recs, ids, e_ion, "na")
        same_formula = (
            Composition(it["na_charged_formula"]).reduced_formula
            == Composition(it["li_charged_formula"]).reduced_formula
        )
        gap_shared = None
        if same_formula and v_li is not None and v_na is not None:
            if ids["na_charged"] == ids["li_charged"]:
                gap_shared = v_na - v_li
            else:
                lower = min(("na_charged", "li_charged"), key=lambda k: recs[k]["E_per_atom_eV"])
                gap_shared = side_voltage(recs, ids, e_ion, "na", lower) - side_voltage(recs, ids, e_ion, "li", lower)
        route_vals = set(routes.values())
        source = (
            route_vals.pop()
            if len(route_vals) == 1
            else "mixed(" + ",".join(f"{k}={v}" for k, v in routes.items() if v != "battery_id") + ")"
        )
        rows.append(
            {
                "pair": int(p.Index),
                "host_charged": p.na_charged,
                "li_discharged": p.li,
                "na_discharged": p.na,
                "mp_charged": ids["na_charged"],
                "mp_charged_li": ids["li_charged"],
                "mp_li": ids["li_discharged"],
                "mp_na": ids["na_discharged"],
                "source": source,
                "v_dft_li_V": p.v_li,
                "v_dft_na_V": p.v_na,
                "v_chgnet_li_V": v_li,
                "v_chgnet_na_V": v_na,
                "v_model_li_oof_V": p.pred_li_oof,
                "v_model_na_V": p.pred_na,
                "gap_dft_V": p.v_na - p.v_li,
                "gap_chgnet_V": (v_na - v_li) if (v_li is not None and v_na is not None) else None,
                "gap_model_V": p.pred_na - p.v_li,
                "gap_chgnet_shared_host_V": gap_shared,
                "dvol_li_pct": recs["li_discharged"].get("dvol_pct") if recs["li_discharged"] else None,
                "dvol_na_pct": recs["na_discharged"].get("dvol_pct") if recs["na_discharged"] else None,
                "dvol_ch_pct": recs["na_charged"].get("dvol_pct") if recs["na_charged"] else None,
                "dvol_ch_li_pct": recs["li_charged"].get("dvol_pct") if recs["li_charged"] else None,
                "converged": bool(ok),
                "note": "; ".join(notes),
            }
        )
    T = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    T.to_csv(OUT / f"pairs_chgnet{SFX}.csv", index=False, lineterminator="\n")
    done = T[T.converged & T.gap_chgnet_V.notna()]
    big = done[["dvol_li_pct", "dvol_na_pct", "dvol_ch_pct", "dvol_ch_li_pct"]].abs().max(axis=1) > DVOL_FLAG

    def boot_ci(x):
        lo, hi = un.ci(un.boot_rows(np.asarray(x, float), np.mean, np.random.default_rng(un.SEED)))
        return [lo, hi]

    def stats(df):
        if not len(df):
            return None
        return {
            "n": int(len(df)),
            "gap_dft_mean_V": float(df.gap_dft_V.mean()),
            "gap_chgnet_mean_V": float(df.gap_chgnet_V.mean()),
            "gap_model_mean_V": float(df.gap_model_V.mean()),
            "gap_chgnet_shared_host_mean_V": float(df.gap_chgnet_shared_host_V.dropna().mean())
            if df.gap_chgnet_shared_host_V.notna().any()
            else None,
            "mae_gap_chgnet_vs_dft_V": float((df.gap_chgnet_V - df.gap_dft_V).abs().mean()),
            "mae_gap_model_vs_dft_V": float((df.gap_model_V - df.gap_dft_V).abs().mean()),
            "mae_v_chgnet_li_vs_dft_V": float((df.v_chgnet_li_V - df.v_dft_li_V).abs().mean()),
            "mae_v_chgnet_na_vs_dft_V": float((df.v_chgnet_na_V - df.v_dft_na_V).abs().mean()),
            "bias_v_chgnet_li_V": float((df.v_chgnet_li_V - df.v_dft_li_V).mean()),
            "bias_v_chgnet_na_V": float((df.v_chgnet_na_V - df.v_dft_na_V).mean()),
            "frac_na_lower_dft": float((df.gap_dft_V < 0).mean()),
            "frac_na_lower_chgnet": float((df.gap_chgnet_V < 0).mean()),
            "spearman_gap_chgnet_dft": float(df.gap_chgnet_V.corr(df.gap_dft_V, method="spearman")),
            "gap_chgnet_minus_dft_mean_V": float((df.gap_chgnet_V - df.gap_dft_V).mean()),
            "gap_chgnet_minus_dft_ci95_V": boot_ci(df.gap_chgnet_V - df.gap_dft_V),
            "gap_model_minus_dft_mean_V": float((df.gap_model_V - df.gap_dft_V).mean()),
            "gap_model_minus_dft_ci95_V": boot_ci(df.gap_model_V - df.gap_dft_V),
            "ci_note": "paired bootstrap over the pairs, 2,000 resamples, seed 0, percentiles 2.5 and 97.5",
        }

    summary = {
        "what": "Li/Na pairs with CHGNet: CHGNet voltages of the matched Li/Na hosts",
        "settings": SETTINGS,
        "trial": {k: E["trial"][k]["V_Li"] for k in ("materials_project", "builders")},
        "trial_mp_ids": E["trial"]["mp_ids"],
        "metals_eV_per_atom": e_ion,
        "n_pairs": int(len(T)),
        "n_complete": int(len(done)),
        "n_structures": int(sum(1 for k in R if k not in METALS)),
        "routes": {
            k: int(v)
            for k, v in pd.Series(
                [it[f"{s}_{e}_route"] for it in M["pairs"] for s in ("na", "li") for e in ("charged", "discharged")]
            )
            .value_counts()
            .items()
        },
        "all_complete": stats(done),
        "complete_without_volume_flag": stats(done[~big]),
        "all_four_from_battery_id": stats(done[done.source == "battery_id"]),
        "device": E.get("device"),
        "structures_retrieved_utc": M["retrieved_utc"],
        "versions": provenance.versions(chgnet_model=E.get("chgnet_model")),
        "commit": provenance.commit(),
        "finished_utc": provenance.now(),
        "relax_seconds_total": float(sum(r["seconds"] for r in R.values())),
    }
    with open(OUT / f"summary{SFX}.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=1)
    print(
        json.dumps(
            {
                k: summary[k]
                for k in (
                    "n_pairs",
                    "n_complete",
                    "all_complete",
                    "complete_without_volume_flag",
                    "all_four_from_battery_id",
                )
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["trial", "relax", "table"])
    ap.add_argument("--fmax", type=float, default=MAIN_FMAX)
    a = ap.parse_args()
    configure(a.fmax)
    {"trial": cmd_trial, "relax": cmd_relax, "table": cmd_table}[a.step]()

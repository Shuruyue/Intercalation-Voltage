"""CHGNet relaxations and insertion voltages shared by calc/pairs_chgnet, calc/closed_loop and calc/benchmark.

CHGNet and torch are imported on use, so this module can be imported where they are not installed (the table steps).
"""

import hashlib
import json
import time

import numpy as np
from pymatgen.core import Composition

MAX_STEPS = 1000
MAIN_FMAX = 0.02  # eV/A; the setting of calc/chgnet/chgnet_voltage.json
DVOL_FLAG = 15.0  # percent volume change that marks a relaxation as suspicious (possibly another phase)


def settings(fmax, max_steps=MAX_STEPS):
    return {
        "fmax_eV_per_A": fmax,
        "max_steps": max_steps,
        "relax_cell": True,
        "optimizer": "FIRE",
        "ase_filter": "FrechetCellFilter",
    }


def settings_key(s):
    return hashlib.sha256(json.dumps(s, sort_keys=True).encode()).hexdigest()[:16]


def insertion_voltage(E_dis, comp_dis, E_ch, comp_ch, E_ion, ion):
    """Average voltage between a charged and a discharged cell of the same host.

    E_dis, E_ch: total energy of each relaxed cell (eV); comp_dis, comp_ch: their compositions; E_ion: energy of the
    metal per atom (eV). The charged cell is scaled to the amount of host in the discharged one.
    """
    host_dis = Composition({e: a for e, a in comp_dis.items() if e.symbol != ion})
    host_ch = Composition({e: a for e, a in comp_ch.items() if e.symbol != ion})
    assert host_dis.reduced_formula == host_ch.reduced_formula, "not the same host"
    f = host_dis.num_atoms / host_ch.num_atoms
    dx = comp_dis[ion] - f * comp_ch[ion]  # ions inserted
    return -(E_dis - f * E_ch - dx * E_ion) / dx


def optimizer(threads=4):
    """(StructOptimizer on the GPU when there is one, CHGNet weights version, device)."""
    import torch
    from chgnet.model import CHGNet, StructOptimizer

    torch.set_num_threads(threads)
    model = CHGNet.load(verbose=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return StructOptimizer(model=model, use_device=device), model.version, device


def relax(opt, name, structure, fmax, cif_dir=None, max_steps=MAX_STEPS):
    """Relax cell and atoms; returns a record (energies, steps, convergence, volumes) and writes <cif_dir>/<name>.cif.

    Converged = the optimizer stopped before the step limit. A failure returns a record with "error" instead.
    """
    t0 = time.time()
    try:
        r = opt.relax(structure, fmax=fmax, steps=max_steps, relax_cell=True, verbose=False)
    except Exception as e:  # noqa: BLE001 - one failure must not stop a batch; the reason is stored
        return {
            "material_id": name,
            "formula": structure.composition.reduced_formula,
            "n_atoms": len(structure),
            "error": f"{type(e).__name__}: {e}",
            "converged": False,
            "seconds": time.time() - t0,
        }
    fs, tr = r["final_structure"], r["trajectory"]
    steps = len(tr.energies) - 2  # the observer records the start, every step, and once more at the end
    E = float(tr.energies[-1])
    rec = {
        "material_id": name,
        "formula": fs.composition.reduced_formula,
        "n_atoms": len(fs),
        "E_total_eV": E,
        "E_per_atom_eV": E / len(fs),
        "steps": steps,
        "converged": bool(steps < max_steps and np.isfinite(E)),
        "fmax_final_eV_per_A": float(np.linalg.norm(np.asarray(tr.forces[-1]), axis=1).max()),
        "volume_start_A3": float(structure.volume),
        "volume_end_A3": float(fs.volume),
        "dvol_pct": float(100 * (fs.volume - structure.volume) / structure.volume),
        "seconds": time.time() - t0,
    }
    if cif_dir is not None:
        cif_dir.mkdir(parents=True, exist_ok=True)
        if "magmom" in fs.site_properties:
            fs.remove_site_property("magmom")
        fs.to(filename=str(cif_dir / f"{name}.cif"))
    return rec


def load_records(path, s):
    """The energies file at path if it was written with settings s, else an empty one."""
    if path.exists():
        d = json.loads(path.read_text(encoding="utf-8"))
        if d.get("settings_key") == settings_key(s):
            return d
    return {"settings": s, "settings_key": settings_key(s), "records": {}}


def save_records(path, d, tries=20):
    """Write through a temporary file and rename it over the old one. On Windows the rename fails while another
    process has the file open (a reader, an antivirus scan): retry for a few seconds instead of losing the run."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=1), encoding="utf-8", newline="\n")
    for k in range(tries):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if k == tries - 1:
                raise
            time.sleep(0.25)

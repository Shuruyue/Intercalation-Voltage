"""Closed loop, GPAW step: PBE+U energy of one CHGNet-relaxed structure of the closed loop (runs on Linux / WSL).

    OMP_NUM_THREADS=1 GPAW_MPI_BACKEND=cgpaw mpiexec -n 8 python calc/closed_loop/dft_closed_loop.py <key> [--mode M]
    (or bash calc/closed_loop/run_dft.sh -n 8 <key> ...: a queue that skips finished keys)

<key> is a structure of calc/closed_loop/relaxed/<key>.cif (the CHGNet relaxation at fmax 0.02), e.g. mp-27743 or
mp-752483-Na, or Na-bcc. Settings, as close to calc/dft/dft_voltage.py as a new material allows:
  PBE, PAW (gpaw-data 1.0.1), plane waves 520 eV, Gamma-centred k-point meshes of density 3.5 points per 1/A (the
  9x9x6 mesh of O1 CoO2 in calc/dft; 4.74 for metals, the 12x12x12 of Li), fixed at the start structure so that the
  energies along one relaxation stay comparable, Fermi-Dirac 0.05 eV (0.1 eV for metals), SCF energy convergence
  1e-5 eV. Spin-polarised and ferromagnetic at the start: 5 muB on each transition-metal atom,
  0.6 muB on the others (metals: not spin-polarised). Dudarev U_eff on the d shell, Materials Project values,
  only in compounds that contain O or F: Co 3.32, Cr 3.7, Fe 5.3, Mn 3.9, Mo 4.38, Ni 6.2, V 3.25, W 6.2 eV.
  relax : atoms and cell together (FrechetCellFilter, BFGS) to fmax 0.05 eV/A, at most --steps steps (default 60).
          Pulay stress: at 520 eV the GPAW PAW setups are far from converged in absolute energy (BiF5 moves 72 meV/atom
          from 520 to 800 eV, although the voltage moves 5 mV), and the analytic stress, taken at a fixed number of
          plane waves, misses the volume dependence of the basis: on BiF5 it reads ~0 where finite differences of the
          energy at fixed cutoff give -0.033 eV/A^3 (-0.020 at 800 eV, -0.023 at 1000 eV). Relaxed with it, the cells
          shrank while the energy rose (K2CoF6: -39.454 eV at step 3, -39.238 eV at the end). So the stress carries
          GPAW's Pulay correction, PW(520, dedecut='estimate'), which only the older code path of GPAW 26.7
          (gpaw.old) applies (the default path ignores it); with it the stress on BiF5 reads -0.026 eV/A^3.
          That path restarts the SCF whenever the cell changes: each step starts from the moments of the last step,
          and the energy of every step is stored (step_energies_eV), since DFT+U has more than one SCF solution.
          calc/dft kept the experimental lattice because PBE has no van der Waals binding for layered CoO2; these are
          new compounds without a measured lattice, and CHGNet changed some volumes by 15-23 %, so the cell is relaxed.
  single: one SCF at the CHGNet structure.
The energy at the start structure is stored in both modes (E_start_eV). Writes calc/closed_loop/dft/<key>.json, the GPAW
text output gpaw_<key>.txt, the BFGS log relax_<key>.log and the trajectory relax_<key>.traj in calc/closed_loop/dft/.
"""

import argparse
import json
import platform
import time
from pathlib import Path

import ase
import gpaw
import numpy as np
from ase.calculators.calculator import kptdensity2monkhorstpack
from ase.filters import FrechetCellFilter
from ase.io import read
from ase.optimize import BFGS
from gpaw import FermiDirac
from gpaw.mpi import world
from gpaw.old.calculator import GPAW
from gpaw.old.wavefunctions.pw import PW

HERE = Path(__file__).resolve().parent
OUT = HERE / "dft"
U_MP = {"Co": 3.32, "Cr": 3.7, "Fe": 5.3, "Mn": 3.9, "Mo": 4.38, "Ni": 6.2, "V": 3.25, "W": 6.2}
TM = {"Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Mo", "W", "Nb", "Ru", "Rh", "Pd", "Ag"}
METALS = {"Na-bcc", "Li-bcc"}
ECUT, FMAX = 520.0, 0.05
K_DENSITY, K_DENSITY_METAL = 3.5, 4.74


def kmesh(atoms, key):
    return [
        int(k) for k in kptdensity2monkhorstpack(atoms, K_DENSITY_METAL if key in METALS else K_DENSITY, even=False)
    ]


def setup(atoms, key, mesh=None):
    sym = set(atoms.get_chemical_symbols())
    metal = key in METALS
    u = {el: U_MP[el] for el in sym & set(U_MP)} if (sym & {"O", "F"}) and not metal else {}
    if not metal:
        atoms.set_initial_magnetic_moments([5.0 if s in TM else 0.6 for s in atoms.get_chemical_symbols()])
    calc = GPAW(
        mode=PW(ECUT, dedecut="estimate"),
        xc="PBE",
        kpts={"size": mesh or kmesh(atoms, key), "gamma": True},
        occupations=FermiDirac(0.1 if metal else 0.05),
        spinpol=not metal,
        setups={el: f":d,{v}" for el, v in u.items()} or "paw",
        convergence={"energy": 1e-5},
        txt=str(OUT / f"gpaw_{key}.txt"),
    )
    return calc, u, metal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("key")
    ap.add_argument("--mode", choices=["relax", "single"], default="relax")
    ap.add_argument("--steps", type=int, default=60)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    atoms = read(HERE / "relaxed" / f"{a.key}.cif")
    mesh = kmesh(atoms, a.key)
    atoms.calc, u, metal = setup(atoms, a.key, mesh)
    t0 = time.time()
    e_start = float(atoms.get_potential_energy())
    t_scf = time.time() - t0
    steps, converged, step_energies = 0, None, [e_start]
    if a.mode == "relax":
        opt = BFGS(
            FrechetCellFilter(atoms),
            logfile=str(OUT / f"relax_{a.key}.log"),
            trajectory=str(OUT / f"relax_{a.key}.traj"),
        )
        # energy after every step (cached, no extra SCF): DFT+U can jump between SCF solutions during a relaxation
        opt.attach(lambda: step_energies.append(float(atoms.get_potential_energy())))
        if not metal:
            # the old code path restarts the SCF from the initial moments whenever the cell changes; starting each step
            # from the moments of the last one keeps the relaxation in one spin state (and the SCF shorter)
            opt.attach(lambda: atoms.set_initial_magnetic_moments(atoms.get_magnetic_moments()))
        converged = bool(opt.run(fmax=FMAX, steps=a.steps))
        steps = opt.nsteps
    e = float(atoms.get_potential_energy())
    forces = atoms.get_forces()
    res = {
        "key": a.key,
        "mode": a.mode,
        "formula": atoms.get_chemical_formula(),
        "n_atoms": len(atoms),
        "E_start_eV": e_start,
        "E_total_eV": e,
        "E_per_atom_eV": e / len(atoms),
        "relax_steps": steps,
        "relax_converged": converged,
        "step_energies_eV": step_energies[1:] if a.mode == "relax" else [],
        "fmax_final_eV_per_A": float((forces**2).sum(axis=1).max() ** 0.5),
        "volume_start_A3": float(read(HERE / "relaxed" / f"{a.key}.cif").get_volume()),
        "volume_A3": float(atoms.get_volume()),
        "cell": atoms.cell.tolist(),
        "positions_A": atoms.get_positions().tolist(),
        "symbols": atoms.get_chemical_symbols(),
        "magmom": None if metal else float(atoms.get_magnetic_moment()),
        "U_eV": u,
        "ecut_eV": ECUT,
        "pulay_correction": "dedecut=estimate (gpaw.old)",
        "kmesh": mesh,
        "k_density_per_inv_A": K_DENSITY_METAL if metal else K_DENSITY,
        "n_irreducible_k": int(len(atoms.calc.get_ibz_k_points())),
        "spinpol": not metal,
        "mpi_ranks": world.size,
        "first_scf_minutes": t_scf / 60,
        "minutes": (time.time() - t0) / 60,
        "gpaw_version": gpaw.__version__,
        "versions": {
            "python": platform.python_version(),
            "gpaw": gpaw.__version__,
            "ase": ase.__version__,
            "numpy": np.__version__,
        },
        "gpaw_setups": "gpaw-data 1.0.1",
    }
    if world.rank == 0:
        (OUT / f"{a.key}.json").write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
        print(json.dumps({k: v for k, v in res.items() if k not in ("positions_A", "symbols", "cell")}), flush=True)


if __name__ == "__main__":
    main()

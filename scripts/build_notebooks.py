"""Write the six notebooks of notebooks/ (and run them, with --execute, so that they are stored with their output).

Each notebook recomputes one set of published numbers from the repository and ends with assert cells that fail when
a number no longer matches the published value. They are written for Google Colab (the first code cell clones the
repository and installs the pinned packages) and also run from a local checkout.

Usage: python scripts/build_notebooks.py [--execute]
"""

import argparse
import time

import _path  # noqa: F401
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

from intercalation_voltage import paths

NB_DIR = paths.ROOT / "notebooks"
REPO = "Shuruyue/Intercalation-Voltage"
PACKAGES = ["pymatgen==2026.10.24", "matminer==0.10.1", "scikit-learn==1.9.1", "chgnet==0.4.2"]


def colab_badge(name):
    url = f"https://colab.research.google.com/github/{REPO.lower()}/blob/main/notebooks/{name}.ipynb"
    return f"[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)]({url})"


SETUP = f"""# Setup. On Colab: clone the repository and install the package versions the results were made with.
# Locally: run from the repository root with the environment of requirements-lock.txt.
import os
import subprocess
import sys

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    if not os.path.isdir("Intercalation-Voltage"):
        subprocess.run(["git", "clone", "-q", "https://github.com/{REPO}"], check=True)
    os.chdir("Intercalation-Voltage")
    pins = [{", ".join(repr(p) for p in PACKAGES)}]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pins], check=True)
elif os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")
sys.path.insert(0, os.getcwd())"""

FEATURES = """# data/features.npz is not in the repository (7 MB): if it is missing, make it from data/clean.csv
from intercalation_voltage import data as dt
from intercalation_voltage import paths

if not paths.FEATURES.exists():
    dt.build_features()
d = dt.load()
X, y, ion, group = d["X"], d["y"], d["ion"], d["group"]
li, na = ion == "Li", ion == "Na"
print(X.shape, "Li", li.sum(), "Na", na.sum())"""


def header(name, title, computes, inputs, minutes):
    return new_markdown_cell(
        f"# {title}\n\n{colab_badge(name)}\n\n"
        f"**Computes:** {computes}\n\n**Input:** {inputs}\n\n"
        f"**Run time:** {minutes}. The last cell checks every number against the published value and fails if one "
        "differs."
    )


def nb_voltage():
    name = "voltage"
    return name, [
        header(
            name,
            "Three energies, one number: the voltage of LiCoO2",
            "the PBE+U average voltage of LiCoO2 from three stored GPAW energies (3.88 V), and CHGNet computed "
            "here: 3.52 V at the same fixed lattices and O1 CoO2 as the DFT, 3.45 V with free cells.",
            "the GPAW output in `calc/dft/output/` (JSON); CHGNet runs here",
            "about 2 minutes (CHGNet on a CPU)",
        ),
        new_code_cell(SETUP),
        new_markdown_cell(
            "## DFT (stored output)\n\nGPAW does not run on Colab in reasonable time. The energies were made in "
            "Linux (WSL) with\n\n```bash\ncd calc/dft/output\npython ../dft_voltage.py LiCoO2 3.32\n"
            "python ../dft_voltage.py CoO2-O1 3.32\npython ../dft_voltage.py Li 0\n```\n\n"
            "(PBE+U, U(Co) = 3.32 eV, plane waves 520 eV, experimental lattices, atoms relaxed). "
            "Per formula unit, e V = E(CoO2) + E(Li) - E(LiCoO2)."
        ),
        new_code_cell(
            "from intercalation_voltage import voltage as vt\n\n"
            "R = vt.load_dft()\n"
            "E = {tag: R[(tag, U, 520, 0)]['E_total_eV'] for tag, U in "
            "[('LiCoO2', vt.U_CO), ('CoO2-O1', vt.U_CO), ('Li', 0.0)]}\n"
            "for k, v in E.items():\n    print(f'E({k}) = {v:.6f} eV')\n"
            "V_dft = vt.average_voltage(E['CoO2-O1'], E['Li'], E['LiCoO2'])\n"
            "print(f'V (PBE+U, O1 CoO2) = {V_dft:.4f} V')"
        ),
        new_markdown_cell(
            "## CHGNet (computed here)\n\nFirst the comparison with the DFT above: the same experimental lattices, "
            "kept fixed, the same O1 CoO2, atoms relaxed with CHGNet 0.4.2 to fmax 0.02 eV/A "
            "(`calc/chgnet/chgnet_voltage.py`)."
        ),
        new_code_cell(
            "import sys\n\nsys.path.insert(0, 'calc/chgnet')\n"
            "import chgnet_voltage as cv\n"
            "from chgnet.model import CHGNet, StructOptimizer\n\n"
            "from intercalation_voltage import structures as S\n\n"
            "opt = StructOptimizer(model=CHGNet.load(verbose=False), use_device='cpu')\n"
            "Vf = cv.voltages({n: cv.relax(opt, S.BUILDERS[n](), False) for n in cv.NAMES})\n"
            "print(f\"fixed lattices, O1 CoO2: V_Li (CHGNet) = {Vf['V_Li_O1']:.4f} V\")"
        ),
        new_markdown_cell(
            "Then with the cells free as well. CHGNet has no van der Waals binding, so the O1 cell swells along c, "
            "becomes the lower of the two stackings and lowers the voltage; that swelling is part of the 3.45 V."
        ),
        new_code_cell(
            "Vc = cv.voltages({n: cv.relax(opt, S.BUILDERS[n](), True) for n in cv.NAMES})\n"
            "print(f\"free cells: lower CoO2 stacking {Vc['CoO2_ground']}; V_Li (CHGNet) = {Vc['V_Li']:.4f} V\")"
        ),
        new_markdown_cell(
            "## Optional: the Materials Project structure\n\nWith a Materials Project API key in Colab Secrets "
            "(`MP_API_KEY`, key icon on the left), this cell downloads the LiCoO2 (R-3m) structure and compares its "
            "lattice with the experimental one used above. Without a key it is skipped. The key is never written "
            "into the notebook."
        ),
        new_code_cell(
            "key = None\n"
            "if IN_COLAB:\n"
            "    from google.colab import userdata\n\n"
            "    try:\n        key = userdata.get('MP_API_KEY')\n    except Exception:\n        key = None\n"
            "else:\n    key = os.environ.get('MP_API_KEY')\n"
            "try:\n"
            "    if key and IN_COLAB:\n"
            "        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'mp-api'], check=True)\n"
            "    from mp_api.client import MPRester\n"
            "except ImportError:\n    key = None\n"
            "if key:\n"
            "    with MPRester(key) as mpr:\n"
            "        fields = ['material_id', 'structure', 'energy_above_hull', 'symmetry']\n"
            "        docs = mpr.materials.summary.search(formula='LiCoO2', fields=fields)\n"
            "    r3m = [x for x in docs if x.symmetry.symbol == 'R-3m']\n"
            "    d = min(r3m, key=lambda x: x.energy_above_hull)\n"
            "    conv = d.structure.to_conventional()\n"
            "    print(d.material_id, f'a = {conv.lattice.a:.4f} A, c = {conv.lattice.c:.4f} A (GGA+U relaxed)')\n"
            "    print('experimental: a = 2.8156 A, c = 14.0542 A')\n"
            "else:\n    print('no Materials Project key (or no mp-api): skipped')"
        ),
        new_code_cell(
            "# checks against the published values\n"
            "assert abs(V_dft - 3.88) <= 0.01, V_dft\n"
            "assert abs(Vf['V_Li_O1'] - 3.52) <= 0.01, Vf['V_Li_O1']\n"
            "assert abs(Vc['V_Li'] - 3.45) <= 0.01, Vc['V_Li']\n"
            "print('all checks pass')"
        ),
    ]


def nb_data():
    name = "data_cleaning"
    return name, [
        header(
            name,
            "Where the data comes from: 5,133 to 3,430 reactions",
            "the row counts after each cleaning step (5,133 -> 4,965 -> 4,297 -> 3,430) and the number of reactions "
            "per working ion.",
            "the Materials Project snapshot of 2019-12-03, `data/mp_insertion_electrodes_2019-12-03.csv` (read only)",
            "about 1 minute",
        ),
        new_code_cell(SETUP),
        new_markdown_cell(
            "## Cleaning\n\nKeep 0 < V <= 6 V; keep reactions whose two end members are at most 0.2 eV/atom above "
            "the convex hull; polymorphs with the same charged and discharged compositions and ion cannot be told "
            "apart by composition, so they become one row with the median voltage (`intercalation_voltage/data.py`)."
        ),
        new_code_cell(
            "import json\n\nimport numpy as np\nimport pandas as pd\n\n"
            "from intercalation_voltage import data as dt\nfrom intercalation_voltage import paths\n\n"
            "raw = pd.read_csv(paths.RAW_CSV, index_col=0)\n"
            "agg, log = dt.clean(raw)\n"
            "X = dt.featurize(agg)\n"
            "ok = np.isfinite(X).all(axis=1)\n"
            "log['dropped_nonfinite'] = int((~ok).sum())\n"
            "log['final_rows'] = int(ok.sum())\n"
            "per_ion = {k: int(v) for k, v in agg[ok].working_ion.value_counts().items()}\n"
            "for k in ['raw_rows', 'after_voltage_filter', 'after_stability_filter', 'unique_steps', 'final_rows']:\n"
            "    print(f'{k:24s} {log[k]:6d}')\nprint(per_ion)"
        ),
        new_code_cell(
            "# checks against the published values and results/data_log.json\n"
            "stored = json.loads(paths.result('data_log.json').read_text(encoding='utf-8'))\n"
            "counts = [log['raw_rows'], log['after_voltage_filter'], log['after_stability_filter'], "
            "log['final_rows']]\n"
            "assert counts == [5133, 4965, 4297, 3430], counts\n"
            "assert counts == [stored[k] for k in ['raw_rows', 'after_voltage_filter', 'after_stability_filter', "
            "'final_rows']]\n"
            "assert per_ion == stored['per_ion'], per_ion\n"
            "print('all checks pass')"
        ),
    ]


def nb_features():
    name = "features"
    return name, [
        header(
            name,
            "A material as numbers: 266 per reaction",
            "the 266 composition features of every reaction: 132 Magpie statistics of the discharged composition, "
            "132 of the charged one, and two ion terms.",
            "`data/clean.csv`",
            "about 1 minute",
        ),
        new_code_cell(SETUP),
        new_code_cell(
            "import numpy as np\nimport pandas as pd\n\n"
            "from intercalation_voltage import data as dt\nfrom intercalation_voltage import features as ft\n"
            "from intercalation_voltage import paths\n\n"
            "clean = pd.read_csv(paths.CLEAN_CSV)\n"
            "X = dt.featurize(clean)\nnames = ft.feature_names()\n"
            "print(X.shape)\n"
            "i = int(np.where(clean.formula_discharge == 'LiCoO2')[0][0])  # Li0.5CoO2 -> LiCoO2\n"
            "print(clean.formula_charge[i], '->', clean.formula_discharge[i])\n"
            "for k in [0, 1, 132, 264, 265]:\n    print(f'{names[k]:55s} {X[i, k]:.6g}')"
        ),
        new_markdown_cell(
            "The last two numbers are the ion terms: Li inserted per atom of the discharged composition, and the Li "
            "fraction of it. `data/features.npz` is not in the repository (7 MB). The check compares with it where it "
            "exists (a local checkout), and always with `results/features_fingerprint.json`: the sum of every column "
            "and of every row, written from `data/features.npz` by `scripts/build_notebooks.py`."
        ),
        new_code_cell(
            "# checks: the same numbers as data/features.npz\n"
            "import json\n\n"
            "fp = json.loads(paths.result('features_fingerprint.json').read_text(encoding='utf-8'))\n"
            "assert list(X.shape) == fp['shape'] == [3430, 266] and len(names) == 266\n"
            "assert np.allclose(X.sum(axis=0), fp['column_sums'], rtol=1e-12, atol=1e-9)\n"
            "assert np.allclose(X.sum(axis=1), fp['row_sums'], rtol=1e-12, atol=1e-9)\n"
            "if paths.FEATURES.exists():\n"
            "    ref = dt.load()\n"
            "    assert np.array_equal(X, ref['X']), np.abs(X - ref['X']).max()\n"
            "    assert list(ref['names']) == names\n"
            "    print('identical to data/features.npz')\n"
            "print('all checks pass')"
        ),
    ]


def nb_train():
    name = "training"
    return name, [
        header(
            name,
            "Inside the range, it works: 0.435 V by host, 0.399 V at random",
            "the mean absolute error of the boosted trees on Li reactions with 5-fold cross-validation grouped by "
            "host system (0.435 V), with a random 5-fold split (0.399 V), and of guessing the training mean (0.815 V).",
            "`data/features.npz`",
            "about 4 minutes (11 fits of 400 trees)",
        ),
        new_code_cell(SETUP),
        new_code_cell(FEATURES),
        new_code_cell(
            "import numpy as np\nfrom sklearn.model_selection import KFold\n\n"
            "from intercalation_voltage import learning as ln\n\n"
            "Xl, yl, gl = X[li], y[li], group[li]\n"
            "print(ln.PARAMS)\n"
            "cv_group, dummy = ln.group_cv(Xl, yl, gl)  # no host system in both training and test\n"
            "cv_random = np.zeros_like(yl)\n"
            "for tr, te in KFold(n_splits=5, shuffle=True, random_state=ln.SEED).split(Xl):\n"
            "    cv_random[te] = ln.model().fit(Xl[tr], yl[tr]).predict(Xl[te])\n"
            "mae_group, mae_random, mae_dummy = ln.mae(yl, cv_group), ln.mae(yl, cv_random), ln.mae(yl, dummy)\n"
            "print(f'grouped by host {mae_group:.4f} V | random {mae_random:.4f} V | guess the mean {mae_dummy:.4f} V')"
        ),
        new_code_cell(
            "# checks against the published values (tolerance 0.002 V)\n"
            "assert abs(mae_group - 0.4354) <= 0.002, mae_group\n"
            "assert abs(mae_random - 0.3992) <= 0.002, mae_random\n"
            "assert abs(mae_dummy - 0.815) <= 0.002, mae_dummy\n"
            "print('all checks pass')"
        ),
    ]


def nb_distance():
    name = "distance"
    return name, [
        header(
            name,
            "The warning light: threshold 11.79; 92.4 % of Na and 5.0 % of Li flagged",
            "the distance of each reaction to its 5 nearest Li training reactions in standardized feature space, the "
            "threshold (95th percentile over Li hosts the model has not seen) and the share of reactions flagged red.",
            "`data/features.npz`",
            "under a minute",
        ),
        new_code_cell(SETUP),
        new_code_cell(FEATURES),
        new_code_cell(
            "import numpy as np\n\nfrom intercalation_voltage import distance as ds\n\n"
            "Xl, yl, gl = X[li], y[li], group[li]\n"
            "cv_dist = ds.cv_distances(Xl, yl, gl)  # Li test reactions to their own training folds\n"
            "threshold = float(np.percentile(cv_dist, ds.PERCENTILE))\n"
            "keep, sc, nn = ds.fit_reference(Xl)  # all Li reactions, as the web page\n"
            "d_na = nn.kneighbors(sc.transform(X[na][:, keep]))[0].mean(axis=1)\n"
            "frac_na, frac_li = float((d_na > threshold).mean()), float((cv_dist > threshold).mean())\n"
            "print(f'threshold {threshold:.4f} | Na flagged {frac_na:.4f} | Li flagged {frac_li:.4f}')"
        ),
        new_code_cell(
            "# checks against the published values\n"
            "assert abs(threshold - 11.795) <= 0.01, threshold\n"
            "assert abs(frac_na - 0.9235) <= 0.005, frac_na\n"
            "assert abs(frac_li - 0.050) <= 0.005, frac_li\n"
            "print('all checks pass')"
        ),
    ]


def nb_li_to_na():
    name = "li_to_na"
    return name, [
        header(
            name,
            "Lithium to sodium: 0.575 V, and a sodium shift the model gets wrong",
            "the error of the Li-trained model on every Na reaction (MAE 0.575 V, bias -0.155 V) and, on the 127 "
            "hosts with both a Li and a Na reaction, the Na - Li shift in the DFT data (-0.213 V) against the one "
            "the model gives (-0.531 V).",
            "`data/features.npz`, `data/clean.csv`; `results/li_na_pairs.csv` for comparison",
            "about 1 minute",
        ),
        new_code_cell(SETUP),
        new_code_cell(FEATURES),
        new_code_cell(
            "import numpy as np\nimport pandas as pd\n\n"
            "from intercalation_voltage import learning as ln\n\n"
            "m_li = ln.model().fit(X[li], y[li])\n"
            "p_na = m_li.predict(X[na])\n"
            "mae_na, bias_na = ln.mae(y[na], p_na), float((p_na - y[na]).mean())\n"
            "print(f'Li -> Na: MAE {mae_na:.4f} V, bias {bias_na:+.4f} V')"
        ),
        new_markdown_cell(
            "Matched hosts: a Na reaction and a Li reaction whose charged and discharged compositions are the same "
            "once Na is written as Li. `pred_li_oof` needs the cross-validated Li predictions and is not used here."
        ),
        new_code_cell(
            "clean = dt.load_clean()\n"
            "P = ln.matched_pairs(clean, m_li.predict(X), np.full(int(li.sum()), np.nan))\n"
            "gap_dft = float((P.v_na - P.v_li).mean())\n"
            "gap_model = float((P.pred_na - P.v_li).mean())\n"
            "print(f'{len(P)} pairs: DFT Na - Li {gap_dft:+.4f} V | model Na - DFT Li {gap_model:+.4f} V')\n"
            "stored = pd.read_csv(paths.result('li_na_pairs.csv'))\n"
            "print('same pairs as results/li_na_pairs.csv:', list(P.na) == list(stored.na))"
        ),
        new_code_cell(
            "# checks against the published values\n"
            "assert abs(mae_na - 0.5755) <= 0.002, mae_na\n"
            "assert abs(bias_na - (-0.1555)) <= 0.002, bias_na\n"
            "assert len(P) == 127\n"
            "assert abs(gap_dft - (-0.2128)) <= 5e-5, gap_dft  # labels only: identical to the stored value\n"
            "assert abs(gap_model - (-0.5308)) <= 0.002, gap_model\n"
            "print('all checks pass')"
        ),
    ]


def strip_stderr(nb):
    """Drop warnings printed to stderr: they carry local paths (site-packages) and say nothing about the results."""
    for c in nb.cells:
        if c.cell_type == "code":
            c.outputs = [o for o in c.outputs if not (o.output_type == "stream" and o.name == "stderr")]


def write_fingerprint():
    """results/features_fingerprint.json: shape, column sums and row sums of data/features.npz (features.ipynb)."""
    import json

    import numpy as np

    X = np.load(paths.FEATURES)["X"]
    fp = {
        "shape": list(X.shape),
        "column_sums": X.sum(axis=0).tolist(),
        "row_sums": X.sum(axis=1).tolist(),
        "source": "data/features.npz (not in the repository); written by scripts/build_notebooks.py",
    }
    with open(paths.result("features_fingerprint.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(fp, f)


BUILDERS = [nb_voltage, nb_data, nb_features, nb_train, nb_distance, nb_li_to_na]


def write_index(entries):
    """notebooks/README.md: the reading order, which the file names do not carry."""
    lines = [
        "# Notebooks",
        "",
        "Each notebook recomputes one step of the analysis from this repository and ends with checks that fail when a",
        "number no longer matches the published value. They are written for Google Colab (the first code cell clones",
        "the repository and installs the pinned packages) and run from a local checkout. They have not been run on",
        "Colab itself yet: on 2026-12-03 all six passed their checks in a fresh Python 3.12 environment with only the",
        "setup cell's pins installed (numpy 2.5.5, torch 2.15 on the CPU). Written by `scripts/build_notebooks.py`.",
        "",
        "| Order | Notebook | What it recomputes |",
        "| --- | --- | --- |",
    ]
    for k, (name, title) in enumerate(entries, 1):
        lines.append(f"| {k} | [{name}.ipynb]({name}.ipynb) {colab_badge(name)} | {title} |")
    with open(NB_DIR / "README.md", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    a = ap.parse_args()
    NB_DIR.mkdir(exist_ok=True)
    write_fingerprint()
    entries = []
    for build in BUILDERS:
        name, cells = build()
        head = cells[0].source
        title = head.splitlines()[0].lstrip("# ").strip()
        entries.append((name, title))
        for k, c in enumerate(cells):
            c.id = f"{name}-{k}"  # fixed ids: a rebuild changes a notebook only where its content changes
        nb = new_notebook(
            cells=cells,
            metadata={
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python"},
                "colab": {"provenance": []},
            },
        )
        if a.execute:
            from nbclient import NotebookClient

            t0 = time.time()
            NotebookClient(
                nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(NB_DIR)}}
            ).execute()
            print(f"{name}: executed in {time.time() - t0:.0f} s", flush=True)
            strip_stderr(nb)
        path = NB_DIR / f"{name}.ipynb"
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            nbformat.write(nb, f)
    write_index(entries)


if __name__ == "__main__":
    main()

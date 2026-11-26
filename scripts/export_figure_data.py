"""Write the data behind every figure to results/figure_data/: one CSV per panel or table (full precision, units in
the column names), notes.json with the scalars each figure also shows, and README.md, an index of the files.

To restyle a figure, or draw it in another tool, read these files: nothing has to be recomputed. They are written
from results/ and calc/ by intercalation_voltage/figure_data.py, the same tables plotting.py draws, so a CSV and its
figure always agree.

Usage: python scripts/export_figure_data.py      (seconds)
"""

import json

import _path  # noqa: F401

from intercalation_voltage import figure_data as fd
from intercalation_voltage import paths, provenance

OUT = paths.RESULTS / "figure_data"
FIGURE = {
    "li_to_na_a": "docs/figures/li_to_na.png, panel (a)",
    "li_to_na_b": "docs/figures/li_to_na.png, panel (b)",
    "licoo2_voltage": "docs/figures/licoo2_voltage.png",
    "learning_curve": "docs/figures/learning_curve.png",
    "distance_a": "docs/figures/distance.png, panel (a)",
    "distance_b": "docs/figures/distance.png, panel (b)",
    "screening_a": "docs/figures/screening.png, panel (a)",
    "screening_b": "docs/figures/screening.png, panel (b)",
    "li3n_diffusion_a": "docs/figures/li3n_diffusion.png, panel (a)",
    "li3n_diffusion_b": "docs/figures/li3n_diffusion.png, panel (b)",
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    notes, index = {}, []
    for name, build in fd.TABLES.items():
        table, n = build()
        table.to_csv(OUT / f"{name}.csv", index=False, lineterminator="\n")
        notes[name] = n
        doc = (build.__doc__ or "").strip().splitlines()[0] if build.__doc__ else ""
        index.append((name, FIGURE.get(name, "extension result (README tables)"), doc, list(table.columns), len(table)))
    meta = {"notes": notes, "commit": provenance.commit(), "written_utc": provenance.now()}
    with open(OUT / "notes.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(meta, f, indent=1)
    lines = [
        "# Figure data",
        "",
        "The data behind every figure of the README and the tables of the extension analyses, one CSV per panel,",
        "full precision, units in the column names (V volts, A2 square angstroms, cm2_s cm² s⁻¹). `notes.json` holds",
        "the scalars a figure also shows (means, thresholds, fitted parameters, histogram bins). Written by",
        "`python scripts/export_figure_data.py` from `results/` and `calc/` with the same tables",
        "`intercalation_voltage/plotting.py` draws, so a figure can be redrawn in any style without recomputing.",
        "",
        "| File | Figure | Content | Rows | Columns |",
        "|---|---|---|---|---|",
    ]
    for name, fig, doc, cols, n in index:
        lines.append(f"| [{name}.csv]({name}.csv) | {fig} | {doc} | {n} | {', '.join(f'`{c}`' for c in cols)} |")
    with open(OUT / "README.md", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print(f"{len(index)} tables written to {OUT.relative_to(paths.ROOT)}")


if __name__ == "__main__":
    main()

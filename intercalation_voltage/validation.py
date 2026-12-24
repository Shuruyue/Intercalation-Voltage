"""Checks behind VALIDATION.md: each row is (category, check, value, expected, tolerance, result, how).

A check passes when |value - expected| <= tolerance; INFO rows are reported without a pass/fail criterion.
run_all() reads results/*.json and calc/ outputs only, so it runs in seconds and in CI.
"""

import json

import numpy as np
import pandas as pd

from . import data as dt
from . import features as ft
from . import paths
from . import summary as sm
from . import voltage as vt

# experimental LiCoO2 (Akimoto et al. 1998): c = 14.0542 A, z(O) = 0.2396 -> plane spacings along c
C_HEX, Z_O = 14.0542, 0.2396
CO_O_EXP, LI_O_EXP = (Z_O + 1 / 3 - 0.5) * C_HEX, (1 / 3 - Z_O) * C_HEX


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def row(cat, check, value, expected, tol, how, info=False):
    if info:
        res = "INFO"
    else:
        res = "PASS" if abs(value - expected) <= tol + 1e-12 else "FAIL"
    return {
        "category": cat,
        "check": check,
        "value": value,
        "expected": expected,
        "tolerance": tol,
        "result": res,
        "how": how,
    }


def data_checks():
    log = _json(paths.result("data_log.json"))
    d, clean = dt.load(), dt.load_clean()
    counts = [log[k] for k in ("raw_rows", "after_voltage_filter", "after_stability_filter", "final_rows")]
    keys = {
        (ft.swap_ion(a, i, i), ft.swap_ion(b, i, i), i)
        for a, b, i in zip(clean.formula_charge, clean.formula_discharge, clean.working_ion, strict=True)
    }
    return [
        row(
            "Data",
            "rows of the snapshot and after each filter: 5,133 / 4,965 / 4,297 / 3,430",
            float(sum(int(a == b) for a, b in zip(counts, (5133, 4965, 4297, 3430), strict=True))),
            4,
            0,
            "data_log.json against the counts quoted in the README (number of matching counts)",
        ),
        row(
            "Data",
            "rows of the feature matrix with all 266 features finite",
            float(np.isfinite(d["X"]).all(axis=1).sum()),
            float(len(clean)),
            0,
            "data/features.npz against data/clean.csv",
        ),
        row(
            "Data",
            "duplicate reactions after reducing the formulas",
            float(len(clean) - len(keys)),
            0,
            0,
            "(charged, discharged, ion) with reduced formulas; polymorphs were merged by median",
        ),
    ]


def dft_checks():
    recs = vt.load_dft()
    V = vt.dft_voltages(recs)
    Vt = vt.dft_voltages(vt.load_dft(paths.CALC / "dft" / "first_run"))
    co_o, li_o = sm.dft_geometry()
    o1u = recs[("CoO2-O1", vt.U_CO, 520, 0)]
    conv = max(abs(V["PBE|O1|converged"] - V["PBE|O1|base"]), abs(V["PBE+U|O1|converged"] - V["PBE+U|O1|base"]))
    worst_first = max(abs(V[k] - Vt[k]) for k in Vt)
    mp_licoo2 = sm.materials_project_licoo2()
    return [
        row(
            "DFT",
            "relaxations converged to 0.03 eV/A within 60 BFGS steps",
            float(sum(r["relax_converged"] for r in recs.values())),
            float(len(recs)),
            0,
            "all 11 GPAW runs (4 structures, PBE and PBE+U, two settings)",
        ),
        row(
            "DFT",
            "650 eV and denser k points vs 520 eV: change of V, worst of PBE and PBE+U (mV)",
            1000 * conv,
            0,
            20,
            "same structures and relaxation, cutoff and k meshes raised",
        ),
        row(
            "DFT",
            "relaxed PBE+U LiCoO2: Co-O plane spacing along c (A)",
            co_o,
            CO_O_EXP,
            0.05,
            "against the single-crystal structure (Akimoto et al. 1998)",
        ),
        row(
            "DFT",
            "relaxed PBE+U LiCoO2: Li-O plane spacing along c (A)",
            li_o,
            LI_O_EXP,
            0.05,
            "against the single-crystal structure (Akimoto et al. 1998)",
        ),
        row("DFT", "magnetic moment of O1 CoO2, PBE+U (muB per Co)", o1u["magmom"], 1.0, 0.05, "low-spin Co4+ (d5)"),
        row(
            "DFT",
            "V(PBE), O1 CoO2, against GGA in the literature (V)",
            V["PBE|O1|base"],
            sm.LITERATURE["GGA"],
            0.05,
            "Chevrier et al. (2010); relaxed cells, O3 CoO2",
        ),
        row(
            "DFT",
            "V(PBE+U), O1 CoO2, next to GGA+U with other settings (V)",
            V["PBE+U|O1|base"],
            0,
            0,
            f"{sm.LITERATURE['GGA+U']} V in Chevrier et al. (2010), with U(Co) = 5.1 eV; "
            f"{mp_licoo2:.2f} V from the Materials Project energies (U = 3.32 eV, relaxed cells)",
            info=True,
        ),
        row(
            "DFT",
            "same voltages from the first run, started with Li and Co exchanged in LiCoO2 (worst, mV)",
            1000 * worst_first,
            0,
            20,
            "calc/dft/first_run: relaxing the one free coordinate of O restores the structure",
        ),
    ]


def chgnet_checks():
    C = vt.load_chgnet()
    fr, fx, sw = C["cell_relaxed"], C["fixed_lattice"], C["swapped_start"]
    o1 = fr["energies"]["CoO2-O1"]
    return [
        row(
            "CHGNet",
            "V_Li with O1 CoO2, free cell minus fixed lattice (mV)",
            1000 * (fr["V_Li_O1"] - fx["V_Li_O1"]),
            0,
            0,
            f"O1 CoO2 swells by {100 * (o1['volume_per_atom'] / o1['volume_per_atom_start'] - 1):.0f} % in"
            " volume when its cell is free and becomes the lower stacking (O3 is lower with fixed lattices)",
            info=True,
        ),
        row(
            "CHGNet",
            "V_Na from the swapped start minus the right start, free cell (mV)",
            1000 * (sw["V_Na"] - fr["V_Na"]),
            0,
            0,
            "NaCoO2 has a second minimum with Co-O 2.04 A; LiCoO2 returns to the same structure from either start",
            info=True,
        ),
        row(
            "CHGNet",
            "V_Li, swapped start minus right start (mV)",
            1000 * abs(sw["V_Li"] - fr["V_Li"]),
            0,
            1,
            "LiCoO2 relaxes to the same structure from either start",
        ),
    ]


def md_checks():
    R = _json(paths.result("diffusion.json"))
    first = _json(paths.CALC / "md" / "first_set_md_result.json")
    ours = {r["name"]: r for r in R["runs"]}
    worst_t = max(abs(r["mean_T_after_eq_K"] - r["T"]) for r in R["runs"])
    rel = []
    for T, r in first["runs"].items():
        mine = sorted(ours[n]["D_cm2_s"] for n in ours if n.startswith(f"{T}K_laptop"))
        rel += [abs(a / b - 1) for a, b in zip(mine, sorted(r["D_each_cm2_s"]), strict=True)]
    temps = R["all_runs"]["temperatures"]
    return [
        row(
            "MD",
            f"mean temperature after 2.5 ps minus the thermostat setting, worst of {len(R['runs'])} runs (K)",
            worst_t,
            0,
            5,
            "Berendsen NVT, 25 ps per run",
        ),
        row(
            "MD",
            "re-analysis of the first set's 7 trajectories against its own D values (worst relative difference)",
            max(rel),
            0,
            1e-9,
            "calc/md/first_set_md_result.json, written by the first set's own analysis",
        ),
        row(
            "MD",
            "D rises with temperature (pooled means; number of increasing steps)",
            float(sum(b["D_cm2_s"] > a["D_cm2_s"] for a, b in zip(temps[:-1], temps[1:], strict=True))),
            float(len(temps) - 1),
            0,
            "mean of the runs at each of 500, 600, 700 and 800 K",
        ),
        row(
            "MD",
            "activation energy, all runs (eV)",
            R["all_runs"]["arrhenius"]["Ea_eV"],
            0,
            0,
            f"Arrhenius fit of the four means; standard error {R['all_runs']['arrhenius']['Ea_stderr_eV']:.3f} eV",
            info=True,
        ),
    ]


def hosts_confirmed(pairs):
    """Rows of li_na_pairs.csv whose two reactions occur once each in data/clean.csv, with the voltages of the row."""
    volts = {}
    for r in dt.load_clean().itertuples():
        key = [ft.swap_ion(f, r.working_ion, "Li") for f in (r.formula_discharge, r.formula_charge)]
        volts.setdefault((r.working_ion, *key), []).append(r.average_voltage)
    n = 0
    for p in pairs.itertuples():
        key = ft.swap_ion(p.na, "Na", "Li"), ft.swap_ion(p.na_charged, "Na", "Li")
        li, na = volts.get(("Li", *key), []), volts.get(("Na", *key), [])
        n += len(li) == len(na) == 1 and max(abs(li[0] - p.v_li), abs(na[0] - p.v_na)) < 1e-9
    return n


def ml_checks():
    L, D = _json(paths.result("learning.json")), _json(paths.result("distance.json"))
    S = _json(paths.result("screening.json"))
    P = pd.read_csv(paths.result("li_na_pairs.csv"))
    LO = S["leave_element_out"]
    return [
        row(
            "ML",
            "group-split MAE below the guess-the-mean baseline (V)",
            float(L["li_cv"]["group_mae"] < L["li_cv"]["dummy_mae"]),
            1,
            0,
            "Li, 5-fold GroupKFold by host system; 1 = yes",
        ),
        row(
            "ML",
            "random split no worse than group split (leakage makes it optimistic)",
            float(L["li_cv"]["random_mae"] <= L["li_cv"]["group_mae"]),
            1,
            0,
            "same model, shuffled 5-fold; 1 = yes",
        ),
        row(
            "ML",
            "share of unseen Li hosts above the distance threshold",
            D["frac_li_flagged"],
            0.05,
            0.005,
            "95th percentile of the same distances, by construction",
        ),
        row(
            "ML",
            "matched pairs: hosts found again in the cleaned table with one Li and one Na reaction, same voltages",
            float(hosts_confirmed(P)),
            float(L["pairs"]["n"]),
            0,
            "results/li_na_pairs.csv against data/clean.csv, by the reduced formulas of both charge states",
        ),
        row(
            "ML",
            "Na - Li shift of matched hosts negative in the database and in the model (the sign the README states)",
            float(L["pairs"]["data_mean_vna_minus_vli"] < 0 and L["pairs"]["pred_na_minus_data_li"] < 0),
            1,
            0,
            "learning.json; the README quotes both shifts as 'lower'; 1 = yes",
        ),
        row(
            "ML",
            f"screening: top {100 * S['top_share']:.0f} % by prediction richer in >= {S['target_V']:.1f} V reactions"
            " than the pool, Li and Na",
            float(S["li_unseen_hosts"]["top"]["enrichment"] > 1 and S["na_li_model"]["top"]["enrichment"] > 1),
            1,
            0,
            "screening.json, out-of-fold predictions of the group split; 1 = yes",
        ),
        row(
            "ML",
            "one transition metal left out of training: error no lower than the group split on the same reactions",
            float(LO["mae_left_out"] >= LO["mae_group_split"]),
            1,
            0,
            f"screening.json, {len(LO['elements'])} metals with >= {LO['min_reactions']} Li reactions; 1 = yes",
        ),
        row(
            "ML",
            "web check cases: Python prediction of the named examples recomputed (max |dV|, V)",
            _web_named_check(),
            0,
            1e-9,
            "results/web_check.json; the JavaScript port is checked in CI by Node",
        ),
    ]


def _web_named_check():
    from . import learning as ln

    cases = [c for c in _json(paths.result("web_check.json")) if c["named"]][:4]
    m = ln.fit_li()
    worst = max(
        abs(float(m.predict([ft.reaction_vector(c["discharged"], c["charged"], c["ion"])])[0]) - c["pred"])
        for c in cases
    )
    return round(worst, 12)  # rounding noise of another platform must not change VALIDATION.md


def extension_checks():
    """Checks of the extension analyses: each against an independent value or a rule fixed before the result."""
    R = paths.RESULTS
    L = _json(paths.result("learning.json"))
    U = pd.read_csv(R / "uncertainty" / "uncertainty.csv")
    ref = {
        "li_group_mae": L["li_cv"]["group_mae"],
        "li_random_mae": L["li_cv"]["random_mae"],
        "li_to_na_mae": L["li_to_na"]["mae"],
        "pair_gap_dft": L["pairs"]["data_mean_vna_minus_vli"],
        "pair_gap_model": L["pairs"]["pred_na_minus_data_li"],
    }
    worst_point = max(abs(r.value_V - ref[r.quantity]) for r in U.itertuples() if r.quantity in ref)
    inside = int(((U.ci_low_V <= U.value_V) & (U.value_V <= U.ci_high_V)).sum())
    MS = pd.read_csv(R / "model_comparison" / "model_scores.csv").set_index(["model", "test"])
    gbr_worst = max(
        abs(MS.loc[("gbr", "li_group_cv"), "mae_V"] - L["li_cv"]["group_mae"]),
        abs(MS.loc[("gbr", "li_to_na"), "mae_V"] - L["li_to_na"]["mae"]),
        abs(MS.loc[("gbr", "pairs_gap"), "gap_mean_V"] - L["pairs"]["pred_na_minus_data_li"]),
    )
    CV = pd.read_csv(R / "model_comparison" / "coverage.csv").set_index(["method", "split", "flag_group"])
    conf_li = CV.loc[("conformal", "li_cv", "all"), "coverage"]
    PS = _json(R / "pairs_chgnet" / "summary.json")
    E = _json(paths.CALC / "pairs_chgnet" / "energies.json")["records"]
    C = vt.load_chgnet()["cell_relaxed"]["energies"]
    metal = max(abs(E[f"{el}-bcc"]["E_per_atom_eV"] - C[el]["E_per_atom"]) for el in ("Li", "Na"))
    BS = pd.read_csv(R / "benchmark" / "benchmark_summary.csv").set_index(["method", "group"])
    BC = pd.read_csv(R / "benchmark" / "benchmark_calc.csv")
    n_ok = int(((BC.quality == "ok") & BC.v_model_V.notna()).sum())
    cols = {"mp_dft": "v_mp_dft_V", "chgnet": "v_chgnet_V", "model": "v_model_V", "label": "v_label_2019_V"}
    bench_worst = 0.0
    for meth, col in cols.items():
        s_ = BC[(BC.quality == "ok") & BC[col].notna()]
        bench_worst = max(bench_worst, abs(float((s_[col] - s_.v_exp_V).abs().mean()) - BS.loc[(meth, "ok"), "mae_V"]))
    l01 = BC.set_index("id").loc["L01"]
    web = _json(paths.result("web_check.json"))
    web_licoo2 = next(c["pred"] for c in web if (c["discharged"], c["charged"], c["ion"]) == ("LiCoO2", "CoO2", "Li"))
    CS = _json(R / "closed_loop" / "summary.json")
    CL = pd.read_csv(R / "closed_loop" / "closed_loop.csv")
    NF = _json(R / "na_fraction" / "summary.json")
    RP = _json(R / "chgnet_repeats" / "summary.json")
    NS = pd.read_csv(R / "na_fraction" / "na_fraction_summary.csv").set_index(["strategy", "frac"])
    return [
        row(
            "Extensions",
            "error ranges: point estimates equal the stored headline numbers (worst |diff|, V)",
            round(worst_point, 12),  # rounding noise of another platform must not change VALIDATION.md
            0,
            1e-12,
            "results/uncertainty/uncertainty.csv against learning.json (no model refitted)",
        ),
        row(
            "Extensions",
            f"error ranges: 95 % intervals that contain their point estimate (of {len(U)})",
            float(inside),
            float(len(U)),
            0,
            "bootstrap, 2,000 resamples; the grouped Li test resampled by host",
        ),
        row(
            "Extensions",
            "model comparison: its boosted trees reproduce learning.json (worst |diff|, V)",
            round(gbr_worst, 12),
            0,
            1e-12,
            "same folds, same model: Li group split, Li -> Na, matched-pair shift",
        ),
        row(
            "Extensions",
            "grouped cross-validation conformal coverage of Li (nominal 0.90)",
            conf_li,
            0.90,
            0.02,
            "inner GroupKFold(4) quantile, applied to the outer folds; on Na it is "
            f"{CV.loc[('conformal', 'na_test', 'all'), 'coverage']:.2f}",
        ),
        row(
            "Extensions",
            "CHGNet pairs: LiCoO2 trial from Materials Project structures against the main CHGNet result (V)",
            PS["trial"]["materials_project"],
            vt.load_chgnet()["cell_relaxed"]["V_Li"],
            0.01,
            "calc/pairs_chgnet (FIRE, fmax 0.02) against calc/chgnet/chgnet_voltage.json",
        ),
        row(
            "Extensions",
            "CHGNet pairs: Li and Na metal energies against calc/chgnet (worst |diff|, eV/atom)",
            metal,
            0,
            1e-5,
            "the same bcc metals relaxed by two scripts",
        ),
        row(
            "Extensions",
            f"CHGNet pairs: matched hosts with all four structures converged (of {PS['n_pairs']})",
            float(PS["n_complete"]),
            float(PS["n_pairs"]),
            PS["n_pairs"] - 110,
            "at most 1,000 FIRE steps; at least 110 required before the run",
        ),
        row(
            "Extensions",
            "benchmark: MAE of each method over the quality-ok rows recomputed from the row table (worst |diff|, V)",
            round(bench_worst, 12),
            0,
            1e-12,
            f"benchmark_calc.csv against benchmark_summary.csv; the lower bound (N08) has quality lower_bound; {n_ok} "
            f"ok rows with a model value, {int(BS.loc[('model', 'common'), 'n'])} with all three methods",
        ),
        row(
            "Extensions",
            "benchmark: CHGNet values in the strict rows L10 and N02 (the framework-matched supplement is kept apart)",
            float(BC.set_index("id").loc[["L10", "N02"], "v_chgnet_V"].notna().sum()),
            0,
            0,
            "their structures fail the space-group rule; benchmark_supplement.csv holds the framework-matched ones",
        ),
        row(
            "Extensions",
            "benchmark: L01 LiCoO2 from the model against the page's check case LiCoO2 -> CoO2 (|diff|, V)",
            round(abs(float(l01.v_model_V) - web_licoo2), 12),
            0,
            1e-9,
            f"results/web_check.json, {web_licoo2:.2f} V; benchmark.py fits the model again",
        ),
        row(
            "Extensions",
            "closed loop: selection saved before the first CHGNet energy (1 = yes)",
            float(CS["selection_saved_utc"] < CS["first_energy_utc"]),
            1,
            0,
            f"selected.csv {CS['selection_saved_utc']}, first energy {CS['first_energy_utc']}",
        ),
        row(
            "Extensions",
            f"closed loop: candidates with a CHGNet voltage (of {len(CL)})",
            float(CL.v_chgnet_V.notna().sum()),
            float(len(CL)),
            0,
            "4 per stratum, chosen by rule before any energy",
        ),
        row(
            "Extensions",
            "closed loop: red errs more than green, one-sided permutation p against DFT",
            CS["red_vs_green_permutation"]["v_dft_start_V"]["p_one_sided"],
            0,
            0,
            f"exact over {CS['red_vs_green_permutation']['v_dft_start_V']['n_splits']} splits; against CHGNet p = "
            f"{CS['red_vs_green_permutation']['v_chgnet_V']['p_one_sided']:.2f}: no difference can be shown",
            info=True,
        ),
        row(
            "Extensions",
            "Na fraction: frac = 0 reproduces the Li -> Na error and the pair shift of learning.json (worst |diff|, V)",
            round(
                max(
                    abs(NS.loc[("random", 0.0), "mae_mean_V"] - L["li_to_na"]["mae"]),
                    abs(NS.loc[("random", 0.0), "pair_gap_mean_V"] - L["pairs"]["pred_na_minus_data_li"]),
                ),
                12,
            ),
            0,
            1e-12,
            "Li-only training set, Na folds by host",
        ),
        row(
            "Extensions",
            "CHGNet repeats: range of the mean Na - Li shift over the stored run and the repeats (mV)",
            RP["mean_shift_range_over_runs_mV"],
            0,
            0,
            f"calc/chgnet_repeats, {len(RP['runs']) - 1} repeats on the GPU; largest change of one host "
            f"{RP['pair_shift_spread']['max_mV']:.0f} mV ({RP['pair_shift_spread']['max_pair']}, two minima)",
            info=True,
        ),
        row(
            "Extensions",
            "Na-data control: share of the model's excess Na - Li shift removed by Na training data",
            NF["na_data_control"]["share_of_excess_removed"],
            0,
            0,
            "the same composition model with every other Na host added, predicting hosts outside its training folds",
            info=True,
        ),
    ]


def readme_check():
    text = (paths.ROOT / "README.md").read_text(encoding="utf-8")
    N = sm.compute()
    missing = [k for k, v in N.items() if v not in text]
    return [
        row(
            "README",
            "numbers of summary.compute() missing from README.md",
            float(len(missing)),
            0,
            0,
            "verbatim string match" + (f"; missing: {', '.join(missing)}" if missing else ""),
        )
    ]


def run_all(readme=True):
    rows = data_checks() + dft_checks() + chgnet_checks() + md_checks() + ml_checks() + extension_checks()
    if readme:
        rows += readme_check()
    return rows


def markdown(rows):
    npass = sum(r["result"] == "PASS" for r in rows)
    nchk = sum(r["result"] != "INFO" for r in rows)
    ninfo = sum(r["result"] == "INFO" for r in rows)
    out = [
        "# Validation results",
        "",
        f"{npass} / {nchk} checks passed, plus {ninfo} observations reported without a pass/fail criterion (INFO).",
        "Generated by `python scripts/validate.py --markdown` from `results/*.json` and the outputs in `calc/`; CI",
        "reruns every check on each push and fails if this file is out of date.",
        "",
        "| # | Category | Check | Value | Expected | Tolerance | Result | How it is checked |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(rows, 1):
        val = f"{r['value']:.4g}"
        exp = "–" if r["result"] == "INFO" else f"{r['expected']:.4g}"
        tol = "–" if r["result"] == "INFO" else f"{r['tolerance']:.4g}"
        out.append(f"| {i} | {r['category']} | {r['check']} | {val} | {exp} | {tol} | {r['result']} | {r['how']} |")
    return "\n".join(out) + "\n"

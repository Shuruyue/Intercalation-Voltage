"""The data behind every figure, as tables: the single source for plotting.py and for the CSV export.

Each function returns (table, notes): a pandas DataFrame with one row per plotted point (full precision, units in the
column names) and a dict of the scalars the figure also shows (means, thresholds, fitted parameters). plotting.py
draws from these, and scripts/export_figure_data.py writes them to results/figure_data/ so that a figure can be
redrawn in another style or tool without running any calculation. The ext_* tables hold the extension analyses in a
plot-ready form.
"""

import json

import numpy as np
import pandas as pd

from . import paths
from . import voltage as vt

LITERATURE_LICOO2 = (("GGA [lit.]", 3.38), ("GGA+U [lit.]", 3.85), ("HSE06 [lit.]", 4.51))  # Chevrier et al. 2010
EXPERIMENT_LICOO2_V = 4.1


def _json(name):
    return json.loads(paths.result(name).read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------------------------- README figures


def li_to_na_a():
    """Predicted against database voltage: Li of unseen hosts (out-of-fold, group split) and every Na reaction."""
    L, A = _json("learning.json"), np.load(paths.result("learning_arrays.npz"))
    li = pd.DataFrame({"set": "li_unseen_host", "v_database_V": A["yl"], "v_predicted_V": A["cv_pred_group"]})
    na = pd.DataFrame({"set": "na", "v_database_V": A["y_na"], "v_predicted_V": A["p_na"]})
    notes = {"mae_li_V": L["li_cv"]["group_mae"], "mae_na_V": L["li_to_na"]["mae"]}
    return pd.concat([li, na], ignore_index=True), notes


def li_to_na_b():
    """The Na - Li shift of each matched host, in the database and with the Li-trained model's Na prediction."""
    L = _json("learning.json")
    P = pd.read_csv(paths.result("li_na_pairs.csv"))
    T = pd.DataFrame(
        {
            "na_discharged": P.na,
            "na_charged": P.na_charged,
            "li_discharged": P.li,
            "v_na_database_V": P.v_na,
            "v_li_database_V": P.v_li,
            "v_na_model_V": P.pred_na,
            "shift_database_V": P.v_na - P.v_li,
            "shift_model_V": P.pred_na - P.v_li,
        }
    )
    notes = {
        "n_hosts": L["pairs"]["n"],
        "mean_shift_database_V": L["pairs"]["data_mean_vna_minus_vli"],
        "mean_shift_model_V": L["pairs"]["pred_na_minus_data_li"],
        "histogram_bins_V": np.linspace(-2.0, 1.5, 36).tolist(),
    }
    return T, notes


def licoo2_voltage():
    """Average voltage of LixCoO2, 0 <= x <= 1, by method (CHGNet with the O1 CoO2 of the DFT rows)."""
    V = vt.dft_voltages(vt.load_dft())
    C = vt.load_chgnet()
    rows = [(name, "literature", v) for name, v in LITERATURE_LICOO2]
    rows += [
        ("PBE, GPAW", "gpaw", V["PBE|O1|base"]),
        ("PBE+U, GPAW", "gpaw", V["PBE+U|O1|base"]),
        ("PBE+U, GPAW, O3 CoO$_2$", "gpaw", V["PBE+U|O3|base"]),
        ("CHGNet, fixed lattice", "chgnet", C["fixed_lattice"]["V_Li_O1"]),
        ("CHGNet, free cell", "chgnet", C["cell_relaxed"]["V_Li_O1"]),
    ]
    T = pd.DataFrame(rows, columns=["method", "kind", "voltage_V"])
    return T, {"experiment_V": EXPERIMENT_LICOO2_V}


def learning_curve():
    """MAE on held-out Na hosts against the number of Na reactions added to the Li data, and three reference lines."""
    L = _json("learning.json")
    LC = L["learning_curve"]
    T = pd.DataFrame({"k_na_reactions_added": LC["k"], "mae_mean_V": LC["mae_mean"], "mae_sd_V": LC["mae_std"]})
    notes = {
        "others_mae_V": LC["others_mae_mean"],
        "others_n_train": L["others_to_na"]["n_train"],
        "others_size_matched_mae_V": LC["others_size_matched_mae_mean"],
        "size_matched_n_train": LC["size_matched_n_train"],
        "li_unseen_hosts_mae_V": L["li_cv"]["group_mae"],
        "splits": LC["splits"],
    }
    return T, notes


def distance_a():
    """Distance of each reaction to its 5 nearest Li training reactions (Li to its own training folds)."""
    D, A = _json("distance.json"), np.load(paths.result("distance_arrays.npz"))
    T = pd.concat(
        [
            pd.DataFrame({"set": "li_unseen_host", "distance": A["cv_dist"]}),
            pd.DataFrame({"set": "na", "distance": A["d_na"]}),
        ],
        ignore_index=True,
    )
    return T, {"threshold": D["threshold"], "histogram_bins": np.logspace(0, 2, 41).tolist()}


def distance_b():
    """Mean absolute error in six distance bins of equal count, Li and Na pooled and Li alone."""
    D = _json("distance.json")
    T = pd.DataFrame(
        [
            {
                "bin": k,
                "distance_low": q["d_lo"],
                "distance_high": q["d_hi"],
                "n": q["n"],
                "share_na": q["frac_na"],
                "mae_pooled_V": q["mae"],
                "mae_li_V": q["mae_li"],
            }
            for k, q in enumerate(D["bins"])
        ]
    )
    return T, {}


def screening_a():
    """Share of the reactions at or above the target voltage found against the share of candidates checked."""
    S, A = _json("screening.json"), np.load(paths.result("screening_arrays.npz"))
    parts = []
    for key, arr in (("li_unseen_host", "gain_li"), ("na_li_model", "gain_na")):
        g = A[arr]
        parts.append(pd.DataFrame({"set": key, "share_checked": np.arange(len(g)) / (len(g) - 1), "share_found": g}))
    return pd.concat(parts, ignore_index=True), {"top_share": S["top_share"], "target_V": S["target_V"]}


def screening_b():
    """MAE on the Li reactions with each transition metal: host held out against metal held out."""
    rows = _json("screening.json")["leave_element_out"]["elements"]
    T = pd.DataFrame(
        [
            {
                "element": r["element"],
                "n_reactions": r["n"],
                "mae_host_held_out_V": r["mae_group_split"],
                "mae_metal_held_out_V": r["mae_left_out"],
            }
            for r in rows
        ]
    )
    return T, {}


def diffusion_a():
    """Mean-squared displacement of Li at each temperature, mean of the runs."""
    temps = _json("diffusion.json")["all_runs"]["temperatures"]
    parts = []
    for t in temps:
        curves = [json.loads((paths.CALC / "md" / "runs" / n / "analysis.json").read_text()) for n in t["runs"]]
        m = np.mean([c["msd_A2"] for c in curves], axis=0)
        parts.append(pd.DataFrame({"T_K": int(t["T"]), "t_ps": curves[0]["t_ps"], "msd_mean_A2": m}))
    return pd.concat(parts, ignore_index=True), {}


def diffusion_b():
    """D of each run and the mean and standard deviation at each temperature; the Arrhenius fit of the means."""
    pooled = _json("diffusion.json")["all_runs"]
    rows = []
    for t in pooled["temperatures"]:
        for name, d in zip(t["runs"], t["D_each_cm2_s"], strict=True):
            rows.append({"T_K": int(t["T"]), "run": name, "D_cm2_s": d, "kind": "run"})
        rows.append(
            {"T_K": int(t["T"]), "run": "", "D_cm2_s": t["D_cm2_s"], "kind": "mean", "D_sd_cm2_s": t["D_sd_cm2_s"]}
        )
    arr = pooled["arrhenius"]
    notes = {
        "Ea_eV": arr["Ea_eV"],
        "Ea_stderr_eV": arr["Ea_stderr_eV"],
        "lnD0_cm2_s": arr["lnD0"],
        "k_B_eV_per_K": 8.617333262e-5,
    }
    return pd.DataFrame(rows), notes


# ------------------------------------------------------------------------------------------------- extensions


def _ext(path):
    return pd.read_csv(paths.RESULTS / path)


def ext_error_ranges():
    """Bootstrap 95 % intervals and per-fold MAE of the headline numbers."""
    U = _ext("uncertainty/uncertainty.csv")
    cols = ["quantity", "resample", "value_V", "ci_low_V", "ci_high_V", "fold_mean_V", "fold_sd_V", "n", "n_hosts"]
    return U[cols], {"bootstrap": "2,000 resamples, seed 0, percentiles 2.5 and 97.5"}


def ext_model_scores():
    """Five models: MAE on unseen Li hosts and on Na, mean error on Na, Na - Li shift of the matched hosts."""
    M = _ext("model_comparison/model_scores.csv").set_index(["model", "test"])
    rows = []
    for m in dict.fromkeys(M.index.get_level_values(0)):
        rows.append(
            {
                "model": m,
                "mae_li_unseen_hosts_V": M.loc[(m, "li_group_cv"), "mae_V"],
                "mae_na_V": M.loc[(m, "li_to_na"), "mae_V"],
                "bias_na_V": M.loc[(m, "li_to_na"), "bias_V"],
                "pair_shift_V": M.loc[(m, "pairs_gap"), "gap_mean_V"],
            }
        )
    return pd.DataFrame(rows), {"pair_shift_database_V": _json("learning.json")["pairs"]["data_mean_vna_minus_vli"]}


def ext_interval_coverage():
    """Coverage and mean width of four 90 % prediction intervals, Li (unseen hosts) and Na, by warning light."""
    C = _ext("model_comparison/coverage.csv")
    return C[["method", "split", "flag_group", "n", "nominal", "coverage", "mean_width_V"]], {}


def ext_pair_shifts():
    """Na - Li shift of each matched host: database, CHGNet, Li-trained model, model with other Na hosts' data.

    The last is out of fold: the Na data of the host itself are never in training."""
    T = _ext("pairs_chgnet/pairs_chgnet.csv")
    oof = _ext("na_fraction/na_oof.csv").set_index("row")
    from . import data as dt

    rows = dt.pair_na_rows(dt.load_clean(), pd.read_csv(paths.result("li_na_pairs.csv")))
    out = pd.DataFrame(
        {
            "pair": T.pair,
            "host_charged": T.host_charged,
            "li_discharged": T.li_discharged,
            "na_discharged": T.na_discharged,
            "chgnet_complete": T.converged & T.gap_chgnet_V.notna(),
            "shift_database_V": T.gap_dft_V,
            "shift_chgnet_V": T.gap_chgnet_V,
            "shift_model_li_only_V": T.gap_model_V,
            "shift_model_with_na_data_V": oof.loc[rows[T.pair.values], "pred_li_plus_other_na_hosts_V"].values
            - T.v_dft_li_V.values,
            "source": T.source,
        }
    )
    S = _json("pairs_chgnet/summary.json")["all_complete"]
    C = _json("na_fraction/summary.json")["na_data_control"]
    notes = {
        "complete_pairs": S["n"],
        "mean_shift_database_V_complete": S["gap_dft_mean_V"],
        "mean_shift_chgnet_V_complete": S["gap_chgnet_mean_V"],
        "mean_shift_model_V_complete": S["gap_model_mean_V"],
        "chgnet_minus_database_ci95_V": S["gap_chgnet_minus_dft_ci95_V"],
        "model_minus_database_ci95_V": S["gap_model_minus_dft_ci95_V"],
        "all_127_pairs_shift_database_V": C["gap_dft_V"],
        "all_127_pairs_shift_model_li_only_V": C["gap_li_only_V"],
        "all_127_pairs_shift_model_with_na_data_V": C["gap_li_plus_other_na_hosts_V"],
    }
    return out, notes


def ext_benchmark():
    """Measured voltages against the 2019 labels, Materials Project energies, CHGNet and the model."""
    B = _ext("benchmark/benchmark_calc.csv")
    U = _ext("benchmark/benchmark_supplement.csv")
    cols = ["id", "material", "ion", "quality", "v_exp_V", "v_exp_low_V", "v_exp_high_V", "v_label_2019_V"]
    cols += ["v_mp_dft_energies_V", "v_chgnet_V", "v_model_V", "flag", "in_li_training"]
    main = B[cols].assign(table="strict")
    # the supplement rows (framework-matched NASICON structures) are outside every average of the strict table
    sup = U.reindex(columns=cols).assign(table="supplement", quality="supplement")
    return pd.concat([main, sup], ignore_index=True), {"averages": "results/benchmark/benchmark_summary.csv"}


def ext_benchmark_pairs():
    """Measured and computed Na - Li shifts of the two Li/Na pairs on one framework."""
    return _ext("benchmark/pairs_exp.csv"), {}


def ext_closed_loop():
    """The 12 Na candidates: prediction and GP interval before, CHGNet and DFT after."""
    T = _ext("closed_loop/closed_loop.csv")
    cols = ["id", "stratum", "flag", "na_discharge", "formula_charge", "n_atoms", "pred_V", "pred_gp_V", "lo90_V"]
    cols += ["hi90_V", "v_chgnet_V", "v_dft_start_V", "v_dft_V", "dft_mode"]
    S = _json("closed_loop/summary.json")["red_vs_green_permutation"]
    return T[cols], {"red_vs_green_permutation": S}


def ext_na_fraction():
    """MAE on held-out Na hosts and the matched-host shift against the share of Na hosts added to the Li data."""
    S = _ext("na_fraction/na_fraction_summary.csv")
    return S, {"outer": "GroupKFold(5) by Na host", "all": "every other Na host added (frac 1)"}


def ext_chgnet_repeats():
    """Na - Li shift of each matched host in the stored CHGNet run, in each repeat and with the lowest energies."""
    S = _json("chgnet_repeats/summary.json")
    keep = ("structures", "pair_shift_spread", "mean_shift_range_over_runs_mV", "benchmark_max_spread_mV")
    return _ext("chgnet_repeats/pairs.csv"), {k: S[k] for k in keep}


TABLES = {
    "li_to_na_a": li_to_na_a,
    "li_to_na_b": li_to_na_b,
    "licoo2_voltage": licoo2_voltage,
    "learning_curve": learning_curve,
    "distance_a": distance_a,
    "distance_b": distance_b,
    "screening_a": screening_a,
    "screening_b": screening_b,
    "li3n_diffusion_a": diffusion_a,
    "li3n_diffusion_b": diffusion_b,
    "ext_error_ranges": ext_error_ranges,
    "ext_model_scores": ext_model_scores,
    "ext_interval_coverage": ext_interval_coverage,
    "ext_pair_shifts": ext_pair_shifts,
    "ext_benchmark": ext_benchmark,
    "ext_benchmark_pairs": ext_benchmark_pairs,
    "ext_closed_loop": ext_closed_loop,
    "ext_na_fraction": ext_na_fraction,
    "ext_chgnet_repeats": ext_chgnet_repeats,
}

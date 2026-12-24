"""Every number quoted in the README and on the page, computed from results/*.json and calc/ outputs.

compute() returns {name: formatted string}; scripts/validate.py checks that each string appears in README.md.
"""

import json
import re

import numpy as np
import pandas as pd

from . import paths
from . import voltage as vt

LITERATURE = {"GGA": 3.38, "GGA+U": 3.85, "HSE06": 4.51, "experiment": 4.1}  # Chevrier et al., PRB 82 (2010)


def _json(name):
    return json.loads(paths.result(name).read_text(encoding="utf-8"))


def f2(x):
    return f"{x:.2f}"


def pct(x):
    return f"{100 * x:.0f} %"


SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def sci(x, digits=2):
    """1.3e-06 -> '1.3 × 10⁻⁶'."""
    m, e = f"{x:.{digits - 1}e}".split("e")
    return f"{m} × 10" + str(int(e)).translate(SUPERSCRIPT)


def signed(x):
    return f"{'+' if x >= 0 else '−'}{abs(x):.2f}"


def html_formula(f):
    """'Ti3AlC2' -> 'Ti<sub>3</sub>AlC<sub>2</sub>'."""
    return re.sub(r"(\d+(?:\.\d+)?)", r"<sub>\1</sub>", f)


def dft_geometry():
    """Spacing (A) along c between the Co plane and the nearest O plane in relaxed PBE+U LiCoO2, and the same for Li.

    In the primitive cell written by GPAW the c axis is z and both O planes lie between the Co plane and its image,
    so no periodic image is needed.
    """
    d = vt.load_dft()[("LiCoO2", vt.U_CO, 520, 0)]
    z = {s: [] for s in ("Li", "Co", "O")}
    for s, p in zip(d["symbols"], d["positions_A"], strict=True):
        z[s].append(p[2])
    return min(abs(z["Co"][0] - o) for o in z["O"]), min(abs(z["Li"][0] - o) for o in z["O"])


def materials_project_licoo2():
    """LiCoO2 -> O1 CoO2 (V) from the Materials Project energies (U = 3.32 eV on Co, relaxed cells)."""
    return float(_csv("benchmark/benchmark_calc.csv").set_index("id").loc["L01", "v_mp_dft_energies_V"])


def compute():
    L, D, LOG, DF = _json("learning.json"), _json("distance.json"), _json("data_log.json"), _json("diffusion.json")
    V = vt.dft_voltages(vt.load_dft())
    C = vt.load_chgnet()
    N = {}
    # data
    for k in ("raw_rows", "after_voltage_filter", "after_stability_filter", "final_rows"):
        N[k] = f"{LOG[k]:,}"
    N["n_li"], N["n_na"] = f"{L['n_li']:,}", f"{L['n_na']:,}"
    N["n_groups_li"], N["n_groups_na"] = str(L["n_groups_li"]), str(L["n_groups_na"])
    N["n_ions"] = str(len(L["ion_counts"]))
    # learning
    N["mae_li"], N["r2_li"] = f2(L["li_cv"]["group_mae"]), f2(L["li_cv"]["group_r2"])
    N["mae_li_random"], N["mae_li_dummy"] = f2(L["li_cv"]["random_mae"]), f2(L["li_cv"]["dummy_mae"])
    N["mae_na"], N["r2_na"], N["bias_na"] = (
        f2(L["li_to_na"]["mae"]),
        f2(L["li_to_na"]["r2"]),
        signed(L["li_to_na"]["bias"]),
    )
    N["mae_na_dummy"] = f2(L["li_to_na"]["dummy_mae"])
    N["gt1_li"], N["gt1_na"] = pct(L["li_cv"]["frac_err_gt_1V"]), pct(L["li_to_na"]["frac_err_gt_1V"])
    N["mae_others"], N["n_others"] = f2(L["others_to_na"]["mae"]), f"{L['others_to_na']['n_train']:,}"
    P = L["pairs"]
    N["pairs_n"] = str(P["n"])
    N["pairs_data_abs"], N["pairs_pred_abs"] = (
        f2(abs(P["data_mean_vna_minus_vli"])),
        f2(abs(P["pred_na_minus_data_li"])),
    )
    N["pairs_insample"], N["pairs_oof"] = (
        signed(P["pred_na_minus_pred_li_insample"]),
        signed(P["pred_na_minus_pred_li_oof"]),
    )
    N["pairs_na_lower"] = pct(P["frac_na_lower"])
    LC = L["learning_curve"]
    N["lc_k0"], N["lc_k100"] = f2(LC["mae_mean"][0]), f2(LC["mae_mean"][-1])
    N["lc_others"], N["lc_size_matched"] = f2(LC["others_mae_mean"]), f2(LC["others_size_matched_mae_mean"])
    N["lc_size_n"] = f"{LC['size_matched_n_train']:,}"
    N["toy_pred"] = f"{L['toy']['pred_at_2']:.1f}"
    N["top_feature"] = L["top_features_li_model"][0]["name"].replace("MagpieData ", "")
    # distance
    N["n_feat_dist"], N["n_const"] = str(D["n_features_used"]), str(D["n_constant_in_li"])
    N["threshold"] = f"{D['threshold']:.1f}"
    N["flag_na"], N["flag_li"] = f"{100 * D['frac_na_flagged']:.0f}", f"{100 * D['frac_li_flagged']:.0f}"
    N["mae_li_flagged"], N["mae_li_noflag"] = f2(D["mae_li_flagged"]), f2(D["mae_li_not_flagged"])
    N["mae_na_flagged"], N["mae_na_noflag"] = f2(D["mae_na_flagged"]), f2(D["mae_na_not_flagged"])
    N["rho_na"], N["rho_li"] = signed(D["spearman_dist_abs_err_na"]), signed(D["spearman_dist_abs_err_li"])
    # screening, error shares, one transition metal left out, range of the Li model
    S = _json("screening.json")
    sl, sn = S["li_unseen_hosts"], S["na_li_model"]
    N["scr_target"], N["scr_top_share"] = f"{S['target_V']:.1f}", pct(S["top_share"])
    N["scr_n_li"], N["scr_n_top_li"], N["scr_n_target_li"] = (
        f"{sl['n']:,}",
        str(sl["top"]["n_selected"]),
        str(sl["n_target"]),
    )
    N["scr_base_li"], N["scr_base_na"] = pct(sl["base_rate"]), pct(sn["base_rate"])
    N["scr_top_prec_li"], N["scr_top_rec_li"] = pct(sl["top"]["precision"]), pct(sl["top"]["recall"])
    N["scr_top_enrich_li"] = f"{sl['top']['enrichment']:.1f}"
    N["scr_pred_prec_li"], N["scr_pred_rec_li"] = (
        pct(sl["predicted_above"]["precision"]),
        pct(sl["predicted_above"]["recall"]),
    )
    N["scr_top_prec_na"], N["scr_top_rec_na"] = pct(sn["top"]["precision"]), pct(sn["top"]["recall"])
    E = S["errors"]
    N["err_median_li"], N["err_median_na"] = f2(E["li_unseen_hosts"]["median"]), f2(E["na_li_model"]["median"])
    for lvl, key in (("0.3", "03"), ("0.5", "05"), ("1.0", "10")):
        N[f"err_{key}_li"] = pct(E["li_unseen_hosts"][f"within_{lvl}"])
        N[f"err_{key}_na"] = pct(E["na_li_model"][f"within_{lvl}"])
    LO = S["leave_element_out"]
    N["lto_n_el"], N["lto_min_n"], N["lto_pairs"] = (
        str(len(LO["elements"])),
        str(LO["min_reactions"]),
        f"{LO['n_pairs']:,}",
    )
    N["lto_mae"], N["lto_group"] = f2(LO["mae_left_out"]), f2(LO["mae_group_split"])
    worst = sorted(LO["elements"], key=lambda r: -r["mae_left_out"])[:3]
    N["lto_worst"] = ", ".join(f"{r['element']} {r['mae_left_out']:.2f} V" for r in worst)
    R = S["li_model_range"]
    N["gb_label_min"], N["gb_label_max"] = f2(R["label_min"]), f2(R["label_max"])
    N["gb_pred_min"], N["gb_pred_max"] = signed(R["pred_min"]), f2(R["pred_max"])
    dis, chg, ion = R["pred_min_reaction"]
    N["gb_min_reaction"] = f"{html_formula(dis)} → {html_formula(chg)} with {ion} as the working ion"
    # DFT
    N["V_pbe"], N["V_pbeu"] = f"{V['PBE|O1|base']:.3f}", f"{V['PBE+U|O1|base']:.3f}"
    N["V_pbeu_o3"] = f"{V['PBE+U|O3|base']:.3f}"
    N["V_pbe_conv"], N["V_pbeu_conv"] = f"{V['PBE|O1|converged']:.3f}", f"{V['PBE+U|O1|converged']:.3f}"
    conv = max(abs(V["PBE|O1|converged"] - V["PBE|O1|base"]), abs(V["PBE+U|O1|converged"] - V["PBE+U|O1|base"]))
    N["conv_mV"] = f"{1000 * conv:.0f}"
    minutes = [r["minutes"] for r in vt.load_dft().values()]
    N["dft_minutes"] = f"{min(minutes):.2f}–{max(minutes):.1f} min"
    co_o, li_o = dft_geometry()
    N["co_o_plane"], N["li_o_plane"] = f2(co_o), f2(li_o)
    # CHGNet
    fx, fr, sw = C["fixed_lattice"], C["cell_relaxed"], C["swapped_start"]
    # fixed lattices: O3 is CHGNet's lower CoO2 stacking, O1 the one of the DFT; free cells: O1 (swollen) is lower
    N["chg_li_fixed"], N["chg_li_fixed_o1"] = f2(fx["V_Li_O3"]), f2(fx["V_Li_O1"])
    N["chg_na_fixed_o1"] = f2(fx["V_Na_O1"])
    N["chg_li_free"], N["chg_na_free"] = f2(fr["V_Li_O1"]), f2(fr["V_Na_O1"])
    N["chg_swell_mV"] = f"{1000 * abs(fr['V_Li_O1'] - fx['V_Li_O1']):.0f}"
    N["chg_na_swapped"] = f2(sw["V_Na"])
    o1 = fr["energies"]["CoO2-O1"]
    N["coo2_swell"] = f"{100 * (o1['volume_per_atom'] / o1['volume_per_atom_start'] - 1):.0f} %"
    N["naco_co_o_swapped"], N["naco_co_o"] = (
        f2(sw["energies"]["NaCoO2"]["Co_O_A"]),
        f2(fr["energies"]["NaCoO2"]["Co_O_A"]),
    )
    N["naco_dE_meV"] = f"{1000 * (fr['energies']['NaCoO2']['E_per_fu'] - sw['energies']['NaCoO2']['E_per_fu']):.0f}"
    # MD
    A, T = DF["all_runs"]["arrhenius"], DF["all_runs"]["temperatures"]
    N["md_runs"] = str(len(DF["runs"]))
    N["md_Ea"], N["md_Ea_se"] = f"{A['Ea_eV']:.3f}", f"{A['Ea_stderr_eV']:.3f}"
    N["md_Ea_all"], N["md_Ea_all_se"] = f"{A['Ea_all_runs_eV']:.3f}", f"{A['Ea_all_runs_stderr_eV']:.3f}"
    At = DF["first_runs"]["arrhenius"]
    N["md_Ea_first"], N["md_Ea_first_se"] = f"{At['Ea_eV']:.3f}", f"{At['Ea_stderr_eV']:.3f}"
    N["md_D300"] = sci(A["D_300K_extrapolated_cm2_s"])
    for t in T:
        N[f"md_D{int(t['T'])}"] = sci(t["D_cm2_s"])
        N[f"md_D{int(t['T'])}_sd"] = sci(t["D_sd_cm2_s"])
    hot = T[-1]
    N["md_aniso_800"] = f"{hot['D_ab_cm2_s'] / hot['D_c_cm2_s']:.1f}"
    N["md_aniso_500"] = f"{T[0]['D_ab_cm2_s'] / T[0]['D_c_cm2_s']:.1f}"
    # page check cases and cost
    W = _json("web_check.json")
    N["n_web_cases"] = str(len(W))
    na = next(c for c in W if c["named"] and c["discharged"] == "NaCoO2")
    N["nacoo2_pred"] = f2(na["pred"])
    N["nacoo2_db"] = f2(next(x["v"] for x in L["lookup"]["NaCoO2"] if x["charged"] == "CoO2"))
    td = json.loads((paths.CALC / "timing" / "timing_dft.json").read_text(encoding="utf-8"))["runs"]
    tc = json.loads((paths.CALC / "timing" / "timing_chgnet.json").read_text(encoding="utf-8"))["runs"]
    big = max(td, key=lambda r: r["n_atoms"])
    t_chg = float(np.interp(big["n_atoms"], [r["n_atoms"] for r in tc], [r["seconds"] for r in tc]))
    N["t_dft_min"], N["n_dft_min"] = f"{td[0]['seconds']:.0f}", str(td[0]["n_atoms"])
    N["t_dft_max"], N["n_dft_max"] = f"{big['seconds']:.0f}", str(big["n_atoms"])
    N["t_chg_max"], N["dft_chg_ratio"] = f"{t_chg:.2f}", f"{big['seconds'] / t_chg:.0f}"
    N["t_ml_ms"] = f"{1000 * L['speed']['seconds_per_reaction']:.1f}"
    N["timing_minutes"] = f"~{(sum(r['seconds'] for r in td) + 6 * sum(r['seconds'] for r in tc)) / 60:.0f} min"
    N["lit_gga"], N["lit_ggau"], N["lit_hse"] = (f2(LITERATURE[k]) for k in ("GGA", "GGA+U", "HSE06"))
    N["exp"] = f"{LITERATURE['experiment']:.1f}"
    N["mp_licoo2"] = f2(materials_project_licoo2())
    N.update(extensions())
    return N


def interval(lo, hi):
    """'0.41–0.47' or '−0.27 to −0.15' (a dash between two negative numbers would read as a minus)."""
    if lo < 0 or hi < 0:
        return f"{signed(lo)} to {signed(hi)}"
    return f"{lo:.2f}–{hi:.2f}"


def _csv(path):
    return pd.read_csv(paths.RESULTS / path)


def extensions():
    """Numbers of the extension analyses (error ranges, model comparison, CHGNet pairs and the Na-data control,
    experimental benchmark, closed loop, Na-fraction curve)."""
    N = {}
    # error ranges
    U = _csv("uncertainty/uncertainty.csv")
    for q, res, key in (
        ("li_group_mae", "by_host", "ci_li_group"),
        ("li_random_mae", "by_row", "ci_li_random"),
        ("li_to_na_mae", "by_row", "ci_na"),
        ("li_to_na_mae", "by_host", "ci_na_host"),
        ("pair_gap_dft", "by_row", "ci_gap_dft"),
        ("pair_gap_dft", "by_host", "ci_gap_dft_host"),
        ("pair_gap_model", "by_row", "ci_gap_model"),
        ("pair_gap_model", "by_host", "ci_gap_model_host"),
        ("pair_gap_model_minus_dft", "by_row", "ci_gap_excess"),
    ):
        r = U[(U.quantity == q) & (U["resample"] == res)].iloc[0]  # U.resample is a method
        N[key] = interval(r.ci_low_V, r.ci_high_V)
        if q == "pair_gap_model_minus_dft":
            N["gap_excess"] = signed(r.value_V)
        if r.fold_sd_V == r.fold_sd_V:  # not NaN
            N[f"{key}_fold_sd"] = f"{r.fold_sd_V:.3f}"
    N["n_hosts_li"] = str(int(U[(U.quantity == "li_group_mae")].n_hosts.iloc[0]))
    # model comparison
    MS = _csv("model_comparison/model_scores.csv").set_index(["model", "test"])
    for m in ("ridge", "rf", "gbr", "gp", "mlp"):
        N[f"mc_{m}_li"] = f2(MS.loc[(m, "li_group_cv"), "mae_V"])
        N[f"mc_{m}_na"] = f2(MS.loc[(m, "li_to_na"), "mae_V"])
        N[f"mc_{m}_bias"] = signed(MS.loc[(m, "li_to_na"), "bias_V"])
        N[f"mc_{m}_gap"] = signed(MS.loc[(m, "pairs_gap"), "gap_mean_V"])
    CV = _csv("model_comparison/coverage.csv").set_index(["method", "split", "flag_group"])
    for m in ("rf_spread", "quantile_gbr", "conformal", "gp_std"):
        N[f"cov_{m}_li"] = f2(CV.loc[(m, "li_cv", "all"), "coverage"])
        N[f"cov_{m}_na"] = f2(CV.loc[(m, "na_test", "all"), "coverage"])
    for m in ("rf_spread", "gp_std"):
        N[f"width_{m}_na"] = f"{CV.loc[(m, 'na_test', 'all'), 'mean_width_V']:.1f}"
    # CHGNet on the matched pairs
    PS = _json("pairs_chgnet/summary.json")
    a, bid = PS["all_complete"], PS["all_four_from_battery_id"]
    N["pc_n"], N["pc_n_all"] = str(a["n"]), str(PS["n_pairs"])
    N["pc_gap_dft"], N["pc_gap_chg"], N["pc_gap_model"] = (
        signed(a["gap_dft_mean_V"]),
        signed(a["gap_chgnet_mean_V"]),
        signed(a["gap_model_mean_V"]),
    )
    N["pc_chg_minus_dft"] = signed(a["gap_chgnet_minus_dft_mean_V"])
    N["pc_chg_minus_dft_ci"] = interval(*a["gap_chgnet_minus_dft_ci95_V"])
    N["pc_model_minus_dft"] = signed(a["gap_model_minus_dft_mean_V"])
    N["pc_model_minus_dft_ci"] = interval(*a["gap_model_minus_dft_ci95_V"])
    N["pc_mae_gap_chg"], N["pc_mae_gap_model"] = f2(a["mae_gap_chgnet_vs_dft_V"]), f2(a["mae_gap_model_vs_dft_V"])
    N["pc_rho"], N["pc_rho_bid"], N["pc_n_bid"] = (
        f2(a["spearman_gap_chgnet_dft"]),
        f2(bid["spearman_gap_chgnet_dft"]),
        str(bid["n"]),
    )
    N["pc_mae_v_li"], N["pc_mae_v_na"] = f2(a["mae_v_chgnet_li_vs_dft_V"]), f2(a["mae_v_chgnet_na_vs_dft_V"])
    P5 = _json("pairs_chgnet/summary_fmax0.05.json")["all_complete"]
    N["pc5_n"], N["pc5_gap_chg"] = str(P5["n"]), signed(P5["gap_chgnet_mean_V"])
    # the Na-data control
    NF = _json("na_fraction/summary.json")
    C = NF["na_data_control"]
    N["ctl_gap_li"], N["ctl_gap_na"], N["ctl_gap_dft"] = (
        signed(C["gap_li_only_V"]),
        signed(C["gap_li_plus_other_na_hosts_V"]),
        signed(C["gap_dft_V"]),
    )
    N["ctl_excess_li"], N["ctl_excess_na"] = f2(abs(C["excess_li_only_V"])), signed(C["excess_li_plus_na_V"])
    N["ctl_excess_na_ci"] = interval(*C["excess_li_plus_na_ci95_V"])
    N["ctl_share"] = pct(C["share_of_excess_removed"])
    N["ctl_mae_na"] = f2(C["na_mae_li_plus_other_na_hosts_V"])
    # the control on the pairs CHGNet completed
    T = _csv("pairs_chgnet/pairs_chgnet.csv")
    done = T[T.converged & T.gap_chgnet_V.notna()]
    oof = _csv("na_fraction/na_oof.csv").set_index("row")
    from . import data as dt

    rows = dt.pair_na_rows(dt.load_clean(), pd.read_csv(paths.result("li_na_pairs.csv")))
    g_na = oof.loc[rows[done.pair.values], "pred_li_plus_other_na_hosts_V"].values - done.v_dft_li_V.values
    N["pc_gap_ctl"] = signed(float(np.mean(g_na)))
    # experimental benchmark
    BS = _csv("benchmark/benchmark_summary.csv").set_index(["method", "group"])
    for m, key in (("mp_dft_energies", "dft"), ("chgnet", "chg"), ("model", "model")):
        N[f"bx_{key}_common"] = f2(BS.loc[(m, "common"), "mae_V"])
        N[f"bx_{key}_common_bias"] = signed(BS.loc[(m, "common"), "bias_V"])
    for m, key in (("mp_dft_energies", "dft"), ("chgnet", "chg"), ("model", "model"), ("label", "label")):
        N[f"bx_{key}_with_label"] = f2(BS.loc[(m, "with_label"), "mae_V"])
    N["bx_label_with_label_bias"] = signed(BS.loc[("label", "with_label"), "bias_V"])
    N["bx_n_common"] = str(int(BS.loc[("model", "common"), "n"]))
    N["bx_n_label"] = str(int(BS.loc[("label", "with_label"), "n"]))
    N["bx_n_model_only"] = str(int(BS.loc[("model", "ok"), "n"] - BS.loc[("model", "common"), "n"]))
    N["bx_n_model_ok"], N["bx_model_ok"] = str(int(BS.loc[("model", "ok"), "n"])), f2(BS.loc[("model", "ok"), "mae_V"])
    N["bx_n_mp_match"], N["bx_mp_match"] = (
        str(int(BS.loc[("mp_dft", "ok"), "n"])),
        f2(BS.loc[("mp_dft", "ok"), "mae_V"]),
    )
    BC = _csv("benchmark/benchmark_calc.csv")
    lab = BC[(BC.quality == "ok") & BC.v_label_2019_V.notna() & BC.v_mp_dft_energies_V.notna()]
    worst = lab.loc[(lab.v_label_2019_V - lab.v_mp_dft_energies_V).abs().idxmax()]
    N["bx_label_vs_now"] = f2(abs(worst.v_label_2019_V - worst.v_mp_dft_energies_V))
    N["bx_worst_formula"] = html_formula(worst.formula_discharge)
    N["bx_worst_label"], N["bx_worst_now"] = f2(worst.v_label_2019_V), f2(worst.v_mp_dft_energies_V)
    N["bx_exact"] = str(int((BC.in_li_training == "exact").sum()))
    N["bx_n_rows"], N["bx_n_li"], N["bx_n_na"] = (
        str(len(BC)),
        str(int((BC.ion == "Li").sum())),
        str(int((BC.ion == "Na").sum())),
    )
    PE = _csv("benchmark/pairs_exp.csv")
    fe = PE[(PE.pair == "FePO4") & (PE.source == "strict")].iloc[0]
    vp = PE[(PE.pair == "V2(PO4)3") & (PE.source == "supplement")].iloc[0]
    for k, r in (("fe", fe), ("vp", vp)):
        N[f"bx_{k}_exp"], N[f"bx_{k}_chg"], N[f"bx_{k}_model"] = (
            signed(r.gap_exp_V),
            signed(r.gap_chgnet_V),
            signed(r.gap_model_V),
        )
    N["bx_fe_dft"] = signed(fe.gap_mp_dft_energies_V)
    SU = _csv("benchmark/benchmark_supplement.csv").set_index("id")
    N["bx_l10_chg"], N["bx_n02_chg"] = f2(SU.loc["L10", "v_chgnet_V"]), f2(SU.loc["N02", "v_chgnet_V"])
    N["bx_l10_exp"], N["bx_n02_exp"] = f"{SU.loc['L10', 'v_exp_V']:.1f}", f"{SU.loc['N02', 'v_exp_V']:.1f}"
    # closed loop
    CP = json.loads((paths.CALC / "closed_loop" / "candidate_pool.json").read_text(encoding="utf-8"))
    N["cl_n"], N["cl_green"] = f"{CP['n_candidates']:,}", str(CP["n_green"])
    N["cl_n_red"], N["cl_n_gn_pool"] = f"{CP['n_eligible']['red']:,}", str(CP["n_eligible"]["green_narrow"])
    CS = _json("closed_loop/summary.json")
    for s, key in (("green_narrow", "gn"), ("green_wide", "gw"), ("red", "red")):
        N[f"cl_chg_{key}"] = f2(CS["by_stratum_chgnet"][s]["mae_model_V"])
        d = CS["by_stratum_dft"][s]
        if d:
            N[f"cl_dft_{key}"], N[f"cl_dft_{key}_n"] = f2(d["mae_model_V"]), str(d["n"])
            N[f"cl_dft_{key}_bias"] = signed(d["bias_model_V"])
    pr = CS["red_vs_green_permutation"]
    N["cl_p_chg"], N["cl_p_dft"] = f2(pr["v_chgnet_V"]["p_one_sided"]), f2(pr["v_dft_start_V"]["p_one_sided"])
    N["cl_chg_dft_mae"], N["cl_chg_dft_bias"] = f2(CS["chgnet_vs_dft"]["mae_V"]), signed(CS["chgnet_vs_dft"]["bias_V"])
    CL = _csv("closed_loop/closed_loop.csv")
    red = CL[CL.flag == "red"]
    N["cl_red_halfwidth"] = f"{float(((red.hi90_V - red.lo90_V) / 2).mean()):.1f}"
    N["cl_n_dft"] = str(int(CL.v_dft_start_V.notna().sum()))
    N["cl_dft_max_atoms"] = str(int(CL[CL.v_dft_start_V.notna()].n_atoms.max()))
    # Na-fraction curve
    S = _csv("na_fraction/na_fraction_summary.csv").set_index(["strategy", "frac"])
    for f, key in ((0.05, "05"), (0.1, "10"), (0.25, "25"), (0.5, "50")):
        N[f"nf_rand_{key}"], N[f"nf_far_{key}"] = (
            f2(S.loc[("random", f), "mae_mean_V"]),
            f2(S.loc[("farthest", f), "mae_mean_V"]),
        )
        N[f"nf_rand_{key}_n"] = f"{S.loc[('random', f), 'n_na_train_mean']:.0f}"
        N[f"nf_far_{key}_n"] = f"{S.loc[('farthest', f), 'n_na_train_mean']:.0f}"
    N["nf_rand_50_gap"] = signed(S.loc[("random", 0.5), "pair_gap_mean_V"])
    # CHGNet run to run (calc/chgnet_repeats)
    RP = _json("chgnet_repeats/summary.json")
    st, ps = RP["structures"], RP["pair_shift_spread"]
    by_run = RP["pairs_by_run"]
    N["rp_n_repeats"] = str(len(RP["runs"]) - 1)
    N["rp_n_struct"] = str(sum(v["n_structures"] for v in st.values()))
    spread = pd.read_csv(paths.RESULTS / "chgnet_repeats" / "structures.csv").spread_meV
    N["rp_spread_median"] = f"{spread.median():.2f}"  # all relaxations of the extensions
    N["rp_stored_max"] = f"{max(v['max_stored_above_lowest_meV'] for v in st.values()):.0f}"
    N["rp_pair_n1"], N["rp_pair_max"] = str(ps["n_above_1_mV"]), f"{ps['max_mV']:.0f}"
    N["rp_mean_range"] = f"{RP['mean_shift_range_over_runs_mV']:.1f}"
    N["rp_lowest_diff"] = f"{1000 * abs(by_run['lowest']['mean_shift_V'] - by_run['stored']['mean_shift_V']):.2f}"
    N["rp_bench"], N["rp_closed"] = f"{RP['benchmark_max_spread_mV']:.1f}", f"{RP['closed_loop_max_spread_mV']:.1f}"
    N["nf_all"], N["nf_all_gap"] = f2(S.loc[("all", 1.0), "mae_mean_V"]), signed(S.loc[("all", 1.0), "pair_gap_mean_V"])
    N["nf_all_n"] = f"{S.loc[('all', 1.0), 'n_na_train_mean']:.0f}"
    return N

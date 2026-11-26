"""Figures of the README, drawn from the tables of figure_data.py (which scripts/export_figure_data.py also writes to
results/figure_data/ as CSV, so the same data can be redrawn elsewhere).

Journal style of the author's other repositories: 14 cm wide, 300 dpi, white background, serif text (Liberation
Serif, or the metrically identical Times New Roman) with STIX math, ticks inward on all four sides, framed legends;
tick and legend text 9.5 pt, axis titles 10.5 pt. One colour per kind of tool in every figure and in the page.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

from . import figure_data as fd  # noqa: E402
from . import paths  # noqa: E402

W_CM = 14.0
FS, FS_LAB = 9.5, 10.5
INK, GRAY, LIGHT = "#000000", "#5a5a5a", "#bdbdbd"
_INSTALLED = {f.name for f in font_manager.fontManager.ttflist}
SERIF = [f for f in ("Liberation Serif", "Times New Roman") if f in _INSTALLED] + ["DejaVu Serif"]
plt.rcParams.update(
    {
        "font.family": SERIF,
        "font.size": FS,
        "mathtext.fontset": "stix",
        "axes.labelsize": FS_LAB,
        "axes.titlesize": FS,
        "xtick.labelsize": FS,
        "ytick.labelsize": FS,
        "legend.fontsize": FS - 0.5,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.5,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.minor.width": 0.6,
        "ytick.minor.width": 0.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 4,
        "ytick.major.size": 4,
        "xtick.minor.size": 2,
        "ytick.minor.size": 2,
        "legend.frameon": True,
        "legend.fancybox": False,
        "legend.edgecolor": INK,
        "legend.framealpha": 1,
        "legend.facecolor": "white",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.unicode_minus": True,
        "axes.edgecolor": INK,
    }
)
COLORS = {
    "li": "#2a78d6",
    "na": "#d03b3b",
    "dft": "#eb6834",
    "chgnet": "#1baf7a",
    "others": "#6250d6",
    "lit": "#8c8c8c",
    "exp": "#141412",
}


def newfig(aspect, ncols=1, **kw):
    """A figure W_CM wide whose height is `aspect` times its width."""
    w = W_CM / 2.54
    return plt.subplots(1, ncols, figsize=(w, w * aspect), layout="constrained", **kw)


def save(fig, name):
    paths.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(paths.FIGURES / name, dpi=300)
    plt.close(fig)


def panel(ax, letter, title):
    ax.set_title(f"({letter}) {title}", loc="left")


def li_to_na():
    """(a) Out-of-sample predictions against the database voltage; (b) the Na - Li shift of matched hosts."""
    Ta, na_ = fd.li_to_na_a()
    Tb, nb = fd.li_to_na_b()
    li, na = Ta[Ta.set == "li_unseen_host"], Ta[Ta.set == "na"]
    fig, (a, b) = newfig(0.47, ncols=2)
    lim = (0, 6.2)
    a.scatter(li.v_database_V, li.v_predicted_V, s=4, lw=0, alpha=0.45, color=COLORS["li"], label="Li, unseen hosts")
    a.scatter(na.v_database_V, na.v_predicted_V, s=7, lw=0, alpha=0.8, color=COLORS["na"], label="Na")
    a.plot(lim, lim, color=INK, lw=0.8)
    a.set(xlim=lim, ylim=lim, aspect="equal", xlabel="database voltage (V)", ylabel="predicted voltage (V)")
    a.legend(loc="upper left", markerscale=2.5, handletextpad=0.2, borderpad=0.3)
    a.text(6.0, 0.2, f"MAE\nLi {na_['mae_li_V']:.2f} V\nNa {na_['mae_na_V']:.2f} V", ha="right", va="bottom")
    panel(a, "a", "Model trained on Li only")
    bins = np.array(nb["histogram_bins_V"])
    b.hist(Tb.shift_database_V, bins=bins, color=INK, alpha=0.55, label="database")
    b.hist(Tb.shift_model_V, bins=bins, histtype="step", lw=1.4, color=COLORS["na"], label="Li-trained model")
    b.axvline(nb["mean_shift_database_V"], color=INK, ls="--", lw=1)
    b.axvline(nb["mean_shift_model_V"], color=COLORS["na"], ls="--", lw=1)
    b.set(xlabel=r"$V_\mathrm{Na} - V_\mathrm{Li}$, same host (V)", ylabel="hosts")
    b.set_ylim(0, b.get_ylim()[1] * 1.45)
    b.legend(loc="upper left")
    panel(b, "b", f"{nb['n_hosts']} matched hosts")
    save(fig, "li_to_na.png")


def licoo2_methods():
    """LiCoO2 average voltage (0 <= x <= 1) by method."""
    T, notes = fd.licoo2_voltage()  # CHGNet with the O1 CoO2 of the DFT rows: the bars differ by method and cell only
    kind_color = {"literature": COLORS["lit"], "gpaw": COLORS["dft"], "chgnet": COLORS["chgnet"]}
    rows = [(r.method, r.voltage_V, kind_color[r.kind]) for r in T.itertuples()]
    fig, ax = newfig(0.5)
    y = np.arange(len(rows))[::-1]
    for yi, (_name, v, c) in zip(y, rows, strict=True):
        ax.barh(yi, v, color=c, height=0.62)
        ax.text(v + 0.03, yi, f"{v:.2f}", va="center")
    ax.axvline(notes["experiment_V"], color=COLORS["exp"], ls="--", lw=1)
    ax.text(notes["experiment_V"] + 0.02, y[0] + 0.45, "experiment", va="top")
    ax.set_yticks(y, [r[0] for r in rows])
    ax.tick_params(axis="y", which="both", left=False, right=False)
    ax.set(xlim=(3.0, 4.85), xlabel=r"average voltage of Li$_x$CoO$_2$, $0 \leq x \leq 1$ (V)")
    save(fig, "licoo2_voltage.png")


def learning_curve():
    T, n = fd.learning_curve()
    fig, ax = newfig(0.5)
    ax.errorbar(
        T.k_na_reactions_added,
        T.mae_mean_V,
        yerr=T.mae_sd_V,
        fmt="o-",
        color=COLORS["na"],
        capsize=3,
        ms=4,
        label="Li + $k$ Na reactions",
    )
    ax.axhline(
        n["others_mae_V"],
        color=COLORS["others"],
        ls="--",
        lw=1.2,
        label=f"all other ions, Na never the ion ({n['others_n_train']:,} reactions)",
    )
    ax.axhline(
        n["others_size_matched_mae_V"],
        color=COLORS["others"],
        ls=":",
        lw=1.4,
        label=f"other ions, subsampled to {n['size_matched_n_train']:,} reactions",
    )
    ax.axhline(n["li_unseen_hosts_mae_V"], color=COLORS["li"], ls="-.", lw=1, label="Li model on unseen Li hosts")
    ax.set(xlabel="Na reactions added to the 2,043 Li reactions, $k$", ylabel="MAE on held-out Na hosts (V)")
    ax.set_ylim(0.40, 0.75)
    ax.legend(loc="upper right")
    save(fig, "learning_curve.png")


def distance():
    Ta, na_ = fd.distance_a()
    Tb, _ = fd.distance_b()
    fig, (a, b) = newfig(0.45, ncols=2)
    bins = np.array(na_["histogram_bins"])
    a.hist(Ta.distance[Ta.set == "li_unseen_host"], bins=bins, color=COLORS["li"], alpha=0.65, label="Li, unseen hosts")
    a.hist(Ta.distance[Ta.set == "na"], bins=bins, color=COLORS["na"], alpha=0.55, label="Na")
    a.axvline(na_["threshold"], color=INK, ls="--", lw=1)
    a.set(xscale="log", xlabel="distance to the 5 nearest Li reactions", ylabel="reactions")
    a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.legend(loc="upper right")
    panel(a, "a", "Distance to the training data")
    x = np.arange(len(Tb))
    b.plot(x, Tb.mae_pooled_V, "o-", color=INK, ms=4, label="Li and Na pooled")
    b.plot(x, Tb.mae_li_V, "s--", color=COLORS["li"], ms=3.5, label="Li only")
    b.set_ylim(0.22, 0.74)
    for xi, q in zip(x, Tb.itertuples(), strict=True):
        b.text(xi, 0.245, f"{100 * q.share_na:.0f} %", ha="center", va="bottom", color=COLORS["na"])
    b.set_xticks(x, [f"{q.distance_low:.1f}–{q.distance_high:.1f}" for q in Tb.itertuples()], rotation=35, ha="right")
    b.set(xlabel="distance bin (equal counts)", ylabel="mean absolute error (V)", xlim=(-0.7, len(x) - 0.4))
    b.legend(loc="upper left")
    panel(b, "b", "Error against distance")
    save(fig, "distance.png")


def screening():
    """(a) Gain curve of a screen ranked by the model; (b) error with one transition metal left out of training."""
    Ta, S = fd.screening_a()
    Tb, _ = fd.screening_b()
    fig, (a, b) = newfig(0.45, ncols=2)
    for key, set_, label in (
        ("li", "li_unseen_host", "Li, unseen hosts"),
        ("na", "na_li_model", "Na, Li-trained model"),
    ):
        g = Ta[Ta.set == set_]
        a.plot(g.share_checked, g.share_found, color=COLORS[key], label=label)
    a.plot([0, 1], [0, 1], color=GRAY, lw=0.8, ls=":", label="random order")
    top = S["top_share"]
    a.axvline(top, color=INK, ls="--", lw=0.8)
    a.text(top + 0.02, 0.97, f"top {100 * top:.0f} %", va="top")
    a.set(
        xlim=(0, 1),
        ylim=(0, 1.02),
        xlabel="share of candidates checked, best first",
        ylabel=f"share of $V \\geq$ {S['target_V']:.1f} V found",
    )
    a.legend(loc="lower right")
    panel(a, "a", "Screening by predicted voltage")
    rows = list(Tb.itertuples())
    y = np.arange(len(rows))[::-1]
    for yi, r in zip(y, rows, strict=True):
        b.plot([r.mae_host_held_out_V, r.mae_metal_held_out_V], [yi, yi], color=LIGHT, lw=2, zorder=1)
    b.scatter(
        [r.mae_host_held_out_V for r in rows],
        y,
        s=18,
        facecolor="white",
        edgecolor=COLORS["li"],
        zorder=2,
        label="host held out",
    )
    b.scatter([r.mae_metal_held_out_V for r in rows], y, s=18, color=COLORS["li"], zorder=3, label="metal held out")
    b.set_yticks(y, [f"{r.element} ({r.n_reactions})" for r in rows])
    b.tick_params(axis="y", which="both", left=False, right=False)
    # an empty band below the metals holds the legend
    b.set(xlabel="mean absolute error (V)", xlim=(0.2, 0.75), ylim=(-2.5, len(rows) - 0.4))
    b.legend(loc="lower center", ncol=2, handletextpad=0.2, columnspacing=1.0, borderpad=0.3)
    panel(b, "b", "A transition metal never seen")
    save(fig, "screening.png")


def diffusion():
    Ta, _ = fd.diffusion_a()
    Tb, arr = fd.diffusion_b()
    shades = {500: "#f2b48a", 600: "#eb8a4f", 700: "#d0581f", 800: "#8c3510"}
    fig, (a, b) = newfig(0.45, ncols=2)
    for T in sorted(Ta.T_K.unique()):
        m = Ta[Ta.T_K == T]
        a.plot(m.t_ps, m.msd_mean_A2, color=shades[T], label=f"{T} K")
    a.set(xlabel="time lag (ps)", ylabel=r"Li mean-squared displacement (Å$^2$)", xlim=(0, None), ylim=(0, None))
    a.legend(loc="upper left")
    panel(a, "a", "MSD, mean of the runs")
    for T in sorted(Tb.T_K.unique()):
        x = 1000 / T
        runs, mean = Tb[(Tb.T_K == T) & (Tb.kind == "run")], Tb[(Tb.T_K == T) & (Tb.kind == "mean")].iloc[0]
        b.plot([x] * len(runs), runs.D_cm2_s.values * 1e5, "o", ms=3, mfc="none", color=shades[T])
        b.errorbar(
            x,
            mean.D_cm2_s * 1e5,
            yerr=(mean.D_sd_cm2_s if mean.D_sd_cm2_s == mean.D_sd_cm2_s else 0) * 1e5,
            fmt="s",
            ms=5,
            capsize=3,
            color=shades[T],
            mec=INK,
            mew=0.6,
        )
    xx = np.linspace(1000 / 820, 1000 / 480, 50)
    b.plot(
        xx, np.exp(arr["lnD0_cm2_s"] - arr["Ea_eV"] / (arr["k_B_eV_per_K"] * 1000 / xx)) * 1e5, color=INK, lw=1, ls="--"
    )
    b.set(yscale="log", xlabel="1000 / T (K$^{-1}$)", ylabel=r"$D$ (10$^{-5}$ cm$^2$ s$^{-1}$)", ylim=(0.45, 3.4))
    b.yaxis.set_major_locator(FixedLocator([0.5, 1, 2, 3]))
    b.yaxis.set_minor_locator(NullLocator())
    b.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    b.text(
        0.97,
        0.95,
        f"$E_a$ = {arr['Ea_eV']:.3f} ± {arr['Ea_stderr_eV']:.3f} eV",
        transform=b.transAxes,
        ha="right",
        va="top",
    )
    panel(b, "b", "Arrhenius")
    save(fig, "li3n_diffusion.png")


ALL = [li_to_na, licoo2_methods, learning_curve, distance, screening, diffusion]

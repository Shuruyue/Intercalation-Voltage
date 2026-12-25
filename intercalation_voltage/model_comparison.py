"""Model comparison: is the Li -> Na drop (0.44 -> 0.58 V) a property of boosted trees or of composition-only
features, and do 90 % prediction intervals stay calibrated on Na?

Five models on the same 266 features, scored three ways with the folds of learning.group_cv:
  li_group_cv : Li reactions, 5-fold GroupKFold by host system, out-of-fold predictions
  li_to_na    : trained on every Li reaction, tested on every Na reaction
  pairs_gap   : the 127 matched hosts, mean of (model Na prediction - DFT Li value), against the DFT -0.213 V
Four 90 % intervals: the spread of the random-forest trees, quantile boosting, a grouped conformal interval and the
Gaussian-process standard deviation. The conformal one takes the split-conformal rank (conformal_q) of inner-fold
residuals but puts the interval around the model refitted on the whole outer training fold: the K-fold form of the
jackknife interval, not the CV+ of Barber et al. (2021), which uses the predictions of the fold models at the new
point. It has no finite-sample guarantee, so its coverage is measured. Its SETTINGS text still says "grouped split
conformal": the text is part of the checkpoint key, and changing it would only force a refit that gives the same
numbers. Coverage is reported for all reactions and separately for the green and red reactions of the distance check
(distance.json threshold).

Outputs in results/model_comparison/: model_scores.csv, predictions.csv, intervals.csv, coverage.csv, summary.json.
Every fit is checkpointed in results/model_comparison/checkpoints/ (arrays only, .npz); a rerun with unchanged settings
reuses them.
"""

import hashlib
import json
import math
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import data as dt
from . import learning as ln
from . import paths, provenance

OUT = paths.RESULTS / "model_comparison"
CKPT = OUT / "checkpoints"
SEED = 0
NOMINAL = 0.90
Z90 = 1.6448536269514722  # standard normal quantile at 0.95
MODELS = ("ridge", "rf", "gbr", "gp", "mlp")
METHODS = ("rf_spread", "quantile_gbr", "conformal", "gp_std")
SETTINGS = {
    "ridge": "VarianceThreshold(std>1e-9) + StandardScaler + RidgeCV(alphas=logspace(-3,3,13))",
    "rf": "RandomForestRegressor(n_estimators=500, min_samples_leaf=2, n_jobs=-1, random_state=0)",
    "gbr": f"GradientBoostingRegressor({ln.PARAMS})",
    "gp": "VarianceThreshold + StandardScaler + GPR(ConstantKernel()*RBF(10.0)+WhiteKernel(0.1), normalize_y=True, "
    "n_restarts_optimizer=2, random_state=0)",
    "mlp": "VarianceThreshold + StandardScaler + MLPRegressor((128, 64), alpha=1e-3, early_stopping=True, "
    "max_iter=2000, random_state=0)",
    "quantile_gbr": f"GradientBoostingRegressor(loss='quantile', alpha=0.05 / 0.95, {ln.PARAMS})",
    "conformal": "grouped split conformal: inner GroupKFold(4) inside each outer training fold, q = ceil(0.9(n+1))-th "
    "smallest |y - y_hat|; Na: q from all Li out-of-fold residuals",
    "rf_spread": "5th to 95th percentile of the 500 tree predictions",
    "gp_std": "y_hat +- 1.645 sigma (predictive, includes the white-noise term)",
}


def _prep():
    # constant features (std 0 in the training fold) cannot be standardized; variance threshold = (1e-9)^2
    return [VarianceThreshold(threshold=1e-18), StandardScaler()]


def make(name):
    if name == "ridge":
        return make_pipeline(*_prep(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
    if name == "rf":
        return RandomForestRegressor(n_estimators=500, min_samples_leaf=2, n_jobs=-1, random_state=SEED)
    if name == "gbr":
        return ln.model()
    if name == "gp":
        kernel = ConstantKernel() * RBF(10.0) + WhiteKernel(0.1)
        gp = GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=2, random_state=SEED)
        return make_pipeline(*_prep(), gp)
    if name == "mlp":
        mlp = MLPRegressor(
            hidden_layer_sizes=(128, 64), alpha=1e-3, early_stopping=True, max_iter=2000, random_state=SEED
        )
        return make_pipeline(*_prep(), mlp)
    raise ValueError(name)


def quantile_model(alpha):
    return GradientBoostingRegressor(loss="quantile", alpha=alpha, **ln.PARAMS)


def conformal_q(residuals, level=NOMINAL):
    """The ceil(level (n + 1))-th smallest absolute residual (split conformal quantile)."""
    r = np.sort(np.abs(residuals))
    k = math.ceil(level * (len(r) + 1))
    return float(r[min(k, len(r)) - 1])


def _key(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def cached(name, settings, compute, force=False):
    """Load checkpoints/<name>.npz if it was made with the same settings; else compute and save it."""
    CKPT.mkdir(parents=True, exist_ok=True)
    f = CKPT / f"{name}.npz"
    key = _key(name, settings)
    if f.exists() and not force:
        z = np.load(f)
        if str(z["key"]) == key:
            return {k: z[k] for k in z.files if k != "key"}
    out = compute()
    np.savez(f, key=key, **out)
    return out


def split_data():
    d = dt.load()
    X, y, ion, group = d["X"], d["y"], d["ion"], d["group"]
    li, na = ion == "Li", ion == "Na"
    rows = np.arange(len(y))
    folds = list(GroupKFold(n_splits=5).split(X[li], y[li], group[li]))
    fold_id = np.zeros(int(li.sum()), dtype=int)
    for k, (_, te) in enumerate(folds):
        fold_id[te] = k
    return {
        "X": X,
        "y": y,
        "ion": ion,
        "group": group,
        "li": li,
        "na": na,
        "rows": rows,
        "folds": folds,
        "fold_id": fold_id,
    }


def fit_model(name, S, force=False):
    """Out-of-fold Li predictions, Na predictions of the all-Li fit, and its fit time; RF: the tree quantiles too,
    GP: the predictive standard deviations."""
    X, y, li, na, folds = S["X"], S["y"], S["li"], S["na"], S["folds"]
    Xl, yl, Xn = X[li], y[li], X[na]

    def compute():
        oof = np.zeros(len(yl))
        out = {}
        if name == "rf":
            out["oof_lo"], out["oof_hi"] = np.zeros(len(yl)), np.zeros(len(yl))
        if name == "gp":
            out["oof_std"] = np.zeros(len(yl))
        for tr, te in folds:
            m = make(name).fit(Xl[tr], yl[tr])
            if name == "gp":
                oof[te], out["oof_std"][te] = m.predict(Xl[te], return_std=True)
            else:
                oof[te] = m.predict(Xl[te])
            if name == "rf":
                trees = np.stack([t.predict(Xl[te]) for t in m.estimators_])
                out["oof_lo"][te], out["oof_hi"][te] = np.percentile(trees, [5, 95], axis=0)
        t0 = time.time()
        m = make(name).fit(Xl, yl)
        fit_s = time.time() - t0
        if name == "gp":
            na_pred, out["na_std"] = m.predict(Xn, return_std=True)
            gp = m[-1]
            out["kernel"] = np.array(str(gp.kernel_))
        else:
            na_pred = m.predict(Xn)
        if name == "rf":
            trees = np.stack([t.predict(Xn) for t in m.estimators_])
            out["na_lo"], out["na_hi"] = np.percentile(trees, [5, 95], axis=0)
        if name == "ridge":
            out["alpha"] = np.array(float(m[-1].alpha_))
        out.update(oof=oof, na_pred=na_pred, fit_seconds=np.array(fit_s))
        return out

    return cached(name, SETTINGS[name], compute, force)


def fit_quantile(S, force=False):
    X, y, li, na, folds = S["X"], S["y"], S["li"], S["na"], S["folds"]
    Xl, yl, Xn = X[li], y[li], X[na]

    def compute():
        out = {"oof_lo": np.zeros(len(yl)), "oof_hi": np.zeros(len(yl))}
        for tr, te in folds:
            out["oof_lo"][te] = quantile_model(0.05).fit(Xl[tr], yl[tr]).predict(Xl[te])
            out["oof_hi"][te] = quantile_model(0.95).fit(Xl[tr], yl[tr]).predict(Xl[te])
        out["na_lo"] = quantile_model(0.05).fit(Xl, yl).predict(Xn)
        out["na_hi"] = quantile_model(0.95).fit(Xl, yl).predict(Xn)
        return out

    return cached("quantile_gbr", SETTINGS["quantile_gbr"], compute, force)


def fit_conformal(S, gbr, force=False):
    """q per outer fold from inner GroupKFold(4) residuals of the boosted trees; Na: q from all Li OOF residuals."""
    X, y, li, group, folds = S["X"], S["y"], S["li"], S["group"], S["folds"]
    Xl, yl, gl = X[li], y[li], group[li]

    def compute():
        q_fold = np.zeros(len(folds))
        for k, (tr, _) in enumerate(folds):
            inner = np.zeros(len(tr))
            for itr, ite in GroupKFold(n_splits=4).split(Xl[tr], yl[tr], gl[tr]):
                inner[ite] = ln.model().fit(Xl[tr][itr], yl[tr][itr]).predict(Xl[tr][ite])
            q_fold[k] = conformal_q(yl[tr] - inner)
        q_na = conformal_q(yl - gbr["oof"])
        return {"q_fold": q_fold, "q_na": np.array(q_na)}

    return cached("conformal", SETTINGS["conformal"], compute, force)


def scores(y, p):
    e = p - y
    return {
        "mae_V": float(np.mean(np.abs(e))),
        "rmse_V": float(np.sqrt(np.mean(e**2))),
        "r2": ln.r2(y, p),
        "bias_V": float(e.mean()),
        "frac_err_gt_1V": float(np.mean(np.abs(e) > 1.0)),
    }


def pair_rows(S):
    """Feature-matrix rows of the Na reaction of each of the 127 matched pairs, in the order of li_na_pairs.csv."""
    P = pd.read_csv(ln.LI_NA_PAIRS_CSV)
    return P, dt.pair_na_rows(dt.load_clean(), P)


def run(force=False, verbose=True):
    t_start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    S = split_data()
    y, li, na, rows, ion, group = S["y"], S["li"], S["na"], S["rows"], S["ion"], S["group"]
    yl, yn = y[li], y[na]
    D = json.loads(paths.result("distance.json").read_text(encoding="utf-8"))
    thr = float(D["threshold"])
    dist = np.load(paths.result("distance_arrays.npz"))
    cv_dist, d_na = dist["cv_dist"], dist["d_na"]

    fits = {}
    for name in MODELS:
        t0 = time.time()
        fits[name] = fit_model(name, S, force)
        if verbose:
            print(f"{name}: {time.time() - t0:.0f} s", flush=True)
    qg = fit_quantile(S, force)
    cf = fit_conformal(S, fits["gbr"], force)
    if verbose:
        print("intervals done", flush=True)

    # scores
    P, prow = pair_rows(S)
    na_pos = {r: k for k, r in enumerate(rows[na])}
    pidx = np.array([na_pos[r] for r in prow])
    score_rows = []
    for name in MODELS:
        f = fits[name]
        fit_s = float(f["fit_seconds"])
        score_rows.append(
            {
                "model": name,
                "test": "li_group_cv",
                "n": int(len(yl)),
                **scores(yl, f["oof"]),
                "gap_mean_V": None,
                "fit_seconds": fit_s,
            }
        )
        score_rows.append(
            {
                "model": name,
                "test": "li_to_na",
                "n": int(len(yn)),
                **scores(yn, f["na_pred"]),
                "gap_mean_V": None,
                "fit_seconds": fit_s,
            }
        )
        gap = float(np.mean(f["na_pred"][pidx] - P.v_li.values))
        score_rows.append(
            {
                "model": name,
                "test": "pairs_gap",
                "n": int(len(P)),
                "mae_V": None,
                "rmse_V": None,
                "r2": None,
                "bias_V": None,
                "frac_err_gt_1V": None,
                "gap_mean_V": gap,
                "fit_seconds": fit_s,
            }
        )
    cols = ["model", "test", "n", "mae_V", "rmse_V", "r2", "bias_V", "frac_err_gt_1V", "gap_mean_V", "fit_seconds"]
    scores_df = pd.DataFrame(score_rows)[cols]
    scores_df.to_csv(OUT / "model_scores.csv", index=False, lineterminator="\n")

    # predictions
    pred_rows = []
    li_rows, na_rows_idx = rows[li], rows[na]
    for name in MODELS:
        f = fits[name]
        pred_rows.append(
            pd.DataFrame(
                {
                    "row": li_rows,
                    "ion": ion[li],
                    "group": group[li],
                    "split": "li_cv",
                    "fold": S["fold_id"],
                    "y_V": yl,
                    "model": name,
                    "pred_V": f["oof"],
                }
            )
        )
        pred_rows.append(
            pd.DataFrame(
                {
                    "row": na_rows_idx,
                    "ion": ion[na],
                    "group": group[na],
                    "split": "na_test",
                    "fold": pd.array([pd.NA] * len(yn), dtype="Int64"),
                    "y_V": yn,
                    "model": name,
                    "pred_V": f["na_pred"],
                }
            )
        )
    pred_df = pd.concat(pred_rows, ignore_index=True)
    pred_df["fold"] = pred_df["fold"].astype("Int64")
    pred_df.to_csv(OUT / "predictions.csv", index=False, lineterminator="\n")

    # intervals
    g, r, gp = fits["gbr"], fits["rf"], fits["gp"]
    q_li = cf["q_fold"][S["fold_id"]]
    q_na = float(cf["q_na"])
    iv = {
        "rf_spread": ((r["oof"], r["oof_lo"], r["oof_hi"]), (r["na_pred"], r["na_lo"], r["na_hi"])),
        "quantile_gbr": ((g["oof"], qg["oof_lo"], qg["oof_hi"]), (g["na_pred"], qg["na_lo"], qg["na_hi"])),
        "conformal": (
            (g["oof"], g["oof"] - q_li, g["oof"] + q_li),
            (g["na_pred"], g["na_pred"] - q_na, g["na_pred"] + q_na),
        ),
        "gp_std": (
            (gp["oof"], gp["oof"] - Z90 * gp["oof_std"], gp["oof"] + Z90 * gp["oof_std"]),
            (gp["na_pred"], gp["na_pred"] - Z90 * gp["na_std"], gp["na_pred"] + Z90 * gp["na_std"]),
        ),
    }
    iv_rows, cov_rows = [], []
    for m in METHODS:
        for split, yy, dd, rr, (p, lo, hi) in (
            ("li_cv", yl, cv_dist, li_rows, iv[m][0]),
            ("na_test", yn, d_na, na_rows_idx, iv[m][1]),
        ):
            flag = np.where(dd > thr, "red", "green")
            iv_rows.append(
                pd.DataFrame(
                    {
                        "row": rr,
                        "split": split,
                        "method": m,
                        "y_V": yy,
                        "pred_V": p,
                        "lo90_V": lo,
                        "hi90_V": hi,
                        "dist": dd,
                        "flag": flag,
                    }
                )
            )
            inside = (yy >= lo) & (yy <= hi)
            for fg in ("all", "green", "red"):
                s = np.ones(len(yy), dtype=bool) if fg == "all" else flag == fg
                cov_rows.append(
                    {
                        "method": m,
                        "split": split,
                        "flag_group": fg,
                        "n": int(s.sum()),
                        "nominal": NOMINAL,
                        "coverage": float(inside[s].mean()) if s.any() else None,
                        "mean_width_V": float((hi - lo)[s].mean()) if s.any() else None,
                    }
                )
    iv_df = pd.concat(iv_rows, ignore_index=True)
    iv_df.to_csv(OUT / "intervals.csv", index=False, lineterminator="\n")
    cov_df = pd.DataFrame(cov_rows)
    cov_df.to_csv(OUT / "coverage.csv", index=False, lineterminator="\n")

    # acceptance checks: the boosted trees reproduce learning.json; conformal coverage on Li near 90 %
    L = json.loads(ln.LEARNING_JSON.read_text(encoding="utf-8"))
    sc = scores_df.set_index(["model", "test"])
    cov_li = cov_df[(cov_df.split == "li_cv") & (cov_df.flag_group == "all")].set_index("method").coverage
    adaptive = [m for m in METHODS if m != "conformal"]
    checks = {
        "gbr_li_group_cv_mae": {"now": sc.loc[("gbr", "li_group_cv"), "mae_V"], "stored": L["li_cv"]["group_mae"]},
        "gbr_li_to_na_mae": {"now": sc.loc[("gbr", "li_to_na"), "mae_V"], "stored": L["li_to_na"]["mae"]},
        "gbr_pairs_gap": {
            "now": sc.loc[("gbr", "pairs_gap"), "gap_mean_V"],
            "stored": L["pairs"]["pred_na_minus_data_li"],
        },
    }
    for v in checks.values():
        v["ok"] = bool(abs(v["now"] - v["stored"]) <= 0.002)
    checks["conformal_li_coverage_in_0.88_0.92"] = {
        "now": float(cov_li["conformal"]),
        "ok": bool(0.88 <= cov_li["conformal"] <= 0.92),
    }
    nan_free = {
        "model_scores": bool(
            scores_df.drop(columns=["mae_V", "rmse_V", "r2", "bias_V", "frac_err_gt_1V", "gap_mean_V"])
            .notna()
            .all()
            .all()
        ),
        "predictions": bool(pred_df.drop(columns=["fold"]).notna().all().all()),
        "intervals": bool(iv_df.notna().all().all()),
        "coverage": bool(cov_df.notna().all().all()),
    }
    checks["no_missing_values_where_expected"] = {"ok": all(nan_free.values()), "files": nan_free}
    summary = {
        "what": "model comparison: five models x three tests, four 90 % interval methods",
        "settings": SETTINGS,
        "seed": SEED,
        "distance_threshold": thr,
        "n": {"li": int(li.sum()), "na": int(na.sum()), "pairs": int(len(P))},
        "folds": "GroupKFold(n_splits=5) by host system on the Li reactions, as learning.group_cv",
        "ridge_alpha_all_li": float(fits["ridge"]["alpha"]),
        "gp_kernel_all_li": str(fits["gp"]["kernel"]),
        "conformal_q": {"per_fold": [float(v) for v in cf["q_fold"]], "na": q_na},
        "li_coverage": {m: float(cov_li[m]) for m in METHODS},
        "interval_for_closed_loop": {
            "closest_to_nominal": min(METHODS, key=lambda m: abs(cov_li[m] - NOMINAL)),
            "closest_adaptive": min(adaptive, key=lambda m: abs(cov_li[m] - NOMINAL)),
            "note": "conformal intervals have one width per fold, so they cannot rank candidates by width",
        },
        "checks": checks,
        "versions": provenance.versions(),
        "commit": provenance.commit(),
        "finished_utc": provenance.now(),
        "seconds_this_run": time.time() - t_start,
    }
    with open(OUT / "summary.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=1)
    if verbose:
        print(scores_df.to_string())
        print(cov_df.to_string())
        print(json.dumps(checks, indent=1))
    return summary

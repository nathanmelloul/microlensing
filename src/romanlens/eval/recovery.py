"""Injection checks, run before any training.

1. A gallery of simulated windows per class (eyeball check).
2. Injection-recovery: inject point-lens + parallax events into real
   backgrounds, then fit each one with an ordinary MulensModel chi^2 fit
   (source and blend fluxes solved linearly by MulensModel, the five model
   parameters by Nelder-Mead from a perturbed start). If the fit cannot recover
   what was injected, the injection is broken and a network would learn the bug.

Checks reported:
* fractional tE error, u0 and piE differences, recovered source fraction fs;
* chi^2 at the true parameters per degree of freedom (~1 if injected noise and
  error bars agree; >1 on intrinsically variable stars);
* Delta chi^2 = chi^2(truth) - chi^2(best fit), which should be small (of
  order the number of free parameters) when the model can describe the data.
"""
from __future__ import annotations

import json
import logging
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


def _fit_one(args):
    cfg_dict, i, base_mag = args
    warnings.filterwarnings("ignore")
    import MulensModel as mm
    from scipy.optimize import minimize

    from ..config import Config
    from ..dataset import example_rng
    from ..inject import build_model
    from ..simulate import Simulator
    cfg = Config(cfg_dict)
    sim = _fit_one.sim = getattr(_fit_one, "sim", None) or Simulator(cfg, "train")
    rng = example_rng(cfg["seed"], "recovery", i)
    ex = sim.simulate("stellar", rng, base_mag=base_mag)
    p = ex.meta
    t = sim.grids[p["season"]]
    m = ex.mask
    data = mm.MulensData([t[m], ex.flux[m], ex.err[m]], phot_fmt="flux")
    truth = {"t_0": p["t_0"], "u_0": p["u_0"], "t_E": p["t_E"], "pi_E_N": p["pi_E_N"],
             "pi_E_E": p["pi_E_E"]}
    # Same finite-source treatment as the injection (rho held at its true value).
    # t_0_par is fixed at the injected t_0 (the injection's own reference epoch):
    # a moving t_0_par would make MulensModel recompute and cache a new parallax
    # trajectory at every chi^2 evaluation.
    model = build_model({**truth, "rho": p["rho"], "t_0_par": truth["t_0"]}, sim.survey.coords, "single")
    event = mm.Event(datasets=[data], model=model)
    chi2_true = float(event.get_chi2())
    keys = ["t_0", "u_0", "t_E", "pi_E_N", "pi_E_E"]

    def chi2(v):
        q = dict(zip(keys, v))
        if q["t_E"] <= 0:
            return 1e30
        for k, val in q.items():
            setattr(event.model.parameters, k, val)
        c = event.get_chi2()
        return float(c) if np.isfinite(c) else 1e30

    start = np.array([truth["t_0"] + 0.05 * truth["t_E"] * rng.standard_normal(),
                      truth["u_0"] * (1 + 0.1 * rng.standard_normal()),
                      truth["t_E"] * np.exp(0.1 * rng.standard_normal()),
                      truth["pi_E_N"] + 0.05 * rng.standard_normal(),
                      truth["pi_E_E"] + 0.05 * rng.standard_normal()])
    res = minimize(chi2, start, method="Nelder-Mead",
                   options={"maxiter": 2500, "maxfev": 3000, "xatol": 1e-6, "fatol": 1e-3})
    res = minimize(chi2, res.x, method="Nelder-Mead",       # restart: Nelder-Mead stalls on long valleys
                   options={"maxiter": 1500, "maxfev": 2000, "xatol": 1e-7, "fatol": 1e-4})
    best = dict(zip(keys, res.x))
    chi2(res.x)
    fs, fb = event.get_flux_for_dataset(0)
    fs_fit = float(np.asarray(fs).ravel()[0] / (np.asarray(fs).ravel()[0] + float(fb)))
    from ..ephemeris import clear_mulens_caches
    clear_mulens_caches()
    out = {"index": i, "base_mag": base_mag, "n_points": int(m.sum()), "chi2_true": chi2_true,
           "chi2_best": float(res.fun), "var_index": p["var_index"], "delta_chi2_signal": p["delta_chi2"],
           "fs_true": p["fs"], "fs_fit": fs_fit}
    for k in keys:
        out[f"{k}_true"], out[f"{k}_fit"] = truth[k], best[k]
    return out


def run_injection_check(cfg) -> pd.DataFrame:
    from ..plots import SERIES, _style, plot_examples, plt, save
    from ..simulate import Simulator
    from ..dataset import example_rng
    rep = cfg.path("reports")
    fig_dir = rep / "figures"
    sim = Simulator(cfg, "train")
    exs = []
    for j, cls in enumerate(["control", "variable", "flare", "outburst", "glitch", "stellar",
                             "stellar", "bh", "ffp", "nearby", "binary", "binary"]):
        exs.append(sim.simulate(cls, example_rng(cfg["seed"], "recovery", 10_000_000 + j)))
    plot_examples(exs, lambda m: sim.grids[m["season"]], fig_dir / "injection_examples.png")

    n = int(cfg["evaluation"]["recovery_n"])
    rng = np.random.default_rng(int(cfg["seed"]))
    mags = rng.uniform(16.0, 20.5, n)
    args = [(cfg.to_dict(), i, float(mags[i])) for i in range(n)]
    with ProcessPoolExecutor(max_workers=int(cfg["simulation"]["workers"])) as pool:
        rows = list(pool.map(_fit_one, args, chunksize=2))
    df = pd.DataFrame(rows)
    df["dof"] = df["n_points"] - 7
    df["chi2_true_dof"] = df["chi2_true"] / df["dof"]
    df["dchi2_true_minus_best"] = df["chi2_true"] - df["chi2_best"]
    df["frac_err_tE"] = df["t_E_fit"] / df["t_E_true"] - 1
    df["piE_true"] = np.hypot(df["pi_E_N_true"], df["pi_E_E_true"])
    df["piE_fit"] = np.hypot(df["pi_E_N_fit"], df["pi_E_E_fit"])
    df.to_csv(rep / "injection_recovery.csv", index=False)
    quiet = df["var_index"] < 1.5
    summary = {
        "n": int(len(df)),
        "median_abs_frac_err_tE": float(np.median(np.abs(df["frac_err_tE"]))),
        "frac_tE_within_10pct": float((np.abs(df["frac_err_tE"]) < 0.10).mean()),
        "median_abs_du0": float(np.median(np.abs(df["u_0_fit"] - df["u_0_true"]))),
        "median_abs_dpiE": float(np.median(np.abs(df["piE_fit"] - df["piE_true"]))),
        "median_abs_dfs": float(np.median(np.abs(df["fs_fit"] - df["fs_true"]))),
        "median_chi2_true_per_dof_quiet_stars": float(np.median(df.loc[quiet, "chi2_true_dof"])),
        "median_chi2_true_per_dof_all": float(np.median(df["chi2_true_dof"])),
        "median_dchi2_true_minus_best": float(np.median(df["dchi2_true_minus_best"])),
        "frac_dchi2_lt_20": float((df["dchi2_true_minus_best"] < 20).mean()),
    }
    # parameter scatter is dominated by genuine degeneracies (short events do not
    # constrain piE; events longer than the window do not pin tE), so report by tE
    bins = [0, 5, 20, 50, 1e4]
    df["tE_bin"] = pd.cut(df["t_E_true"], bins)
    summary["by_tE_bin"] = {
        b: {"n": int(len(g)), "median_abs_frac_err_tE": float(np.median(np.abs(g["frac_err_tE"]))),
            "median_abs_dpiE": float(np.median(np.abs(g["piE_fit"] - g["piE_true"]))),
            "median_dchi2_true_minus_best": float(np.median(g["dchi2_true_minus_best"]))}
        for b, g in ((str(b), g) for b, g in df[quiet].groupby("tE_bin", observed=True))}
    with open(rep / "injection_recovery.json", "w") as fh:
        json.dump(summary, fh, indent=1)
    log.info("injection-recovery: %s", summary)

    plot_recovery(df, fig_dir / "injection_recovery.png")
    return df


def plot_recovery(df: pd.DataFrame, path) -> None:
    """Recovered vs injected parameters, coloured by tE: short events cannot constrain piE."""
    from ..plots import SERIES, _style, plt, save
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
    c = np.log10(df["t_E_true"])
    kw = dict(c=c, cmap="viridis", s=10, vmin=0, vmax=2.2)
    ax = axes[0]
    ax.scatter(df["t_E_true"], np.clip(df["t_E_fit"], 0.1, 2000), **kw)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.plot([1, 150], [1, 150], "-", color="#9ca3af", lw=0.8)
    ax.set_xlabel("injected tE [d]", fontsize=8); ax.set_ylabel("fitted tE [d] (clipped)", fontsize=8)
    ax = axes[1]
    ax.scatter(df["u_0_true"], np.clip(df["u_0_fit"], -3, 3), **kw)
    ax.plot([-1.5, 1.5], [-1.5, 1.5], "-", color="#9ca3af", lw=0.8)
    ax.set_xlabel("injected u0", fontsize=8); ax.set_ylabel("fitted u0 (clipped to +/-3)", fontsize=8)
    ax = axes[2]
    sc = ax.scatter(df["piE_true"], np.clip(df["piE_fit"], 0.01, 100), **kw)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.plot([0.04, 1.2], [0.04, 1.2], "-", color="#9ca3af", lw=0.8)
    ax.set_xlabel("injected |piE|", fontsize=8); ax.set_ylabel("fitted |piE| (clipped)", fontsize=8)
    cb = fig.colorbar(sc, ax=ax, pad=0.01)
    cb.set_label("log10 tE [d]", fontsize=7)
    cb.ax.tick_params(labelsize=7)
    ax = axes[3]
    d = np.clip(df["dchi2_true_minus_best"], 0, 60)
    ax.hist(d, bins=30, color=SERIES[0], alpha=0.8)
    ax.set_xlabel("chi2(truth) - chi2(best fit), clipped at 60", fontsize=8)
    for a in axes:
        _style(a)
    fig.suptitle("Injection-recovery with MulensModel fits (point lens + annual parallax); "
                 "short events leave piE unconstrained", fontsize=9)
    fig.tight_layout()
    save(fig, path)

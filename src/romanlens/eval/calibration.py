"""Posterior calibration on held-out simulations (test-split stars).

* coverage of central credible intervals (50/68/90/95%) for every theta
  component and for derived quantities (log tE, log |piE|);
* simulation-based calibration (SBC) rank histograms - uniform if calibrated;
* posterior contraction relative to the prior (how much the data constrain);
* parameter recovery: posterior median vs truth;
* lens mass: the true mass of each test event is drawn with the same
  proper-motion / distance prior that the posterior uses, so the mass posterior
  can be checked for coverage too;
* black-hole flag: P(tE > 120 d and piE < 0.08) for injected black holes vs the rest.
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
import torch

from ..physics import lens_quantities
from ..posterior import load_posterior, physical_weights, sample_posterior
from ..priors import N_THETA, THETA_LABELS, THETA_NAMES, single_lens_prior, theta_to_physical
from .metrics import central_interval_coverage, roc_auc, sbc_ranks

log = logging.getLogger(__name__)


def run_calibration(cfg, n_samples: int | None = None) -> dict:
    from ..plots import SERIES, _style, plt, save
    pc = cfg["posterior"]
    s = float(pc["pi_E_scale"])
    levels = [float(x) for x in cfg["evaluation"]["coverage_levels"]]
    n_samples = int(n_samples or pc["n_samples"])
    sbi_dir = cfg.path("datasets").parent / "sbi"
    z = np.load(sbi_dir / "sbi_test.npz")
    meta = pd.read_parquet(sbi_dir / "sbi_test_meta.parquet")
    theta, x = z["theta"].astype(np.float32), z["x"].astype(np.float32)
    posterior, _ = load_posterior(cfg.path("models") / "posterior.pt")
    prior = single_lens_prior(cfg, "train_weights")
    torch.manual_seed(int(cfg["seed"]))
    samples = sample_posterior(posterior, prior, x, n_samples)            # [N, S, D]
    np.savez_compressed(cfg.path("reports") / "posterior_test_samples.npz",
                        samples=samples[:, :200].astype(np.float32), theta=theta)

    # derived quantities
    def derived(arr):
        ph = theta_to_physical(arr, s)
        return np.stack([np.log10(ph["t_E"]), np.log10(np.clip(ph["pi_E"], 1e-9, None))], axis=-1)
    d_true = derived(theta)
    d_samp = derived(samples)
    cov = central_interval_coverage(samples, theta, levels)
    cov_d = central_interval_coverage(d_samp, d_true, levels)
    ranks = sbc_ranks(samples, theta)
    prior_s = prior.sample((20000,)).numpy()
    contraction = 1.0 - samples.var(1).mean(0) / prior_s.var(0)
    med = np.median(samples, axis=1)

    # mass: truth uses one draw of the kinematic prior per event
    rng = np.random.default_rng(int(cfg["seed"]) + 7)
    ph_true = theta_to_physical(theta, s)
    q_true = lens_quantities(ph_true["t_E"], ph_true["pi_E"], rng, cfg["physics"])
    ph_s = theta_to_physical(samples, s)
    q_s = lens_quantities(ph_s["t_E"], ph_s["pi_E"], rng, cfg["physics"])
    logm_true = np.log10(q_true["mass_msun"])
    logm_s = np.log10(q_s["mass_msun"])
    cov_m = central_interval_coverage(logm_s[..., None], logm_true[:, None], levels)[:, 0]

    # black-hole flag
    bh = cfg["physics"]["bh_cut"]
    flag = (ph_s["t_E"] > float(bh["tE_min"])) & (ph_s["pi_E"] < float(bh["piE_max"]))
    p_bh = flag.mean(1)
    w_phys = physical_weights(cfg, samples)
    p_bh_phys = (flag * w_phys).sum(1)
    is_bh = (meta["source_class"] == "bh").to_numpy()
    true_flag = (ph_true["t_E"] > float(bh["tE_min"])) & (ph_true["pi_E"] < float(bh["piE_max"]))

    per_class = {}
    for cls in sorted(meta["source_class"].unique()):
        sel = (meta["source_class"] == cls).to_numpy()
        per_class[cls] = {
            "n": int(sel.sum()),
            "coverage_90": dict(zip(THETA_NAMES, central_interval_coverage(
                samples[sel], theta[sel], [0.9])[0].round(3).tolist())),
            "median_abs_err_log10_tE": float(np.median(np.abs(med[sel, 0] - theta[sel, 0]))),
            "contraction_log10_tE": float(1 - samples[sel, :, 0].var(1).mean() / prior_s[:, 0].var()),
        }
    result = {
        "n_test": int(len(theta)), "n_samples": n_samples, "levels": levels,
        "coverage": {name: dict(zip(map(str, levels), cov[:, j].round(4).tolist()))
                     for j, name in enumerate(THETA_NAMES)},
        "coverage_derived": {name: dict(zip(map(str, levels), cov_d[:, j].round(4).tolist()))
                             for j, name in enumerate(["log10_tE", "log10_piE"])},
        "coverage_log10_mass": dict(zip(map(str, levels), cov_m.round(4).tolist())),
        "contraction": dict(zip(THETA_NAMES, contraction.round(4).tolist())),
        "median_abs_err": dict(zip(THETA_NAMES, np.median(np.abs(med - theta), 0).round(4).tolist())),
        "bh_flag": {
            "auc_injected_bh_vs_rest_train_prior": roc_auc(is_bh, p_bh),
            "auc_true_flag_vs_rest_physical_prior": roc_auc(true_flag, p_bh_phys),
            "n_injected_bh": int(is_bh.sum()),
            "precision_at_p>0.5": float(true_flag[p_bh > 0.5].mean()) if (p_bh > 0.5).any() else None,
            "recall_at_p>0.5": float((p_bh[true_flag] > 0.5).mean()) if true_flag.any() else None,
        },
        "per_class": per_class,
    }
    rep = cfg.path("reports")
    with open(rep / "calibration.json", "w") as fh:
        json.dump(result, fh, indent=1)
    log.info("posterior coverage (90%%): %s", {k: v["0.9"] for k, v in result["coverage"].items()})

    fig_dir = rep / "figures"
    # coverage plot
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], "-", color="#9ca3af", lw=0.8)
    for j, name in enumerate(THETA_LABELS):
        ax.plot(levels, cov[:, j], "-o", ms=3, color=SERIES[j % len(SERIES)], label=name)
    ax.plot(levels, cov_m, "--s", ms=3, color="#111827", label=r"$\log_{10} M$")
    ax.set_xlabel("credible level", fontsize=8)
    ax.set_ylabel("empirical coverage", fontsize=8)
    ax.legend(fontsize=6.5, frameon=False)
    ax.set_title("Posterior calibration on held-out simulations", fontsize=9, loc="left")
    _style(ax)
    save(fig, fig_dir / "posterior_coverage.png")
    # SBC ranks
    fig, axes = plt.subplots(1, N_THETA, figsize=(2.1 * N_THETA, 2.2), sharey=True)
    for j, ax in enumerate(axes):
        ax.hist(ranks[:, j], bins=20, range=(0, 1), color=SERIES[0], alpha=0.85)
        ax.axhline(len(ranks) / 20, color=SERIES[1], lw=0.8)
        ax.set_title(THETA_LABELS[j], fontsize=8)
        _style(ax)
    fig.suptitle("SBC rank histograms (flat = calibrated)", fontsize=9)
    fig.tight_layout()
    save(fig, fig_dir / "posterior_sbc.png")
    # recovery
    q16 = np.quantile(samples, 0.16, axis=1)
    q84 = np.quantile(samples, 0.84, axis=1)
    classes = meta["source_class"].to_numpy()
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    show = [0, 1, 3, 6]
    for ax, j in zip(axes, show):
        for k, cls in enumerate(sorted(set(classes))):
            sel = classes == cls
            ax.errorbar(theta[sel, j], med[sel, j], yerr=[med[sel, j] - q16[sel, j], q84[sel, j] - med[sel, j]],
                        fmt=".", ms=2, lw=0.3, alpha=0.5, color=SERIES[k], label=cls)
        lo, hi = theta[:, j].min(), theta[:, j].max()
        ax.plot([lo, hi], [lo, hi], "-", color="#111827", lw=0.8)
        ax.set_xlabel(f"true {THETA_LABELS[j]}", fontsize=8)
        ax.set_ylabel("posterior median (68%)", fontsize=8)
        _style(ax)
    axes[0].legend(fontsize=7, frameon=False, markerscale=3)
    fig.tight_layout()
    save(fig, fig_dir / "posterior_recovery.png")
    # derived: |piE| and mass
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    dmed = np.median(d_samp, axis=1)
    for k, cls in enumerate(sorted(set(classes))):
        sel = classes == cls
        axes[0].plot(d_true[sel, 1], dmed[sel, 1], ".", ms=3, alpha=0.6, color=SERIES[k], label=cls)
        axes[1].plot(logm_true[sel], np.median(logm_s[sel], 1), ".", ms=3, alpha=0.6, color=SERIES[k])
    for ax, lab in zip(axes, [r"$\log_{10}|\pi_E|$", r"$\log_{10} M/M_\odot$"]):
        lims = ax.get_xlim()
        ax.plot(lims, lims, "-", color="#111827", lw=0.8)
        ax.set_xlabel("true " + lab, fontsize=8)
        ax.set_ylabel("posterior median", fontsize=8)
        _style(ax)
    axes[0].legend(fontsize=7, frameon=False, markerscale=3)
    fig.tight_layout()
    save(fig, fig_dir / "posterior_piE_mass.png")
    return result

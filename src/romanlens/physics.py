"""Microlensing parameters -> lens mass, distance and Einstein radius.

Relations (Gould 2000; kappa = 4G / (c^2 AU) = 8.144 mas / M_sun):

    theta_E = mu_rel * t_E                        angular Einstein radius
    M       = theta_E / (kappa * pi_E)            lens mass
    pi_rel  = theta_E * pi_E                      relative parallax (mas)
    D_L     = AU / (pi_rel + pi_S)                lens distance (pi_S = AU / D_S)
    R_E     = theta_E * D_L                       Einstein radius in the lens plane (AU)
    r~_E    = AU / pi_E                           Einstein radius projected on the observer plane
    R_s     = 2 G M / c^2                         Schwarzschild radius (for black-hole candidates)

A point-source light curve measures t_E and pi_E (and u_0, t_0, f_s) but *not*
theta_E, so mass needs one more ingredient. In order of preference:

1. finite-source events: theta_E = theta_* / rho, with the angular source radius
   theta_* from the source colour and magnitude (``physics.theta_star_uas``);
2. Galactic lenses (pi_E < ``local_pi_E``): a prior on the lens-source relative
   proper motion, lognormal around ~5 mas/yr for bulge events;
3. solar-system-scale lenses (pi_E >= ``local_pi_E``): the relative motion is
   Earth's own reflex motion, which carries no information on theta_E, so a
   log-uniform prior on the lens distance is used instead:
   pi_rel = AU / D_L, theta_E = pi_rel / pi_E, M = pi_rel / (kappa pi_E^2).

Routes 2 and 3 make the mass a prior-weighted estimate; the output records
which route was used for each sample (``theta_E_source``).
"""
from __future__ import annotations

import numpy as np

from .constants import (DAYS_PER_YEAR, KAPPA_MAS_PER_MSUN, KPC_AU, M_SUN_IN_M_EARTH,
                        SCHWARZSCHILD_KM_PER_MSUN)

LOCAL_PI_E = 300.0                  # above this, treat the lens as solar-system scale
LOCAL_DL_AU = (30.0, 2.0e5)         # log-uniform lens-distance prior for that regime
MAS_PER_RAD = 206264806.247


def lens_quantities(tE: np.ndarray, piE: np.ndarray, rng: np.random.Generator, pcfg,
                    rho: np.ndarray | None = None, mu_rel: np.ndarray | None = None) -> dict:
    """Per-sample physical quantities for arrays of (t_E [d], pi_E [, rho])."""
    tE = np.asarray(tE, float)
    piE = np.clip(np.asarray(piE, float), 1e-6, None)
    n = tE.shape
    theta_star = pcfg.get("theta_star_uas")
    mu_med = float(pcfg["mu_rel_median_mas_yr"])
    mu_sig = float(pcfg["mu_rel_sigma_ln"])
    ds_mean, ds_sd = (float(x) for x in pcfg["source_distance_kpc"])
    local = piE >= LOCAL_PI_E

    if mu_rel is None:
        mu_rel = mu_med * np.exp(mu_sig * rng.standard_normal(n))
    thetaE = mu_rel * tE / DAYS_PER_YEAR                       # mas
    source = np.full(n, "proper_motion_prior", dtype=object)
    # solar-system-scale lenses: distance prior instead of proper-motion prior
    if np.any(local):
        lo, hi = np.log(LOCAL_DL_AU[0]), np.log(LOCAL_DL_AU[1])
        dl_au = np.exp(rng.uniform(lo, hi, n))
        pi_rel_local = MAS_PER_RAD / dl_au                         # mas
        thetaE = np.where(local, pi_rel_local / piE, thetaE)
        source = np.where(local, "distance_prior", source)
    if theta_star is not None and rho is not None:
        th_fs = float(theta_star) / 1000.0 / np.asarray(rho, float)
        thetaE = th_fs
        source = np.full(n, "finite_source", dtype=object)

    mass = thetaE / (KAPPA_MAS_PER_MSUN * piE)
    pi_rel = thetaE * piE
    d_s = np.clip(ds_mean + ds_sd * rng.standard_normal(n), 2.0, 20.0)
    pi_l = pi_rel + 1.0 / d_s                                   # mas (1/kpc)
    d_l_kpc = 1.0 / pi_l
    return {
        "theta_E_mas": thetaE,
        "mass_msun": mass,
        "mass_mearth": mass * M_SUN_IN_M_EARTH,
        "D_L_kpc": d_l_kpc,
        "D_L_au": d_l_kpc * KPC_AU,
        "R_E_au": thetaE * d_l_kpc,                             # mas * kpc = AU
        "r_tilde_E_au": 1.0 / piE,
        "R_schwarzschild_km": SCHWARZSCHILD_KM_PER_MSUN * mass,
        "mu_rel_mas_yr": thetaE / tE * DAYS_PER_YEAR,
        "theta_E_source": source,
    }


def summarize(samples: np.ndarray, weights: np.ndarray | None = None, q=(0.16, 0.5, 0.84)) -> tuple:
    """Weighted quantiles of a 1-D sample."""
    x = np.asarray(samples, float)
    if weights is None:
        return tuple(np.quantile(x, q))
    w = np.asarray(weights, float)
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    cw /= cw[-1]
    return tuple(np.interp(q, cw, x[o]))


def physical_summary(tE, piE, rho, weights, rng, pcfg) -> dict:
    """Posterior summary of mass and radius from posterior samples of (t_E, pi_E, rho)."""
    phys = lens_quantities(tE, piE, rng, pcfg, rho=rho)
    w = np.ones_like(tE) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    out = {}
    for key in ("mass_msun", "D_L_kpc", "theta_E_mas", "R_E_au", "r_tilde_E_au", "R_schwarzschild_km"):
        lo, med, hi = summarize(phys[key], w)
        out[f"{key}_p16"], out[f"{key}_p50"], out[f"{key}_p84"] = lo, med, hi
    bh = pcfg["bh_cut"]
    out["p_bh_mass"] = float(np.sum(w * (phys["mass_msun"] > float(pcfg["bh_mass_msun"]))))
    out["p_bh_cut"] = float(np.sum(w * ((tE > float(bh["tE_min"])) & (piE < float(bh["piE_max"])))))
    vals, counts = np.unique(phys["theta_E_source"], return_counts=True)
    out["theta_E_source"] = str(vals[np.argmax(counts)])
    return out

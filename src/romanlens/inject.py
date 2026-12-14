"""Injection of microlensing events into real light curves with MulensModel.

``magnification`` asks MulensModel for A(t) at the window's own timestamps;
``add_signal`` turns any additive flux change (lensing or impostor) into a new
light curve: the change is *added* to the observed flux, and the photon noise
that the extra light would carry is drawn from the Roman noise model and added
too, so magnified points are noisier, as in real photometry.

Frames and parallax: events are simulated in Roman's own frame. MulensModel's
annual parallax uses Earth's orbit; Roman orbits L2, 0.01 AU further out, which
changes the parallax signal seen *by Roman alone* by ~1% (negligible). The
Earth-vs-Roman satellite parallax only becomes observable with simultaneous
ground data (see ``roman.roman_skycoord`` and docs/PIPELINE.md, "paired input").
"""
from __future__ import annotations

import math

import numpy as np
import MulensModel as mm

from .ephemeris import clear_mulens_caches
from .roman import RomanNoise

# Finite-source treatment: Gould (1994) is accurate to <0.2% for rho < 0.1.
# Above that use Lee et al. (2009) numerical integration (~0.1% accuracy).
# Not Witt & Mao (1994): MulensModel's implementation is singular where the
# lens-source separation equals rho (u = rho); it returned -inf, and a wrong
# but plausible value one cadence away (tests/test_inject.py covers this).
_FS_FAST = "finite_source_uniform_Gould94"
_FS_EXACT = "finite_source_uniform_Lee09"
_FS_SWITCH_RHO = 0.1
_FS_REACH = 4.0      # apply finite-source maths where u < _FS_REACH * rho


def _fs_window(t0: float, tE: float, u0: float, rho: float, reach: float = _FS_REACH):
    u_lim = reach * rho
    if abs(u0) >= u_lim * 1.2:
        return None
    half = tE * math.sqrt(max((u_lim * 1.2) ** 2 - u0 ** 2, 0.0)) * 1.1 + 1e-4
    return t0 - half, t0 + half


def build_model(params: dict, coords, kind: str = "single") -> mm.Model:
    """MulensModel model for a parameter dict produced by ``priors``."""
    if kind == "single":
        p = {k: params[k] for k in ("t_0", "u_0", "t_E")}
        if "pi_E_N" in params:
            p["pi_E_N"], p["pi_E_E"] = params["pi_E_N"], params["pi_E_E"]
            if "t_0_par" in params:
                p["t_0_par"] = params["t_0_par"]
        rho = params.get("rho")
        if rho is not None:
            p["rho"] = rho
        model = mm.Model(p, coords=coords if "pi_E_N" in p else None)
        if rho is not None:
            win = _fs_window(p["t_0"], p["t_E"], p["u_0"], rho)
            if win is not None:
                method = _FS_EXACT if rho >= _FS_SWITCH_RHO else _FS_FAST
                model.set_magnification_methods([win[0], method, win[1]])
        return model
    if kind == "binary":
        p = {k: params[k] for k in ("t_0", "u_0", "t_E", "s", "q", "alpha", "rho")}
        model = mm.Model(p)
        s, tE = p["s"], p["t_E"]
        # caustics lie within ~|s - 1/s| + 2 Einstein radii of the primary track
        half = tE * (abs(s - 1.0 / s) + 2.0 + 10 * p["rho"])
        model.set_magnification_methods([p["t_0"] - half, "VBBL", p["t_0"] + half])
        model.default_magnification_method = "point_source"
        return model
    raise ValueError(kind)


def magnification(model: mm.Model, times: np.ndarray, n_sub: int = 1, t_exp_d: float = 0.0,
                  sub_window: tuple[float, float] | None = None, min_A: float = 1.0 - 1e-3) -> np.ndarray:
    """A(t) at mid-exposure, or averaged over ``n_sub`` sub-steps of one exposure.

    Exposure averaging only matters when tE is comparable to the exposure; it is
    applied inside ``sub_window`` (default: everywhere). A single lens never
    demagnifies (A >= 1); a binary lens can (minor-image troughs of close
    planets), so binary calls pass ``min_A=0``. For single lenses values in
    [1 - 1e-3, 1) are numerical noise of the finite-source integrators (Lee09
    is accurate to ~1e-4 absolute) and are clipped to 1; anything lower, or
    non-finite, raises ``FloatingPointError``.
    """
    times = np.asarray(times, float)
    A = np.asarray(model.get_magnification(times), float)
    if n_sub > 1 and t_exp_d > 0:
        sel = np.ones(times.size, bool) if sub_window is None else (
            (times >= sub_window[0]) & (times <= sub_window[1]))
        if sel.any():
            offs = ((np.arange(n_sub) + 0.5) / n_sub - 0.5) * t_exp_d
            tt = (times[sel][:, None] + offs[None, :]).ravel()
            A_sub = np.asarray(model.get_magnification(tt), float).reshape(-1, n_sub).mean(axis=1)
            A[sel] = A_sub
    clear_mulens_caches()
    if not (np.all(np.isfinite(A)) and np.all(A >= min_A)):
        bad = np.nonzero(~np.isfinite(A) | (A < min_A))[0][:5]
        raise FloatingPointError(f"invalid magnification at indices {bad}: {A[bad]}")
    if min_A > 0:
        A = np.maximum(A, 1.0)
    return A


def pspl_magnification(times: np.ndarray, t0: float, u0: float, tE: float) -> np.ndarray:
    """Analytic point-source point-lens magnification without parallax (pre-screening)."""
    tau = (np.asarray(times) - t0) / tE
    u2 = tau * tau + u0 * u0
    return (u2 + 2.0) / np.sqrt(u2 * (u2 + 4.0) + 1e-300)


def check_time_alignment(params: dict, times: np.ndarray, margin_days: float) -> None:
    """Guard against time-system mix-ups (BJD vs BJD-2450000 etc.)."""
    t0 = params["t_0"]
    lo, hi = float(np.min(times)), float(np.max(times))
    if not (lo - margin_days <= t0 <= hi + margin_days):
        raise ValueError(f"t_0={t0:.4f} outside data range [{lo:.4f}, {hi:.4f}] +/- {margin_days} d: "
                         "time systems probably differ")


def add_signal(flux: np.ndarray, err: np.ndarray, delta: np.ndarray, base_mag: float,
               noise: RomanNoise, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Add a flux change ``delta`` (units of baseline flux) with matching photon noise.

    Extra variance = sigma_Roman(1 + delta)^2 - sigma_Roman(1)^2 (clipped at 0),
    so brightening adds noise and the background's own noise is kept.
    """
    delta = np.asarray(delta, float)
    s1 = noise.sigma_rel(1.0, base_mag)
    s_new = noise.sigma_rel(np.clip(1.0 + delta, 1e-6, None), base_mag)
    extra = np.sqrt(np.clip(s_new ** 2 - s1 ** 2, 0.0, None))
    out = flux + delta + rng.normal(0.0, 1.0, flux.shape) * extra
    err_new = np.sqrt(err ** 2 + extra ** 2)
    return out, err_new


def detectability(delta: np.ndarray, err: np.ndarray, valid: np.ndarray) -> tuple[float, int]:
    """(Delta chi^2 of the true signal over the best-fit flat line, # points > 3 sigma above it).

    The flat line's level is fitted, not fixed at the true baseline: the baseline
    is unknown inside one window, so a long event that lifts the whole window
    uniformly carries no detectable signal and must not count as detectable.
    """
    delta, err = np.asarray(delta, float), np.asarray(err, float)
    w = np.where(valid, 1.0 / err ** 2, 0.0)
    level = np.sum(w * delta) / max(np.sum(w), 1e-300)
    z = np.where(valid, (delta - level) / err, 0.0)
    return float(np.sum(z * z)), int(np.sum(z > 3.0))

"""Synthetic non-lensing signals added on top of real backgrounds.

Real TESS stars already supply eclipsing binaries, rotation, pulsation,
real flares and detector systematics. These generators raise the rate of the
transients most easily mistaken for lensing:

* stellar flares - Davenport et al. (2014) empirical template: fast polynomial
  rise, double-exponential decay (asymmetric, unlike lensing);
* dwarf-nova-like outbursts - rise over hours to days, exponential decline;
* detector glitches - one to three isolated outlying cadences (cosmic rays,
  hot pixels), the main impostor for minutes-long nearby-lens events.

All return a flux change in units of the baseline flux; ``inject.add_signal``
adds it with Roman photon noise.
"""
from __future__ import annotations

import numpy as np


def davenport_flare(t: np.ndarray, t_peak: float, fwhm: float, amp: float) -> np.ndarray:
    """Davenport et al. (2014, ApJ 797, 122) flare template."""
    x = (np.asarray(t) - t_peak) / fwhm
    out = np.zeros_like(x)
    rise = (x > -1.0) & (x <= 0.0)
    xr = x[rise]
    out[rise] = 1 + 1.941 * xr - 0.175 * xr**2 - 2.246 * xr**3 - 1.125 * xr**4
    dec = x > 0.0
    xd = x[dec]
    out[dec] = 0.6890 * np.exp(-1.600 * xd) + 0.3030 * np.exp(-0.2783 * xd)
    return amp * np.clip(out, 0.0, None)


def flare_signal(times: np.ndarray, cfg, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    n = int(rng.integers(1, int(cfg["n_max"]) + 1))
    delta = np.zeros_like(times)
    lo, hi = times[0], times[-1]
    amps, fwhms = [], []
    for _ in range(n):
        amp = 10 ** rng.uniform(*np.log10(cfg["amp"]))
        fwhm = 10 ** rng.uniform(*np.log10(cfg["fwhm_min"])) / 1440.0
        # sample the template finely and average over the exposure-free cadence point
        delta += davenport_flare(times, rng.uniform(lo, hi), fwhm, amp)
        amps.append(amp)
        fwhms.append(fwhm * 1440)
    return delta, {"n_events": n, "amp_max": float(max(amps)), "width_min": float(np.median(fwhms))}


def outburst_signal(times: np.ndarray, cfg, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    amp = 10 ** rng.uniform(*np.log10(cfg["amp"]))
    rise = 10 ** rng.uniform(*np.log10(cfg["rise_d"]))
    decay = 10 ** rng.uniform(*np.log10(cfg["decay_d"]))
    t_peak = rng.uniform(times[0], times[-1])
    x = times - t_peak
    delta = np.where(x < 0, np.exp(x / (rise / 3.0)), np.exp(-x / decay))
    delta = np.where(x < -rise * 2.0, 0.0, delta)
    return amp * delta, {"n_events": 1, "amp_max": float(amp), "width_min": float(decay * 1440)}


def glitch_signal(times: np.ndarray, err: np.ndarray, valid: np.ndarray, cfg,
                  rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    delta = np.zeros_like(times)
    idx_valid = np.nonzero(valid)[0]
    if idx_valid.size == 0:
        return delta, {"n_events": 0, "amp_max": 0.0, "width_min": 0.0}
    n = int(rng.integers(1, int(cfg["n_max"]) + 1))
    amps = []
    for _ in range(n):
        i = int(rng.choice(idx_valid))
        width = int(rng.choice([1, 1, 1, 2]))
        k = 10 ** rng.uniform(*np.log10(cfg["sigma"]))
        sign = 1.0 if rng.random() < 0.85 else -0.5
        sl = slice(i, min(i + width, times.size))
        delta[sl] += sign * k * err[i]
        amps.append(k)
    return delta, {"n_events": n, "amp_max": float(max(amps)), "width_min": 12.1}

"""Turn a real background window into one training/evaluation example.

One example = one Roman season window (8,416 cadences of 12.1 min, ~70.7 d):

1. draw a star and a window position from the background bank (one split);
2. normalise to the window median and map cadences onto a Roman season grid;
3. draw a baseline brightness (AB mag) and add white noise so the per-cadence
   error matches Roman at that brightness (noise can be added, never removed);
4. inject a lensing event (MulensModel) or an impostor, or leave it untouched;
5. mask cadences that would saturate.

Lensing examples must clear a detectability cut (Delta chi^2 and >3 sigma
points); undetectable draws are redrawn with the *same* baseline brightness, so
brightness is identically distributed across classes and cannot be a shortcut.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import impostors
from .constants import LENS_SINGLE_CLASSES, head_label
from .ephemeris import install_fast_ephemeris
from .inject import (add_signal, build_model, check_time_alignment, detectability, magnification,
                     pspl_magnification)
from .priors import sample_binary, sample_single
from .roman import RomanSurvey

log = logging.getLogger(__name__)


class BackgroundBank:
    """Binned real light curves (see ``io.tess``), restricted to one split."""

    def __init__(self, directory: str | Path, split: str | None = None, max_median_err: float = 0.02):
        directory = Path(directory)
        stars = pd.read_parquet(directory / "stars.parquet")
        if split is not None:
            stars = stars[stars["split"] == split]
        stars = stars[stars["median_err"] <= max_median_err]
        if stars.empty:
            raise ValueError(f"no background stars for split={split!r} in {directory}")
        self.stars = stars.reset_index(drop=True)
        z = np.load(directory / "arrays.npz")
        self.flux, self.err, self.valid = z["flux"], z["err"], z["valid"]
        self._var_cut: dict[float, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.stars)

    def variable_indices(self, quantile: float) -> np.ndarray:
        if quantile not in self._var_cut:
            v = self.stars["var_index"].to_numpy()
            self._var_cut[quantile] = np.nonzero(v >= np.quantile(v, quantile))[0]
        return self._var_cut[quantile]

    def window(self, rng: np.random.Generator, n_cells: int, min_coverage: float = 0.6,
               candidates: np.ndarray | None = None, tries: int = 50):
        """Random window; returns (row_index, flux, err, valid, start_cell)."""
        for _ in range(tries):
            i = int(rng.choice(candidates)) if candidates is not None else int(rng.integers(len(self.stars)))
            row = self.stars.iloc[i]
            off, n = int(row["offset"]), int(row["n_cells"])
            k0 = int(rng.integers(0, max(n - n_cells, 0) + 1))
            sl = slice(off + k0, off + min(k0 + n_cells, n))
            f = np.ones(n_cells)
            e = np.ones(n_cells)
            v = np.zeros(n_cells, bool)
            m = sl.stop - sl.start
            f[:m], e[:m], v[:m] = self.flux[sl], self.err[sl], self.valid[sl]
            v &= np.isfinite(f) & np.isfinite(e) & (e > 0)
            if v.mean() >= min_coverage:
                f = np.where(v, f, 1.0)
                e = np.where(v, e, 1.0)
                return i, f, e, v, k0
        raise RuntimeError("could not find a background window with enough coverage")


@dataclass
class Example:
    flux: np.ndarray            # relative flux, baseline ~1
    err: np.ndarray             # 1-sigma error, same units
    mask: np.ndarray            # True = usable cadence
    meta: dict = field(default_factory=dict)


class Simulator:
    """Generates examples for one split. Picklable inputs only (config + paths)."""

    def __init__(self, cfg, split: str):
        self.cfg = cfg
        self.split = split
        self.survey = RomanSurvey(cfg["roman"], int(cfg["simulation"]["patch"]))
        self.bank = BackgroundBank(Path(cfg.path("backgrounds")), split,
                                   float(cfg["tess"].get("max_median_err", 0.02)))
        self.noise = self.survey.noise
        self.n = self.survey.n_cells
        self.pcfg = cfg["priors"]
        self.icfg = cfg["impostors"]
        s = cfg["simulation"]
        self.min_dchi2 = float(s["min_delta_chi2"])
        self.min_n3 = int(s["min_points_3sigma"])
        self.max_redraws = int(s["max_redraws"])
        self.var_q = float(s["variable_quantile"])
        self.avg_tE_max = float(s.get("exposure_avg_tE_max_d", 0.5))
        self.avg_n_sub = int(s.get("exposure_avg_n_sub", 5))
        self.grids = [self.survey.grid(k) for k in range(self.survey.n_seasons)]
        self.n_numerical_failures = 0
        lo = min(g[0] for g in self.grids) - 2 * self.survey.window_days
        hi = max(g[-1] for g in self.grids) + 2 * self.survey.window_days
        install_fast_ephemeris(lo, hi)

    # ------------------------------------------------------------------
    def background(self, rng, base_mag: float, variable: bool = False):
        cand = self.bank.variable_indices(self.var_q) if variable else None
        i, f, e, v, k0 = self.bank.window(rng, self.n, candidates=cand)
        med = np.median(f[v])
        f, e = f / med, e / med
        target = float(self.noise.sigma_rel(1.0, base_mag))
        add = np.sqrt(np.clip(target ** 2 - e ** 2, 0.0, None))
        f = f + rng.normal(0.0, 1.0, self.n) * add
        e = np.sqrt(e ** 2 + add ** 2)
        star = self.bank.stars.iloc[i]
        return f, e, v, {"star_id": int(star["star_id"]), "start_cell": int(k0),
                         "tmag": float(star["tmag"]), "var_index": float(star["var_index"])}

    def _event_delta(self, cls: str, params: dict, times: np.ndarray) -> np.ndarray:
        """Flux change f_s (A - 1) at ``times``.

        Exposure averaging follows the event timescale, not the class: events with
        tE < ``simulation.exposure_avg_tE_max_d`` average A over ``exposure_avg_n_sub``
        steps of one exposure, within the time range where A changes (source disc,
        caustics and wings); elsewhere, and for longer events, A is taken at
        mid-exposure.
        """
        kind = "binary" if cls == "binary" else "single"
        model = build_model(params, self.survey.coords, kind)
        min_A = 0.0 if kind == "binary" else 1.0 - 1e-3
        tE = params["t_E"]
        if tE < self.avg_tE_max:
            rho = float(params.get("rho", 0.0))
            reach = 8.0 + rho if kind == "single" else 8.0 + abs(params["s"] - 1.0 / params["s"]) + 10.0 * rho
            A = magnification(model, times, n_sub=self.avg_n_sub, t_exp_d=self.noise.exposure_s / 86400.0,
                              sub_window=(params["t_0"] - reach * tE, params["t_0"] + reach * tE), min_A=min_A)
        else:
            A = magnification(model, times, min_A=min_A)
        return params["fs"] * (A - 1.0)

    def _draw_event(self, cls: str, rng, t_start: float):
        W = self.survey.window_days
        if cls == "binary":
            return sample_binary(self.pcfg, rng, t_start, W)
        return sample_single(cls, self.pcfg, rng, t_start, W)

    # ------------------------------------------------------------------
    def simulate(self, cls: str, rng: np.random.Generator, season: int | None = None,
                 base_mag: float | None = None, params: dict | None = None,
                 enforce_detectable: bool = True) -> Example:
        season = int(rng.integers(len(self.grids))) if season is None else int(season)
        times = self.grids[season]
        t_start = times[0] - 0.5 * self.survey.cadence_d
        if base_mag is None:
            base_mag = float(rng.uniform(*self.survey.mag_range))
        meta = {"source_class": cls, "label": head_label(cls), "season": season,
                "base_mag": base_mag, "t_start": t_start, "split": self.split}

        if cls in LENS_SINGLE_CLASSES or cls == "binary":
            for attempt in range(self.max_redraws * 4):
                if attempt % self.max_redraws == 0:           # new background every max_redraws
                    f, e, v, bmeta = self.background(rng, base_mag)
                p = dict(params) if params is not None else self._draw_event(cls, rng, t_start)
                check_time_alignment(p, times, 3.0 * self.survey.window_days)
                # cheap analytic pre-screen before calling MulensModel
                if enforce_detectable and params is None:
                    pre = p["fs"] * (pspl_magnification(times, p["t_0"], p["u_0"], p["t_E"]) - 1.0)
                    d0, _ = detectability(pre, e, v)
                    if d0 < 0.3 * self.min_dchi2:
                        continue
                try:
                    delta = self._event_delta(cls, p, times)
                except FloatingPointError as exc:   # numerical failure of a magnification method
                    self.n_numerical_failures += 1
                    log.warning("redrawing %s event after numerical failure: %s | %s", cls, exc, p)
                    continue
                dchi2, n3 = detectability(delta, e, v)
                if not enforce_detectable or (dchi2 >= self.min_dchi2 and n3 >= self.min_n3):
                    break
            else:
                raise RuntimeError(f"no detectable {cls} event after {self.max_redraws * 4} draws")
            f, e = add_signal(f, e, delta, base_mag, self.noise, rng)
            meta.update(bmeta)
            meta.update({k: float(v_) for k, v_ in p.items()})
            meta.update({"delta_chi2": dchi2, "n_3sigma": n3, "redraws": attempt})
        else:
            f, e, v, bmeta = self.background(rng, base_mag, variable=(cls == "variable"))
            meta.update(bmeta)
            if cls in ("flare", "outburst", "glitch"):
                # impostors must be visible too, else they are just more controls
                for attempt in range(self.max_redraws):
                    if cls == "flare":
                        delta, imeta = impostors.flare_signal(times, self.icfg["flare"], rng)
                    elif cls == "outburst":
                        delta, imeta = impostors.outburst_signal(times, self.icfg["outburst"], rng)
                    else:
                        delta, imeta = impostors.glitch_signal(times, e, v, self.icfg["glitch"], rng)
                    delta = np.clip(delta, -0.9, None)
                    dchi2, n3 = detectability(np.abs(delta), e, v)
                    if dchi2 >= self.min_dchi2 or not enforce_detectable:
                        break
                f, e = add_signal(f, e, delta, base_mag, self.noise, rng)
                meta.update({"delta_chi2": dchi2, "n_3sigma": n3, "redraws": attempt})
                meta.update({f"imp_{k}": float(x) for k, x in imeta.items()})

        sat = self.noise.saturated(f, base_mag)
        mask = v & ~sat
        meta["n_saturated"] = int((v & sat).sum())
        meta["coverage"] = float(mask.mean())
        f = np.where(mask, f, 1.0)
        e = np.where(mask, e, 1.0)
        return Example(f.astype(np.float32), e.astype(np.float32), mask, meta)

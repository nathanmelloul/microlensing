"""Fast Earth ephemeris for MulensModel's annual-parallax calculation.

MulensModel recomputes Earth's barycentric position with ``erfa.epv00`` for every
new ``t_0_par``; on an 8,000-cadence Roman season that costs ~0.1 s per call and
three calls per event, which makes simulation-based inference impractical.

This module replaces the ``get_body_barycentric`` name *inside
``MulensModel.trajectory`` only* with a cubic-spline table of the same astropy
ephemeris (sampled every 0.05 d, interpolation error < 1e-12 AU). The physics
stays MulensModel's; only the table lookup changes. ``tests/test_ephemeris.py``
checks magnifications against the unpatched library.

MulensModel also memoises every parallax trajectory in a class-level dict keyed
by ``t_0_par``; with one entry (~140 kB) per simulated event that dict grows
without bound, so ``clear_mulens_caches`` must be called periodically.
"""
from __future__ import annotations

import contextlib
import threading

import numpy as np
from astropy import units as u
from astropy.coordinates import CartesianRepresentation
from astropy.coordinates import get_body_barycentric as _astropy_gbb
from astropy.time import Time
from scipy.interpolate import CubicSpline

import MulensModel.trajectory as _mm_traj

_STEP_D = 0.05
_PAD_D = 30.0
_lock = threading.Lock()


class _EarthTable:
    def __init__(self) -> None:
        self.t_min = np.inf
        self.t_max = -np.inf
        self.spline: CubicSpline | None = None

    def ensure(self, t_min: float, t_max: float) -> None:
        if self.spline is not None and t_min >= self.t_min and t_max <= self.t_max:
            return
        lo = min(t_min, self.t_min) - _PAD_D
        hi = max(t_max, self.t_max) + _PAD_D
        grid = np.arange(lo, hi + _STEP_D, _STEP_D)
        pos = _astropy_gbb("earth", Time(grid, format="jd", scale="tdb")).xyz.to(u.au).value
        self.spline = CubicSpline(grid, pos, axis=1)
        self.t_min, self.t_max = grid[0] + 1.0, grid[-1] - 1.0

    def __call__(self, jd: np.ndarray) -> np.ndarray:
        return self.spline(jd)


_TABLE = _EarthTable()


def _fast_get_body_barycentric(body, time, ephemeris=None):
    if body != "earth" or ephemeris not in (None, "builtin"):
        return _astropy_gbb(body, time, ephemeris=ephemeris)
    jd = np.asarray(time.tdb.jd, float)
    with _lock:
        _TABLE.ensure(float(np.min(jd)), float(np.max(jd)))
        xyz = _TABLE(jd)
    return CartesianRepresentation(xyz * u.au)


def install_fast_ephemeris(t_min: float | None = None, t_max: float | None = None) -> None:
    """Patch MulensModel to use the spline ephemeris (idempotent)."""
    if t_min is not None and t_max is not None:
        with _lock:
            _TABLE.ensure(float(t_min), float(t_max))
    _mm_traj.get_body_barycentric = _fast_get_body_barycentric


def uninstall_fast_ephemeris() -> None:
    _mm_traj.get_body_barycentric = _astropy_gbb
    clear_mulens_caches()


def is_installed() -> bool:
    return _mm_traj.get_body_barycentric is _fast_get_body_barycentric


@contextlib.contextmanager
def exact_ephemeris():
    """Temporarily use the unpatched astropy ephemeris (for validation)."""
    was = is_installed()
    uninstall_fast_ephemeris()
    try:
        yield
    finally:
        clear_mulens_caches()
        if was:
            install_fast_ephemeris()


def clear_mulens_caches() -> None:
    """Drop MulensModel's memoised annual-parallax trajectories."""
    T = _mm_traj.Trajectory
    T._get_delta_annual_results.clear()
    T._get_delta_annual_last_index = None
    T._get_delta_annual_last = None

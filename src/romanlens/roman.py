"""Roman Galactic Bulge Time Domain Survey observing model.

Everything Roman-specific lives here: the 12.1-minute cadence grid of one
season, the sky position of the bulge field, Roman's position at Sun-Earth L2
(as a MulensModel ``satellite_skycoord``) and a per-exposure noise model.

The noise model is a CCD equation calibrated to published survey numbers
(1 photon/s at AB ~27.6, ~1% precision per exposure at AB ~21, a 1 mmag
floor, saturation near AB ~14.8). The values are approximate and live in the
config so they can be updated once real Roman photometry exists.

``exposure_s`` is the exposure length used for exposure averaging of the
magnification. Photon counts use ``calib_exposure_s`` when it is set: the
sky + blend background is solved from ``sigma_ref`` at ``mag_ref``, which pins
the noise at that one magnitude only, so changing the photon-count exposure
reshapes sigma(mag) everywhere else.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord, get_body_barycentric
from astropy.time import Time


@dataclass(frozen=True)
class RomanNoise:
    zeropoint_ab: float = 27.6
    exposure_s: float = 46.8
    calib_exposure_s: float | None = None
    sigma_ref: float = 0.01
    mag_ref: float = 21.0
    floor: float = 0.001
    saturation_mag: float = 14.8

    @classmethod
    def from_cfg(cls, cfg) -> "RomanNoise":
        return cls(**{k: (None if v is None else float(v)) for k, v in dict(cfg).items()})

    @property
    def photometry_exposure_s(self) -> float:
        return self.exposure_s if self.calib_exposure_s is None else self.calib_exposure_s

    def photons(self, mag) -> np.ndarray:
        """Photons per exposure from a source of AB magnitude ``mag`` (noise calibration)."""
        return 10.0 ** (-0.4 * (np.asarray(mag, float) - self.zeropoint_ab)) * self.photometry_exposure_s

    @property
    def background_photons(self) -> float:
        """Sky + unresolved-blend photons per exposure inside the PSF, set so that
        sigma(mag_ref) == sigma_ref."""
        n_ref = float(self.photons(self.mag_ref))
        var_phot = max(self.sigma_ref ** 2 - self.floor ** 2, 1e-12)
        return max(var_phot * n_ref ** 2 - n_ref, 0.0)

    def sigma_rel(self, flux_rel, base_mag) -> np.ndarray:
        """Fractional 1-sigma error, in units of the *baseline* flux.

        ``flux_rel`` is the flux in units of the baseline (1 = unmagnified),
        ``base_mag`` the AB magnitude of the baseline (source + blend).
        """
        flux_rel = np.asarray(flux_rel, float)
        n0 = self.photons(base_mag)
        var = (flux_rel * n0 + self.background_photons) / n0 ** 2 + (self.floor * flux_rel) ** 2
        return np.sqrt(var)

    def saturated(self, flux_rel, base_mag) -> np.ndarray:
        mag = np.asarray(base_mag, float) - 2.5 * np.log10(np.clip(flux_rel, 1e-6, None))
        return mag < self.saturation_mag


class RomanSurvey:
    """Season grid, field position and Roman ephemeris."""

    def __init__(self, cfg_roman, patch: int = 32):
        self.cadence_d = float(cfg_roman["cadence_min"]) / 1440.0
        n = int(np.ceil(float(cfg_roman["season_days"]) / self.cadence_d))
        self.patch = int(patch)
        self.n_cells = int(np.ceil(n / self.patch) * self.patch)
        self.window_days = self.n_cells * self.cadence_d
        starts = Time(list(cfg_roman["season_starts"]), scale="utc")
        self.season_starts = np.asarray(starts.tdb.jd, float)
        l, b = cfg_roman["field_galactic"]
        self.coords = SkyCoord(l=float(l) * u.deg, b=float(b) * u.deg, frame="galactic").icrs
        self.l2_offset_au = float(cfg_roman["l2_offset_au"])
        self.noise = RomanNoise.from_cfg(cfg_roman["noise"])
        self.mag_range = tuple(float(x) for x in cfg_roman["baseline_mag_range"])

    @property
    def coords_string(self) -> str:
        return f"{self.coords.ra.deg:.6f} {self.coords.dec.deg:.6f}"

    @property
    def n_seasons(self) -> int:
        return len(self.season_starts)

    def grid(self, season: int) -> np.ndarray:
        """Cell-centre times (BJD_TDB) of the cadence grid of one season."""
        return self.season_starts[season] + (np.arange(self.n_cells) + 0.5) * self.cadence_d

    def satellite_skycoord(self, times: np.ndarray) -> SkyCoord:
        return roman_skycoord(tuple(np.round(np.asarray(times, float), 9)), self.l2_offset_au)


@lru_cache(maxsize=64)
def roman_skycoord(times: tuple, l2_offset_au: float = 0.01) -> SkyCoord:
    """Geocentric position of Roman, approximated as the Sun-Earth L2 point.

    MulensModel expects the satellite position *as seen from the geocentre*
    (equatorial orientation, distance in AU), as in a JPL Horizons table. L2 sits
    ~0.01 AU from Earth along the anti-Sun direction. Roman's halo orbit around
    L2 (a few 1e5 km) is neglected; it matters only for piE >~ 100.
    """
    t = Time(np.asarray(times, float), format="jd", scale="tdb")
    earth = get_body_barycentric("earth", t).xyz.to(u.au).value
    sun = get_body_barycentric("sun", t).xyz.to(u.au).value
    helio = earth - sun
    unit = helio / np.linalg.norm(helio, axis=0, keepdims=True)
    xyz = unit * l2_offset_au
    return SkyCoord(x=xyz[0], y=xyz[1], z=xyz[2], unit="au", representation_type="cartesian",
                    frame="icrs")

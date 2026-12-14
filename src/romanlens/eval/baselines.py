"""Baselines the transformer has to beat.

1. ``MatchedFilter`` - the classical point-lens chi^2 search. For a grid of
   (tE, u0) the no-parallax PSPL shape A(t - t0) - 1 is a fixed kernel, so the
   weighted least-squares fit  flux = a + b * (A - 1)  (b >= 0: lensing only
   brightens) can be evaluated at *every* t0 on the cadence grid at once with FFT
   correlations. The score is the best Delta chi^2 over a flat line.

2. ``feature_matrix`` + random forest - hand-built light-curve statistics
   (excess scatter, skewness, outlier fractions, longest bright run, von Neumann
   ratio, peak symmetry, ...) fed to scikit-learn's RandomForestClassifier.
"""
from __future__ import annotations

import numpy as np
from scipy import fft as sfft
from scipy import stats


def _pspl_kernel(tE: float, u0: float, cadence_d: float, half_len: int) -> np.ndarray:
    tau = (np.arange(-half_len, half_len + 1) * cadence_d) / tE
    u2 = tau ** 2 + u0 ** 2
    return (u2 + 2) / np.sqrt(u2 * (u2 + 4)) - 1.0


class MatchedFilter:
    def __init__(self, n_cells: int, cadence_d: float,
                 tE_grid=None, u0_grid=(0.05, 0.3, 1.0)):
        if tE_grid is None:
            tE_grid = np.logspace(np.log10(0.004), np.log10(300.0), 24)
        self.L = n_cells
        self.nfft = sfft.next_fast_len(3 * n_cells + 2)   # >= L + kernel length: no circular wrap
        kernels = []
        self.grid = []
        for tE in tE_grid:
            for u0 in u0_grid:
                half = int(min(np.ceil(30 * max(tE, 1e-3) / cadence_d), n_cells))
                k = _pspl_kernel(tE, u0, cadence_d, half)
                k = k / max(k.max(), 1e-12)
                kernels.append(k)
                self.grid.append((tE, u0))
        # correlation c[t0] = sum_t x[t] k[t - t0]  ->  convolution with reversed kernel
        self.K1 = np.stack([self._spec(k[::-1]) for k in kernels])
        self.K2 = np.stack([self._spec((k ** 2)[::-1]) for k in kernels])
        self.offsets = np.array([(len(k) - 1) // 2 for k in kernels])

    def _spec(self, k: np.ndarray) -> np.ndarray:
        buf = np.zeros(self.nfft)
        buf[: k.size] = k
        return sfft.rfft(buf)

    def _corr(self, X: np.ndarray, K: np.ndarray) -> np.ndarray:
        """X [N, L] (already rfft'ed [N, F]) * K [M, F] -> [N, M, L] aligned on t0."""
        out = sfft.irfft(X[:, None, :] * K[None], n=self.nfft, axis=-1)
        res = np.empty(out.shape[:2] + (self.L,))
        for m, off in enumerate(self.offsets):
            res[:, m] = out[:, m, off: off + self.L]
        return res

    def score(self, flux: np.ndarray, err: np.ndarray, mask: np.ndarray, batch: int = 8) -> np.ndarray:
        """Best Delta chi^2 (PSPL vs flat) for each light curve [N, L]."""
        out = np.zeros(len(flux))
        for i in range(0, len(flux), batch):
            f = np.asarray(flux[i:i + batch], float)
            e = np.asarray(err[i:i + batch], float)
            m = np.asarray(mask[i:i + batch], bool)
            base = np.array([np.median(fi[mi]) if mi.any() else 1.0 for fi, mi in zip(f, m)])[:, None]
            y = np.where(m, f / base - 1.0, 0.0)
            w = np.where(m, (base / e) ** 2, 0.0)
            W = w.sum(1)[:, None, None]
            Y = (w * y).sum(1)[:, None, None]
            Fw = sfft.rfft(w, n=self.nfft, axis=-1)
            Fwy = sfft.rfft(w * y, n=self.nfft, axis=-1)
            Sx = self._corr(Fw, self.K1)
            Sxx = self._corr(Fw, self.K2)
            Sxy = self._corr(Fwy, self.K1)
            cxy = Sxy - Sx * Y / np.maximum(W, 1e-300)
            cxx = Sxx - Sx ** 2 / np.maximum(W, 1e-300)
            d = np.where((cxy > 0) & (cxx > 1e-12 * np.maximum(Sxx, 1e-300)), cxy ** 2 / np.maximum(cxx, 1e-300), 0.0)
            out[i:i + batch] = d.reshape(len(f), -1).max(1)
        return out


# ---------------------------------------------------------------------------
# Hand-built features
# ---------------------------------------------------------------------------
FEATURE_NAMES = (
    "log_med_err", "excess_scatter", "skew", "kurtosis", "frac_gt3", "frac_lt3", "max_z", "min_z",
    "max_run_gt2", "max_run_gt3", "von_neumann", "amp_p99_p1", "max_z_day", "max_z_6h",
    "peak_sym", "peak_width_d", "n_peaks_day", "coverage", "frac_gt5", "autocorr_1",
)


def _max_run(b: np.ndarray) -> int:
    if not b.any():
        return 0
    d = np.diff(np.r_[0, b.astype(np.int8), 0])
    return int((np.nonzero(d == -1)[0] - np.nonzero(d == 1)[0]).max())


def _binned(z_num, w, factor):
    L = (z_num.size // factor) * factor
    num = z_num[:L].reshape(-1, factor).sum(1)
    den = w[:L].reshape(-1, factor).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.sqrt(den), 0.0)


def lc_features(flux: np.ndarray, err: np.ndarray, mask: np.ndarray, cadence_d: float) -> np.ndarray:
    m = np.asarray(mask, bool)
    if m.sum() < 20:
        return np.zeros(len(FEATURE_NAMES))
    f = np.asarray(flux, float)
    e = np.asarray(err, float)
    base = np.median(f[m])
    dev = f[m] / base - 1.0
    rel = e[m] / base
    z = dev / rel
    zf = np.zeros(f.size)
    zf[m] = z
    med_err = np.median(rel)
    mad = 1.4826 * np.median(np.abs(dev - np.median(dev)))
    w = np.where(m, 1.0 / np.where(m, e / base, 1.0) ** 2, 0.0)
    num = np.where(m, (f / base - 1.0) * w, 0.0)
    zday = _binned(num, w, int(round(1.0 / cadence_d)))
    z6h = _binned(num, w, int(round(0.25 / cadence_d)))
    # symmetry and width of the strongest daily-binned bump
    k = int(np.argmax(zday))
    half = zday[k] / 2.0
    left = k
    while left > 0 and zday[left - 1] > half:
        left -= 1
    right = k
    while right < zday.size - 1 and zday[right + 1] > half:
        right += 1
    rise, fall = k - left, right - k
    sym = (min(rise, fall) + 1) / (max(rise, fall) + 1)
    dz = np.diff(dev)
    vn = (dz ** 2).mean() / max(dev.var(), 1e-30)
    ac1 = np.corrcoef(dev[:-1], dev[1:])[0, 1] if dev.size > 3 and dev.std() > 0 else 0.0
    return np.array([
        np.log10(max(med_err, 1e-7)), mad / max(med_err, 1e-12), stats.skew(z), stats.kurtosis(z),
        (z > 3).mean(), (z < -3).mean(), z.max(), z.min(),
        _max_run(zf > 2), _max_run(zf > 3), vn, np.percentile(dev, 99) - np.percentile(dev, 1),
        zday.max(), z6h.max(), sym, (right - left + 1), int((zday > 5).sum()), m.mean(),
        (z > 5).mean(), ac1,
    ], dtype=float)


def feature_matrix(flux, err, mask, cadence_d: float) -> np.ndarray:
    X = np.stack([lc_features(f, e, m, cadence_d) for f, e, m in zip(flux, err, mask)])
    return np.nan_to_num(X, nan=0.0, posinf=1e6, neginf=-1e6)

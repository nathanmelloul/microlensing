"""Detection and calibration metrics (numpy only, no sklearn dependency)."""
from __future__ import annotations

import math

import numpy as np
from scipy import stats


def roc_curve(y: np.ndarray, score: np.ndarray):
    """False-positive rate, true-positive rate and thresholds (descending)."""
    y = np.asarray(y, bool)
    score = np.asarray(score, float)
    order = np.argsort(-score, kind="mergesort")
    s, yy = score[order], y[order]
    distinct = np.r_[np.nonzero(np.diff(s))[0], yy.size - 1]
    tp = np.cumsum(yy)[distinct]
    fp = np.cumsum(~yy)[distinct]
    P, N = max(y.sum(), 1), max((~y).sum(), 1)
    return np.r_[0.0, fp / N], np.r_[0.0, tp / P], np.r_[np.inf, s[distinct]]


def roc_auc(y, score) -> float:
    y = np.asarray(y, bool)
    if y.all() or (~y).all():
        return float("nan")
    r = stats.rankdata(score)
    n1 = y.sum()
    n0 = (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def threshold_at_fpr(y_neg_scores: np.ndarray, fpr: float) -> float:
    """Smallest threshold whose false-positive rate on these negatives is <= fpr."""
    s = np.sort(np.asarray(y_neg_scores, float))[::-1]
    k = int(math.floor(fpr * s.size))          # number of negatives allowed above threshold
    if k >= s.size:
        return -np.inf
    return float(np.nextafter(s[k], np.inf))


def tpr_at_fpr(y, score, fpr: float) -> float:
    y = np.asarray(y, bool)
    thr = threshold_at_fpr(np.asarray(score)[~y], fpr)
    return float((np.asarray(score)[y] >= thr).mean())


def poisson_upper(k: int, cl: float = 0.95) -> float:
    """One-sided upper limit on a Poisson mean given k observed events."""
    return float(stats.chi2.ppf(cl, 2 * (k + 1)) / 2.0)


def rate_per_million(k: int, n: int) -> dict:
    return {"count": int(k), "n": int(n), "per_million": 1e6 * k / max(n, 1),
            "per_million_95ul": 1e6 * poisson_upper(k) / max(n, 1)}


def natural_rate_probability(p_model: np.ndarray, pi_train: float, pi_real: float) -> np.ndarray:
    """Rescale a classifier probability trained at prior ``pi_train`` to prior ``pi_real``."""
    p = np.clip(np.asarray(p_model, float), 1e-12, 1 - 1e-12)
    odds = p / (1 - p) * (pi_real / (1 - pi_real)) / (pi_train / (1 - pi_train))
    return odds / (1 + odds)


def binned_efficiency(x: np.ndarray, detected: np.ndarray, bins: np.ndarray):
    """Detection efficiency in bins of x, with Wilson 68% intervals."""
    x = np.asarray(x, float)
    detected = np.asarray(detected, bool)
    idx = np.digitize(x, bins) - 1
    eff, lo, hi, n = [], [], [], []
    for b in range(len(bins) - 1):
        sel = idx == b
        k, m = detected[sel].sum(), sel.sum()
        n.append(int(m))
        if m == 0:
            eff.append(np.nan); lo.append(np.nan); hi.append(np.nan)
            continue
        p = k / m
        z = 1.0
        den = 1 + z * z / m
        c = (p + z * z / (2 * m)) / den
        h = z * math.sqrt(p * (1 - p) / m + z * z / (4 * m * m)) / den
        eff.append(p); lo.append(c - h); hi.append(c + h)
    return np.array(eff), np.array(lo), np.array(hi), np.array(n)


# ---------------------------------------------------------------------------
# Posterior calibration
# ---------------------------------------------------------------------------
def central_interval_coverage(samples: np.ndarray, truth: np.ndarray, levels) -> np.ndarray:
    """samples [N, S, D], truth [N, D] -> coverage [len(levels), D] of central intervals."""
    out = []
    for lv in levels:
        lo = np.quantile(samples, (1 - lv) / 2, axis=1)
        hi = np.quantile(samples, 1 - (1 - lv) / 2, axis=1)
        out.append(((truth >= lo) & (truth <= hi)).mean(0))
    return np.array(out)


def sbc_ranks(samples: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Simulation-based calibration ranks, normalised to [0, 1]: [N, D]."""
    return (samples < truth[:, None, :]).mean(1)


def hpd_coverage_1d(samples: np.ndarray, truth: np.ndarray, levels) -> np.ndarray:
    """Coverage of highest-density credible sets for scalar quantities (KDE-free rank form).

    Uses the expected-coverage construction: for each event, the credibility of
    the truth is the fraction of samples whose distance to the median exceeds the
    truth's; a calibrated posterior gives uniform credibilities.
    """
    med = np.median(samples, axis=1, keepdims=True)
    d_s = np.abs(samples - med)
    d_t = np.abs(truth[:, None] - med)
    cred = (d_s < d_t).mean(1)
    return np.array([(cred <= lv).mean() for lv in levels])

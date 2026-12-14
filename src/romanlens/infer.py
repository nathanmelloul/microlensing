"""Classify real light curves and report posteriors, mass and Einstein radius.

Input formats (``--format``):

* ``table`` (csv or parquet): columns ``time`` (BJD_TDB; also accepted: bjd,
  hjd, time_bjd_tdb, mjd), either ``flux``/``flux_err`` or ``mag``/``mag_err``,
  optional ``star_id`` and ``filter`` (only F146/W146 rows are kept when a
  filter column exists). This is the format to use for Roman photometry.
* ``ogle``: an OGLE EWS ``phot.dat`` (HJD, I mag, error, seeing, sky).

Each star's light curve is tiled into season-length windows (half-window
stride), binned onto the 12.1-minute grid, scored by the detector, and windows
above the detection threshold get an sbi posterior, physical-prior weights and
mass / distance / Einstein-radius summaries.

Caveats printed with the output: the posterior was trained on Roman season
geometry (annual parallax for the bulge field in the configured seasons) and
Roman-like cadence; sparse ground-based data (OGLE) is far outside the training
distribution, so treat those numbers as a demonstration, not a measurement.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .io.tess import bin_to_grid
from .models.predict import predict_arrays, resolve_device, summary_features
from .models.transformer import load_detector
from .roman import RomanSurvey

log = logging.getLogger(__name__)
TIME_COLS = ("time", "time_bjd_tdb", "bjd", "bjd_tdb", "hjd", "mjd", "jd")


def _to_full_jd(t: np.ndarray, col: str) -> np.ndarray:
    t = np.asarray(t, float)
    if col == "mjd":
        return t + 2400000.5
    if np.nanmedian(t) < 1e5:          # e.g. HJD - 2450000 or BJD - 2457000 (TESS BTJD ~ 1000-3500)
        return t + (2457000.0 if np.nanmedian(t) < 4000 else 2450000.0)
    return t


def read_lightcurves(path: str | Path, fmt: str = "auto") -> dict[str, pd.DataFrame]:
    path = Path(path)
    if fmt == "auto":
        fmt = "ogle" if path.suffix in (".dat", ".txt") else "table"
    if fmt == "ogle":
        arr = np.loadtxt(path, usecols=(0, 1, 2))
        t = _to_full_jd(arr[:, 0], "hjd")
        mag, merr = arr[:, 1], arr[:, 2]
        flux = 10 ** (-0.4 * (mag - 22.0))
        df = pd.DataFrame({"time": t, "flux": flux, "flux_err": flux * 0.4 * np.log(10) * merr})
        return {path.parent.name or path.stem: df}
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    df.columns = [c.lower() for c in df.columns]
    if "filter" in df:
        keep = df["filter"].astype(str).str.upper().isin(["F146", "W146", "W149"])
        if keep.any():
            df = df[keep]
    tcol = next((c for c in TIME_COLS if c in df), None)
    if tcol is None:
        raise ValueError(f"no time column; expected one of {TIME_COLS}")
    t = _to_full_jd(df[tcol].to_numpy(), tcol)
    if "flux" in df:
        flux = df["flux"].to_numpy(float)
        ferr = df["flux_err"].to_numpy(float)
    elif "mag" in df:
        flux = 10 ** (-0.4 * (df["mag"].to_numpy(float) - 22.0))
        ferr = flux * 0.4 * np.log(10) * df["mag_err"].to_numpy(float)
    else:
        raise ValueError("need flux/flux_err or mag/mag_err columns")
    out = pd.DataFrame({"time": t, "flux": flux, "flux_err": ferr,
                        "star_id": df["star_id"].astype(str).to_numpy() if "star_id" in df else path.stem})
    good = np.isfinite(out["time"]) & np.isfinite(out["flux"]) & np.isfinite(out["flux_err"]) & (out["flux_err"] > 0)
    out = out[good]
    return {sid: g.sort_values("time").reset_index(drop=True) for sid, g in out.groupby("star_id")}


def make_windows(df: pd.DataFrame, survey: RomanSurvey, stride_frac: float = 0.5):
    """Tile a light curve into grid windows. Returns list of (t_start, flux, err, mask)."""
    t = df["time"].to_numpy()
    f = df["flux"].to_numpy()
    e = df["flux_err"].to_numpy()
    base = np.median(f)
    f, e = f / base, e / base
    W, cad, L = survey.window_days, survey.cadence_d, survey.n_cells
    starts = np.arange(t.min(), max(t.max() - W, t.min()) + 1e-9, stride_frac * W)
    if starts.size == 0 or starts[-1] + W < t.max():
        starts = np.r_[starts, max(t.max() - W, t.min())]
    out = []
    for s0 in np.unique(np.round(starts, 6)):
        fb, eb, valid = bin_to_grid(t, f, e, s0, cad, L, 1)
        if valid.sum() < 10:
            continue
        out.append((float(s0), np.where(valid, fb, 1.0).astype(np.float32),
                    np.where(valid, eb, 1.0).astype(np.float32), valid))
    return out


def _threshold(cfg) -> float:
    p = cfg.path("reports") / "metrics.json"
    if p.exists():
        thr = json.loads(p.read_text()).get("thresholds_from_validation", {})
        if "0.001" in thr:
            return float(thr["0.001"])
    log.warning("no validated threshold found (run `romanlens evaluate`); using P(lens) >= 0.5")
    return 0.5


def run_inference(cfg, input_path, output_path=None, fmt: str = "auto", season: int = 0,
                  n_samples: int = 2000, threshold: float | None = None) -> pd.DataFrame:
    from .eval.metrics import natural_rate_probability as natural_probability
    survey = RomanSurvey(cfg["roman"], int(cfg["simulation"]["patch"]))
    device = resolve_device(str(cfg["train"]["device"]))
    model, ckpt = load_detector(cfg.path("models") / "detector.pt", device)
    thr = _threshold(cfg) if threshold is None else float(threshold)
    post_path = cfg.path("models") / "posterior.pt"
    posterior = None
    if post_path.exists():
        from .posterior import load_posterior
        posterior, _ = load_posterior(post_path)
    curves = read_lightcurves(input_path, fmt)
    s = float(cfg["posterior"]["pi_E_scale"])
    rng = np.random.default_rng(int(cfg["seed"]))
    min_cov = float(cfg.get("inference", {}).get("min_coverage", 0.3))
    rows = []
    for sid, df in curves.items():
        wins = make_windows(df, survey)
        if not wins:
            log.warning("%s: no window with data", sid)
            continue
        cover = [w[3].mean() for w in wins]
        pred = predict_arrays(model, np.stack([w[1] for w in wins]), np.stack([w[2] for w in wins]),
                              np.stack([w[3] for w in wins]), device=device)
        near_season = np.min(np.abs(((np.array([w[0] for w in wins])[:, None] - survey.season_starts[None])
                                     + 182.6) % 365.25 - 182.6), axis=1)
        for k, (t0w, f, e, m) in enumerate(wins):
            p = pred["probs"][k]
            p_lens = float(1 - p[0])
            row = {"star_id": sid, "window_start_bjd": t0w, "window_days": survey.window_days,
                   "coverage": float(cover[k]), "n_points": int(m.sum()),
                   "p_none": float(p[0]), "p_single": float(p[1]), "p_binary": float(p[2]),
                   "p_lens": p_lens,
                   "p_lens_natural_rate": float(natural_probability(p_lens, 0.5, float(cfg["evaluation"]["pi_real"]))),
                   "low_coverage": bool(cover[k] < min_cov),
                   "flagged": bool(p_lens >= thr and cover[k] >= min_cov),
                   "season_phase_offset_d": float(near_season[k])}
            if posterior is not None and row["flagged"]:
                row.update(_posterior_row(cfg, posterior, pred, k, t0w, survey, s, rng, n_samples))
            rows.append(row)
        log.info("%s: %d windows, max P(lens) = %.4f", sid, len(wins), float((1 - pred["probs"][:, 0]).max()))
    out = pd.DataFrame(rows)
    if not out.empty and out["low_coverage"].any():
        log.warning("%d of %d windows have < %.0f%% cadence coverage: far from the Roman-like training data, "
                    "so they are not flagged (set inference.min_coverage to override)",
                    int(out["low_coverage"].sum()), len(out), 100 * min_cov)
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        (out.to_parquet if str(output_path).endswith(".parquet") else out.to_csv)(output_path, index=False)
        log.info("wrote %d window rows to %s", len(out), output_path)
    return out


def _posterior_row(cfg, posterior, pred, k, t0w, survey, s, rng, n_samples) -> dict:
    from .physics import physical_summary, summarize
    from .posterior import physical_weights, sample_posterior
    from .priors import single_lens_prior, theta_to_physical
    prior = single_lens_prior(cfg, "train_weights")
    x = summary_features({kk: pred[kk][k:k + 1] for kk in ("embedding", "theta_mu", "theta_logvar")})
    samp = sample_posterior(posterior, prior, x, n_samples)[0]
    w = physical_weights(cfg, samp[None])[0]
    ph = theta_to_physical(samp, s)
    out = {}
    # t_E*f_s and t_eff = |u0| t_E are what a single season pins down for blended,
    # high-magnification events (A - 1 ~ f_s t_E / |t - t0| in the wings), even
    # when t_E and f_s separately are prior-dominated
    for name, arr in (("t_E", ph["t_E"]), ("u_0", ph["u_0"]), ("pi_E", ph["pi_E"]), ("fs", ph["fs"]),
                      ("t_E_fs", ph["t_E"] * ph["fs"]), ("t_eff", np.abs(ph["u_0"]) * ph["t_E"]),
                      ("t_0", t0w + ph["t0_frac"] * survey.window_days)):
        lo, med, hi = summarize(arr, w)
        out[f"{name}_p16"], out[f"{name}_p50"], out[f"{name}_p84"] = lo, med, hi
    out["ess_physical"] = float(1.0 / np.sum(w ** 2))
    out.update(physical_summary(ph["t_E"], ph["pi_E"], ph["rho"], w, rng, cfg["physics"]))
    return out

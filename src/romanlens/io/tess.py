"""Real backgrounds from TESS SPOC 2-minute light curves.

Why TESS: the light curves are public, already extracted, sampled every
2 minutes (finer than Roman's 12.1), and they contain the impostors a lensing
detector must learn to reject (flares, eclipsing binaries, rotation, pulsation,
momentum-dump glitches, scattered-light ramps). Stars observed in three
consecutive sectors give ~80 nearly continuous days, enough to fill one 70.5-day
Roman season window with real noise.

Pipeline per star:
  1. pick stars from the MAST bulk-download scripts (one per sector), keeping
     TIC IDs that appear in ``n_consecutive`` consecutive sectors;
  2. download the 2-min ``_lc.fits`` files;
  3. keep QUALITY == 0 points, normalise each sector by its median, stitch;
  4. bin onto the Roman 12.1-minute grid (mean flux, propagated error), keeping
     cells with at least ``min_points_per_bin`` good 2-min cadences;
  5. save one small ``.npz`` per star, then assemble a background bank.

Splits are assigned per (first sector, camera, CCD) group, so stars that share a
detector's systematics never straddle train and test.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

log = logging.getLogger(__name__)

SCRIPT_URL = "https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_{s}_lc.sh"
_URL_RE = re.compile(r"(https://\S+?-s(\d{4})-(\d{16})-\d{4}-s_lc\.fits)")
USER_AGENT = "romanlens/0.1 (research software)"


# ---------------------------------------------------------------------------
# Target selection
# ---------------------------------------------------------------------------
def fetch_sector_index(sector: int, cache_dir: Path) -> dict[int, str]:
    """Map TIC ID -> download URL for every 2-min light curve in a sector."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"tesscurl_sector_{sector}_lc.sh"
    if not path.exists() or path.stat().st_size < 1000:
        _download(SCRIPT_URL.format(s=sector), path)
    out: dict[int, str] = {}
    for url, _sec, tic in _URL_RE.findall(path.read_text()):
        out[int(tic)] = url
    return out


@dataclass
class StarTarget:
    tic: int
    sectors: list[int]
    urls: list[str]


def select_targets(sector_ranges, n_consecutive: int, n_stars: int, cache_dir: Path,
                   seed: int) -> list[StarTarget]:
    """Choose ``n_stars`` distinct TIC IDs, each with a run of consecutive sectors."""
    candidates: dict[int, list[tuple[int, ...]]] = {}
    indexes: dict[int, dict[int, str]] = {}
    for lo, hi in sector_ranges:
        for s in range(int(lo), int(hi) + 1):
            indexes[s] = fetch_sector_index(s, cache_dir)
        for start in range(int(lo), int(hi) - n_consecutive + 2):
            run = tuple(range(start, start + n_consecutive))
            common = set(indexes[run[0]])
            for s in run[1:]:
                common &= set(indexes[s])
            for tic in common:
                candidates.setdefault(tic, []).append(run)
    rng = np.random.default_rng(seed)
    tics = np.array(sorted(candidates))
    rng.shuffle(tics)
    targets = []
    for tic in tics[:n_stars]:
        runs = candidates[int(tic)]
        run = runs[rng.integers(len(runs))]
        targets.append(StarTarget(int(tic), list(run), [indexes[s][int(tic)] for s in run]))
    log.info("selected %d of %d eligible stars", len(targets), len(tics))
    return targets


# ---------------------------------------------------------------------------
# Download and read
# ---------------------------------------------------------------------------
def _download(url: str, dest: Path, retries: int = 4, timeout: float = 60.0) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as fh:
                while chunk := resp.read(1 << 20):
                    fh.write(chunk)
            tmp.replace(dest)
            return dest
        except Exception as exc:  # network errors: retry with backoff
            if attempt == retries - 1:
                raise
            log.debug("retry %s (%s)", url, exc)
            time.sleep(2.0 * (attempt + 1))
    return dest


def read_lightcurve(path: Path, flux_column: str = "PDCSAP_FLUX") -> dict:
    with fits.open(path, memmap=False) as hdul:
        h0 = hdul[0].header
        d = hdul[1].data
        t = np.asarray(d["TIME"], float)
        f = np.asarray(d[flux_column], float)
        e = np.asarray(d[flux_column + "_ERR"], float)
        q = np.asarray(d["QUALITY"], int)
        meta = {
            "tic": int(h0.get("TICID", -1)), "sector": int(h0.get("SECTOR", -1)),
            "camera": int(h0.get("CAMERA", -1)), "ccd": int(h0.get("CCD", -1)),
            "ra": float(h0.get("RA_OBJ") or np.nan), "dec": float(h0.get("DEC_OBJ") or np.nan),
            "tmag": float(h0.get("TESSMAG") or np.nan), "teff": float(h0.get("TEFF") or np.nan),
            "radius": float(h0.get("RADIUS") or np.nan),
        }
    good = (q == 0) & np.isfinite(t) & np.isfinite(f) & np.isfinite(e) & (e > 0) & (f > 0)
    return {"time": t[good], "flux": f[good], "err": e[good], "meta": meta}


def bin_to_grid(time_d: np.ndarray, flux: np.ndarray, err: np.ndarray, origin: float,
                cadence_d: float, n_cells: int | None = None, min_points: int = 1):
    """Average points into cells ``[origin + k*cadence, origin + (k+1)*cadence)``.

    Returns (flux, err, valid) arrays of length ``n_cells``; the error is the
    propagated error of the mean, sqrt(sum sigma^2) / n.
    """
    k = np.floor((np.asarray(time_d) - origin) / cadence_d).astype(np.int64)
    keep = k >= 0
    if n_cells is not None:
        keep &= k < n_cells
    k, flux, err = k[keep], np.asarray(flux)[keep], np.asarray(err)[keep]
    n = int(n_cells if n_cells is not None else (k.max() + 1 if k.size else 0))
    cnt = np.bincount(k, minlength=n)[:n]
    fsum = np.bincount(k, weights=flux, minlength=n)[:n]
    vsum = np.bincount(k, weights=err ** 2, minlength=n)[:n]
    valid = cnt >= max(min_points, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        fb = np.where(valid, fsum / np.maximum(cnt, 1), np.nan)
        eb = np.where(valid, np.sqrt(vsum) / np.maximum(cnt, 1), np.nan)
    return fb, eb, valid


def process_star(paths: list[Path], cadence_d: float, flux_column: str, min_points: int) -> dict:
    """Read, normalise per sector, stitch and bin one star's sectors."""
    parts = [read_lightcurve(p, flux_column) for p in paths]
    parts = [p for p in parts if p["time"].size > 100]
    if not parts:
        raise ValueError("no usable sectors")
    times, fluxes, errs = [], [], []
    for p in parts:
        med = np.median(p["flux"])
        times.append(p["time"])
        fluxes.append(p["flux"] / med)
        errs.append(p["err"] / med)
    t = np.concatenate(times)
    order = np.argsort(t)
    t, f, e = t[order], np.concatenate(fluxes)[order], np.concatenate(errs)[order]
    origin = float(t[0])
    fb, eb, valid = bin_to_grid(t, f, e, origin, cadence_d, None, min_points)
    m0 = parts[0]["meta"]
    meta = dict(m0)
    meta["sectors"] = ",".join(str(p["meta"]["sector"]) for p in parts)
    meta["origin_btjd"] = origin
    meta["group"] = f"s{m0['sector']:02d}-c{m0['camera']}-{m0['ccd']}"
    return {"flux": fb.astype(np.float32), "err": eb.astype(np.float32), "valid": valid, "meta": meta}


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def _group_split(group: str, seed: int, fractions) -> str:
    h = hashlib.sha256(f"{seed}:{group}".encode()).hexdigest()
    u = int(h[:12], 16) / float(16 ** 12)
    a, b = fractions[0], fractions[0] + fractions[1]
    return "train" if u < a else ("val" if u < b else "test")


def build_backgrounds(cfg, max_stars: int | None = None) -> Path:
    """Download, bin and assemble the TESS background bank. Resumable."""
    tcfg = cfg.tess
    cadence_d = float(cfg.roman.cadence_min) / 1440.0
    raw_dir = cfg.path("raw_dir")
    out_dir = cfg.path("backgrounds")
    star_dir = out_dir / "stars"
    star_dir.mkdir(parents=True, exist_ok=True)
    n_stars = int(max_stars or tcfg.n_stars)
    targets = select_targets(tcfg.sector_ranges, int(tcfg.n_consecutive), n_stars,
                             cfg.path("cache_dir"), int(cfg.seed))

    def job(tg: StarTarget):
        out = star_dir / f"{tg.tic}.npz"
        if out.exists():
            return tg.tic, "cached"
        files = []
        for url in tg.urls:
            dest = raw_dir / url.rsplit("/", 1)[-1]
            if not dest.exists():
                _download(url, dest)
            files.append(dest)
        res = process_star(files, cadence_d, tcfg.flux_column, int(tcfg.min_points_per_bin))
        np.savez_compressed(out, flux=res["flux"], err=res["err"], valid=res["valid"],
                            meta=np.array([json.dumps(res["meta"])]))
        if not tcfg.keep_raw:
            for f in files:
                f.unlink(missing_ok=True)
        return tg.tic, "ok"

    n_ok = n_fail = 0
    t_start = time.time()
    with ThreadPoolExecutor(max_workers=int(tcfg.download_workers)) as pool:
        futures = {pool.submit(job, tg): tg for tg in targets}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                fut.result()
                n_ok += 1
            except Exception as exc:
                n_fail += 1
                log.warning("TIC %d failed: %s", futures[fut].tic, exc)
            if i % 25 == 0 or i == len(targets):
                log.info("backgrounds: %d/%d done (%d failed), %.0fs", i, len(targets), n_fail,
                         time.time() - t_start)
    return assemble_bank(cfg, [t.tic for t in targets])


def assemble_bank(cfg, tics: list[int] | None = None) -> Path:
    """Concatenate per-star files into ``arrays.npz`` + ``stars.parquet``."""
    out_dir = cfg.path("backgrounds")
    star_dir = out_dir / "stars"
    files = sorted(star_dir.glob("*.npz"))
    if tics is not None:
        wanted = set(int(t) for t in tics)
        files = [f for f in files if int(f.stem) in wanted]
    rows, fl, er, va = [], [], [], []
    offset = 0
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            flux, err, valid = z["flux"], z["err"], z["valid"]
            meta = json.loads(str(z["meta"][0]))
        n = flux.size
        good = valid & np.isfinite(flux)
        if good.sum() < 100:
            continue
        resid = flux[good] - np.median(flux[good])
        mad = 1.4826 * np.median(np.abs(resid))
        med_err = float(np.median(err[good]))
        p01, p99 = np.percentile(flux[good], [1, 99])
        rows.append({
            **meta, "star_id": int(meta["tic"]), "offset": offset, "n_cells": n,
            "coverage": float(good.mean()), "median_err": med_err,
            "rms_ppm": float(np.std(resid) * 1e6), "mad_ppm": float(mad * 1e6),
            # variability index: robust spread over white noise, plus the 1-99% range
            "var_index": float(np.std(resid) / max(med_err, 1e-9)),
            "range_ppm": float((p99 - p01) * 1e6),
        })
        fl.append(flux)
        er.append(err)
        va.append(good)
        offset += n
    if not rows:
        raise RuntimeError(f"no background stars found in {star_dir}")
    stars = pd.DataFrame(rows)
    fr = cfg.simulation.split_fractions
    stars["split"] = [_group_split(g, int(cfg.seed), fr) for g in stars["group"]]
    np.savez(out_dir / "arrays.npz", flux=np.concatenate(fl), err=np.concatenate(er),
             valid=np.concatenate(va))
    stars.to_parquet(out_dir / "stars.parquet", index=False)
    log.info("background bank: %d stars, split counts %s", len(stars),
             stars["split"].value_counts().to_dict())
    return out_dir

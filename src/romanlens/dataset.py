"""Simulated datasets: generation (multiprocess), storage and torch access.

Layout of ``paths.datasets/<split>/``:

* ``dev.npy``   float16 [N, L]  flux - 1 (relative flux deviation; masked cells 0)
* ``err.npy``   float16 [N, L]  1-sigma error (masked cells 1)
* ``mask.npy``  bool    [N, L]  usable cadence
* ``theta.npy`` float32 [N, 7]  inference vector for single-lens examples, NaN otherwise
* ``meta.parquet``              one row per example: star, class, label, all event
                                parameters, brightness, detectability, seed

Dense arrays on a fixed grid are used instead of long-format tables: every
window shares the same 12.1-minute grid, so a [N, L] array plus a mask is
lossless and memory-maps straight into training. ``export_long_format`` writes
the long (example, time, flux) Parquet table for other tools.

Every example has its own seed ``(seed, split, index)``, so any example can be
regenerated exactly, independent of worker scheduling.
"""
from __future__ import annotations

import json
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .config import Config
from .constants import LENS_SINGLE_CLASSES
from .priors import N_THETA, params_to_theta

log = logging.getLogger(__name__)
SPLIT_IDS = {"train": 0, "val": 1, "test": 2, "sbi": 3, "sbi_test": 4, "recovery": 5}

_WORKER: dict = {}


def example_rng(seed: int, split: str, index: int) -> np.random.Generator:
    return np.random.default_rng([int(seed), SPLIT_IDS[split], int(index)])


def class_schedule(mix: dict, n: int, rng: np.random.Generator) -> np.ndarray:
    names = list(mix)
    w = np.array([float(mix[k]) for k in names])
    counts = np.floor(w / w.sum() * n).astype(int)
    counts[np.argmax(w)] += n - counts.sum()
    sched = np.repeat(np.array(names, dtype=object), counts)
    rng.shuffle(sched)
    return sched


def _init_worker(cfg_dict: dict, bank_split: str) -> None:
    import warnings
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    from .simulate import Simulator
    _WORKER["sim"] = Simulator(Config(cfg_dict), bank_split)
    _WORKER["cfg"] = Config(cfg_dict)


def _work(seed_split: str, items: list[tuple[int, str]]):
    """Simulate items; ``seed_split`` names the seed stream (see ``example_rng``)."""
    sim = _WORKER["sim"]
    cfg = _WORKER["cfg"]
    s = float(cfg["posterior"]["pi_E_scale"])
    out = []
    for i, cls in items:
        rng = example_rng(cfg["seed"], seed_split, i)
        ex = sim.simulate(cls, rng)
        theta = np.full(N_THETA, np.nan, np.float32)
        if cls in LENS_SINGLE_CLASSES:
            theta = params_to_theta(ex.meta, ex.meta["t_start"], sim.survey.window_days, s).astype(np.float32)
        ex.meta["index"] = i
        out.append((i, ex.flux, ex.err, ex.mask, theta, ex.meta))
    return out


def _refuse_if_frozen(out_dir: Path) -> None:
    """Finished data sets (sets.py) are read-only: never simulate over one of their splits."""
    man = Path(out_dir).resolve().parent / "manifest.json"
    if man.exists() and json.loads(man.read_text()).get("status") == "complete":
        raise RuntimeError(f"{out_dir} belongs to the finished data set '{man.parent.name}', which is "
                           "read-only. Make a new set with `romanlens dataset --new`.")


def generate_split(cfg, split: str, classes: np.ndarray, out_dir: Path, workers: int,
                   chunk: int = 32, bank_split: str | None = None) -> Path:
    """Simulate ``len(classes)`` examples into ``out_dir`` using a process pool.

    ``split`` names the seed stream (``example_rng``); ``bank_split`` the background stars drawn
    from (default: the same name; the posterior simulations use their own seed streams on the
    train / test stars).
    """
    from .roman import RomanSurvey
    bank_split = bank_split or split
    out_dir = Path(out_dir)
    _refuse_if_frozen(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(classes)
    L = RomanSurvey(cfg["roman"], int(cfg["simulation"]["patch"])).n_cells
    dev = np.lib.format.open_memmap(out_dir / "dev.npy", mode="w+", dtype=np.float16, shape=(n, L))
    err = np.lib.format.open_memmap(out_dir / "err.npy", mode="w+", dtype=np.float16, shape=(n, L))
    msk = np.lib.format.open_memmap(out_dir / "mask.npy", mode="w+", dtype=bool, shape=(n, L))
    theta = np.full((n, N_THETA), np.nan, np.float32)
    metas: list[dict] = [None] * n  # type: ignore[list-item]
    items = [(i, str(c)) for i, c in enumerate(classes)]
    chunks = [items[k:k + chunk] for k in range(0, n, chunk)]
    t0 = time.time()
    cfg_dict = cfg.to_dict() if hasattr(cfg, "to_dict") else dict(cfg)
    done = 0

    def _store(res):
        nonlocal done
        for i, f, e, m, th, meta in res:
            dev[i] = (f - 1.0).astype(np.float16)
            err[i] = e.astype(np.float16)
            msk[i] = m
            theta[i] = th
            metas[i] = meta
        done += len(res)

    if workers <= 1:
        _init_worker(cfg_dict, bank_split)
        for ch in chunks:
            _store(_work(split, ch))
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                 initargs=(cfg_dict, bank_split)) as pool:
            futs = [pool.submit(_work, split, ch) for ch in chunks]
            last = time.time()
            for fut in as_completed(futs):
                _store(fut.result())
                if time.time() - last > 30:
                    rate = done / (time.time() - t0)
                    log.info("%s: %d/%d examples (%.1f/s, eta %.0fs)", split, done, n, rate,
                             (n - done) / max(rate, 1e-9))
                    last = time.time()
    dev.flush(); err.flush(); msk.flush()
    np.save(out_dir / "theta.npy", theta)
    meta = pd.DataFrame(metas)
    meta["seed"] = int(cfg["seed"])
    meta.to_parquet(out_dir / "meta.parquet", index=False)
    with open(out_dir / "info.json", "w") as fh:
        json.dump({"n": n, "n_cells": L, "split": split, "bank_split": bank_split,
                   "seconds": time.time() - t0}, fh, indent=1)
    log.info("%s: wrote %d examples to %s in %.0fs", split, n, out_dir, time.time() - t0)
    return out_dir


def detector_split(cfg, split: str, out_dir: Path, workers: int) -> Path:
    """One detector split (train / val / test) with the configured class mix."""
    s = cfg["simulation"]
    n = int(s[f"n_{split}"])
    rng = np.random.default_rng([int(cfg["seed"]), SPLIT_IDS[split], 999_999_999])
    classes = class_schedule(dict(s["class_mix"]), n, rng)
    return generate_split(cfg, split, classes, out_dir, workers)


# (seed stream, background split, size key in ``posterior``) of the posterior simulations
SBI_SPLITS = (("sbi", "train", "n_sims"), ("sbi_test", "test", "n_test_sims"))


def sbi_split(cfg, seed_split: str, bank_split: str, n: int, out_dir: Path, workers: int) -> Path:
    """Detectable single-lens windows for the posterior, drawn from ``posterior.train_weights``.

    Same class schedule and per-example seeds as ``posterior.simulate_summaries``, so a stored
    split holds exactly the light curves that function would simulate (stored as float16, like
    the detector's training data).
    """
    rng = np.random.default_rng([int(cfg["seed"]), SPLIT_IDS[seed_split], 999_999_999])
    classes = class_schedule(dict(cfg["posterior"]["train_weights"]), n, rng)
    return generate_split(cfg, seed_split, classes, out_dir, workers, chunk=16, bank_split=bank_split)


def build_datasets(cfg, splits=("train", "val", "test")) -> None:
    root = cfg.path("datasets")
    workers = int(cfg["simulation"]["workers"]) or os.cpu_count() or 1
    for split in splits:
        detector_split(cfg, split, root / split, workers)


# ---------------------------------------------------------------------------
# torch access
# ---------------------------------------------------------------------------
class WindowDataset(Dataset):
    """Stored windows as tensors. ``in_memory`` loads arrays into RAM (fast on Windows)."""

    def __init__(self, directory: str | Path, in_memory: bool = True,
                 theta_mean: np.ndarray | None = None, theta_std: np.ndarray | None = None):
        d = Path(directory)
        mode = None if in_memory else "r"
        self.dev = np.load(d / "dev.npy", mmap_mode=mode)
        self.err = np.load(d / "err.npy", mmap_mode=mode)
        self.mask = np.load(d / "mask.npy", mmap_mode=mode)
        self.theta = np.load(d / "theta.npy")
        self.meta = pd.read_parquet(d / "meta.parquet")
        self.labels = self.meta["label"].to_numpy().astype(np.int64)
        has = np.isfinite(self.theta).all(axis=1)
        if theta_mean is None:
            theta_mean = np.nanmean(self.theta[has], axis=0) if has.any() else np.zeros(N_THETA)
            theta_std = np.nanstd(self.theta[has], axis=0) + 1e-6 if has.any() else np.ones(N_THETA)
        self.theta_mean = np.asarray(theta_mean, np.float32)
        self.theta_std = np.asarray(theta_std, np.float32)
        self.has_theta = has

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> dict:
        th = self.theta[i]
        has = bool(self.has_theta[i])
        th_n = (th - self.theta_mean) / self.theta_std if has else np.zeros(N_THETA, np.float32)
        return {
            "flux": torch.from_numpy(1.0 + self.dev[i].astype(np.float32)),
            "err": torch.from_numpy(self.err[i].astype(np.float32)),
            "mask": torch.from_numpy(np.asarray(self.mask[i], bool)),
            "label": torch.tensor(self.labels[i]),
            "theta": torch.from_numpy(th_n.astype(np.float32)),
            "has_theta": torch.tensor(has),
            "index": torch.tensor(i),
        }


def export_long_format(directory: str | Path, out_path: str | Path, max_examples: int | None = None) -> None:
    """Write (example_id, star_id, time_bjd_tdb, filter, flux, flux_err, masked) Parquet."""
    ds = WindowDataset(directory, in_memory=False)
    from .config import load_config
    cad = float(load_config()["roman"]["cadence_min"]) / 1440.0
    frames = []
    n = len(ds) if max_examples is None else min(len(ds), max_examples)
    for i in range(n):
        row = ds.meta.iloc[i]
        L = ds.dev.shape[1]
        t = row["t_start"] + (np.arange(L) + 0.5) * cad
        frames.append(pd.DataFrame({
            "example_id": i, "star_id": int(row["star_id"]), "time_bjd_tdb": t, "filter": "F146",
            "flux": 1.0 + ds.dev[i].astype(np.float32), "flux_err": ds.err[i].astype(np.float32),
            "masked": ~np.asarray(ds.mask[i], bool)}))
    pd.concat(frames).to_parquet(out_path, index=False)

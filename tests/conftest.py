"""Shared fixtures: a small synthetic background bank so tests need no downloads."""
from __future__ import annotations

import json
import warnings

import numpy as np
import pytest

warnings.filterwarnings("ignore", message=".*dubious year.*")


@pytest.fixture(scope="session")
def cfg_synthetic(tmp_path_factory):
    from romanlens.config import load_config
    from romanlens.io.tess import assemble_bank

    root = tmp_path_factory.mktemp("bank")
    stars = root / "stars"
    stars.mkdir()
    rng = np.random.default_rng(0)
    for k in range(12):
        n = 9400
        t = np.arange(n)
        flux = 1 + 2e-4 * rng.standard_normal(n) + (1e-3 * np.sin(t / (50 + 10 * k)) if k % 3 == 0 else 0)
        err = np.full(n, 2e-4)
        valid = np.ones(n, bool)
        valid[3000:3100] = False          # a data gap
        meta = {"tic": 1000 + k, "sector": 1 + k % 3, "camera": 1 + k % 4, "ccd": 1 + k % 2, "ra": 10.0 * k,
                "dec": -60.0, "tmag": 9.0 + 0.2 * k, "teff": 5500.0, "radius": 1.0, "sectors": "1,2,3",
                "origin_btjd": 1325.0, "group": f"g{k % 6}"}
        np.savez_compressed(stars / f"{1000 + k}.npz", flux=flux.astype(np.float32),
                            err=err.astype(np.float32), valid=valid, meta=np.array([json.dumps(meta)]))
    cfg = load_config(overrides=[
        f"paths.backgrounds={root.as_posix()}",
        f"paths.datasets={(root / 'datasets').as_posix()}",
        f"paths.models={(root / 'models').as_posix()}",
        f"paths.reports={(root / 'reports').as_posix()}",
        "simulation.split_fractions=[0.34,0.33,0.33]",
        "simulation.workers=1",
    ])
    assemble_bank(cfg)
    return cfg

"""Real-event sanity check: OGLE-2011-BLG-0462, the isolated stellar-mass black hole
(Sahu et al. 2022; Lam et al. 2022). Downloads the OGLE-IV EWS photometry and runs
``romanlens infer`` on it.

Read the output as a demonstration, not a measurement: OGLE samples the field a
few times per night from the ground (I band), so a 70.7-day window holds a few
percent of the Roman cadences the model was trained on, and the event lasts
longer than one window.

    python scripts/run_ogle_event.py
"""
from __future__ import annotations

import logging
import sys
import urllib.request
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from romanlens.config import load_config  # noqa: E402
from romanlens.infer import read_lightcurves, run_inference  # noqa: E402
from romanlens.plots import SERIES, _style, plt, save  # noqa: E402

URL = "https://www.astrouw.edu.pl/ogle/ogle4/ews/2011/blg-0462/phot.dat"


def main() -> None:
    warnings.filterwarnings("ignore")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    # OGLE windows hold <= 12% of Roman cadences, below the default coverage guard:
    # lower it for this demonstration only
    cfg = load_config(overrides=["inference.min_coverage=0.0", *sys.argv[1:]])
    path = ROOT / "data" / "external" / "ogle-2011-blg-0462" / "phot.dat"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(URL, headers={"User-Agent": "romanlens/0.1 (research software)"})
        with urllib.request.urlopen(req, timeout=60) as r:
            path.write_bytes(r.read())
    out_csv = cfg.path("reports") / "ogle-2011-blg-0462.csv"
    res = run_inference(cfg, path, out_csv, fmt="ogle", threshold=0.5)
    cols = [c for c in ("window_start_bjd", "coverage", "p_lens", "flagged", "t_E_p50", "t_E_p16", "t_E_p84",
                        "pi_E_p50", "mass_msun_p50", "D_L_kpc_p50", "p_bh_mass", "p_bh_cut") if c in res]
    print(res[cols].to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    lc = next(iter(read_lightcurves(path, "ogle").values()))
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(10, 5), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    a0.errorbar(lc["time"] - 2450000, lc["flux"] / np.median(lc["flux"]), lc["flux_err"] / np.median(lc["flux"]),
                fmt=".", ms=2, color=SERIES[0], ecolor="#93c5fd", elinewidth=0.4)
    a0.set_ylabel("relative flux (I band)", fontsize=8)
    a0.set_title("OGLE-2011-BLG-0462 (OGLE-IV EWS photometry)", fontsize=9, loc="left")
    mid = res["window_start_bjd"] + res["window_days"] / 2 - 2450000
    a1.bar(mid, res["p_lens"], width=res["window_days"] * 0.45, color=SERIES[1], alpha=0.8)
    a1.set_ylim(0, 1.05)
    a1.set_ylabel("P(lens)", fontsize=8)
    a1.set_xlabel("HJD - 2450000", fontsize=8)
    for ax in (a0, a1):
        _style(ax)
    fig.tight_layout()
    print("figure:", save(fig, cfg.path("reports") / "figures" / "ogle-2011-blg-0462.png"))


if __name__ == "__main__":
    main()

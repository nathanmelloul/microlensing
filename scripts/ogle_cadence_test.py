"""Is the OGLE-2011-BLG-0462 tE posterior wrong because of the data or the model?

Injects the OGLE EWS solution for the event (tE 147.7 d, u0 0.004, source
fraction 0.078, no parallax) three ways and runs ``romanlens infer`` on each:

  ogle_cadence   OGLE's own time stamps and relative errors (ground cadence, ~8% of
                 Roman cells per window)
  roman_cadence  a continuous Roman 12.1-min cadence with Roman noise at the same
                 baseline brightness, plus a baseline season one year earlier
  real           the real OGLE photometry (for comparison)

If ``roman_cadence`` recovers a long tE and ``ogle_cadence`` does not, the short
tE on the real event is a cadence/coverage effect, not a failure of the model on
long, highly magnified, blended events.

    python scripts/ogle_cadence_test.py
"""
from __future__ import annotations

import logging
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from romanlens.config import load_config  # noqa: E402
from romanlens.infer import read_lightcurves, run_inference  # noqa: E402
from romanlens.roman import RomanSurvey  # noqa: E402

EWS = dict(t0=2455763.327, tE=147.7, u0=0.004, fs=0.078)


def pspl_flux(t, t0, tE, u0, fs):
    u = np.sqrt(u0 ** 2 + ((t - t0) / tE) ** 2)
    A = (u ** 2 + 2) / (u * np.sqrt(u ** 2 + 4))
    return fs * A + (1 - fs)


def main() -> None:
    warnings.filterwarnings("ignore")
    logging.basicConfig(level=logging.WARNING)
    cfg = load_config(overrides=["inference.min_coverage=0.0"])   # OGLE windows: <= 12% coverage
    rng = np.random.default_rng(462)
    real = next(iter(read_lightcurves(ROOT / "data/external/ogle-2011-blg-0462/phot.dat", "ogle").values()))
    base = np.median(real["flux"][real["time"] < 2455500])          # 2010 = unmagnified

    # 1) OGLE cadence: real time stamps, real relative errors, synthetic event
    t = real["time"].to_numpy()
    rel = (real["flux_err"] / real["flux"]).to_numpy()
    f = pspl_flux(t, **EWS)
    og = pd.DataFrame({"star_id": "ogle_cadence", "time": t,
                       "flux": f * (1 + rel * rng.standard_normal(t.size)), "flux_err": f * rel})

    # 2) Roman cadence: same event, a baseline season a year before, Roman noise at mag 19
    survey = RomanSurvey(cfg["roman"], int(cfg["simulation"]["patch"]))
    noise = survey.noise
    W, cad = survey.window_days, survey.cadence_d
    tr = np.r_[np.arange(EWS["t0"] - 365.25 - W / 2, EWS["t0"] - 365.25 + W / 2, cad),
               np.arange(EWS["t0"] - W / 2, EWS["t0"] + W / 2, cad)]
    fr = pspl_flux(tr, **EWS)
    sr = noise.sigma_rel(fr, 19.0)                      # already in units of the baseline flux
    ro = pd.DataFrame({"star_id": "roman_cadence", "time": tr,
                       "flux": fr + sr * rng.standard_normal(tr.size), "flux_err": sr})

    r = real.assign(star_id="real", flux=real["flux"] / base, flux_err=real["flux_err"] / base)
    tab = pd.concat([og, ro, r[["star_id", "time", "flux", "flux_err"]]], ignore_index=True)
    path = ROOT / "data" / "external" / "ogle-2011-blg-0462" / "cadence_test.parquet"
    tab.to_parquet(path, index=False)
    res = run_inference(cfg, path, ROOT / "reports" / "ogle_cadence_test.csv", fmt="table", threshold=0.5)
    # the window that contains the peak, for each version
    res["peak_in"] = (res["window_start_bjd"] <= EWS["t0"]) & (EWS["t0"] < res["window_start_bjd"] + res["window_days"])
    cols = ["star_id", "window_start_bjd", "coverage", "p_lens", "t_E_p16", "t_E_p50", "t_E_p84",
            "u_0_p50", "fs_p50", "t_E_fs_p16", "t_E_fs_p50", "t_E_fs_p84", "pi_E_p50", "mass_msun_p50", "p_bh_cut"]
    cols = [c for c in cols if c in res]
    print(res[res["peak_in"]][cols].to_string(index=False, float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()

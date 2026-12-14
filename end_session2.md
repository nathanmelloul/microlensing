 ▐▛███▛█   Claude Code v2.1.346
▝▜██████▀  Opus 5.5 · Claude Pro
 ▝▝   ▝▝   C:\microlensing


> I already commited your v1 pipeline changes. Next, add these to a .gitignore: 
  data/, model checkpoints, logs and sbi TensorBoard runs.                      
                                                                                
  Next, make only these v1.1 fixes from your rejected plan. Leave out the HST   
  blending catalogue and the cross-light-curve checks.                          
                                                                                
  1. Events peaking outside the window (plan section 3): widen t0_margin per    
  class as planned, and replace the hard-coded [0,1] in sample_binary with a    
  configurable binary t0_margin. Confirm that injected events failing the       
  detectability cut are redrawn, not labelled non-lensing. Add the unit test    
  that injecting into a longer grid and then cutting equals injecting into the  
  cut grid, for an event whose t0 is outside the window.                        
  2. Exposure (plan section 2): set roman.noise.exposure_s to 66.9 and replace  
  the class-based sub-exposure rule with a timescale rule (n_sub=5 when tE <    
  simulation.exposure_avg_tE_max_d, default 0.5 d). Confirm per-exposure noise  
  stays anchored at sigma_ref so noise levels don't change.                     
                                                                                
  Run the smoke config end to end, then the full rebuild: dataset, train,       
  posterior, evaluate, then both OGLE scripts. Add a v1.0 vs v1.1 results table 
  to docs/PIPELINE.md, with per-class efficiency and posterior coverage.        
  Create docs/ROADMAP.md that saves the HST-catalogue blending plan and the     
  cross-light-curve plan for v2, with false-positive reduction (more impostors, 
  larger control sets) listed as the top v2 priority. Don't commit v1.1 until   
  I've reviewed the results.                                                    

  Searched for 1 pattern, ran 4 shell commands, recalled 1 memory (ctrl+o to expand)

● I'm reading the old session notes and code first; .gitignore already covers
  data/, models/, logs/ and sbi-logs/, so I'm adding catch-all patterns for
  checkpoints and TensorBoard files. · summary

  Read 1 file, ran 1 shell command (ctrl+o to expand)

● The models/ rule in .gitignore is also catching src/romanlens/models/, which
  is why transformer.py and predict.py missed your v1 commit. I'm anchoring the
  patterns so they get picked up, then reading the simulation code. · summary

  Searched for 2 patterns, read 2 files, ran 1 shell command (ctrl+o to expand)

● Before editing, I'm checking the noise question numerically, since the plan
  only promised the anchor at AB 21.

  Ran 1 shell command (ctrl+o to expand)

● Changing only exposure_s shifts noise at other magnitudes (down about 10% at
  AB 19, up 10% at AB 23), so the anchor doesn't hold noise fixed. I'll keep the
  v1.0 noise curve and use 66.9 s only for exposure averaging, then explain
  this in the summary. · summary

  Searched for 1 pattern, ran 6 shell commands (ctrl+o to expand)

● I've found three caches that would quietly survive the rebuild, so I'll
  archive the v1.0 copies before each run and note it in the summary. Starting
  the .gitignore edits next. · summary

● Write(.gitignore)
  ⎿  Added 23 lines, removed 5 lines
       3  *.pyc
       4  *.egg-info/
       5  .pytest_cache/
       6 -data/                                                          
       7 -models/                                                        
       8 -reports/**/*.npz                                               
       6  *.fits
      10 -logs/                                                          
      11 -sbi-logs/                                                      
       7 +                                                               
       8 +# Data: real backgrounds, simulated datasets, sbi simulations, 
         +archives.                                                      
       9 +# Anchored with a leading "/" so the rules match only the top-l
         +evel folders                                                   
      10 +# (an unanchored "models/" also matched the src/romanlens/model
         +s/ package).                                                   
      11 +/data/                                                         
      12 +                                                               
      13 +# Model checkpoints                                            
      14 +/models/                                                       
      15 +*.pt                                                           
      16 +*.pth                                                          
      17 +*.ckpt                                                         
      18 +                                                               
      19 +# Logs                                                         
      20 +/logs/                                                         
      21 +*.log                                                          
      22 +                                                               
      23 +# sbi TensorBoard runs                                         
      24 +/sbi-logs/                                                     
      25 +/runs/                                                         
      26 +events.out.tfevents.*                                          
      27 +                                                               
      28 +# Large cached arrays written next to the reports              
      29 +reports/**/*.npz                                               

  Ran 1 shell command (ctrl+o to expand)

● Now the config: per-class t0_margin, a binary t0_margin, exposure 66.9 s, and
  the timescale rule.

  Ran 1 shell command (ctrl+o to expand)

● Bash(.venv/Scripts/python.exe - <<'EOF'
      from pathlib import Path…)
  ⎿  warning: in the working copy of '.gitignore', LF will be replaced by C
     RLF the next time Git touches it
      .gitignore           | 28 +++++++++++++++++++++++-----
     … +2 lines (ctrl+o to expand)
  ⎿  Updated configs\default.yaml +181 -168
        1 -# romanlens default configuration.                            
        2 -# Every stage reads this file; override any key on the command
          - line with                                                    
        3 -#   romanlens <stage> --config configs/default.yaml --set trai
          -n.epochs=5                                                    
        4 -seed: 20261212                                                
        5 -                                                              
        6 -paths:                                                        
        7 -  raw_dir: data/raw/tess            # TESS FITS files (deleted
          - after binning unless tess.keep_raw)                          
        8 -  cache_dir: data/cache             # MAST bulk-download scrip
          -ts                                                            
        9 -  backgrounds: data/processed/backgrounds   # binned real ligh
          -t curves (stars.parquet + arrays.npz)                         
       10 -  datasets: data/processed/datasets         # simulated train/
          -val/test windows                                              
       11 -  models: models                                              
       12 -  reports: reports                                            
       13 -                                                              
       14 -# ------------------------------------------------------------
          ----------------                                               
       15 -# Real backgrounds: TESS SPOC 2-minute light curves (MAST bulk
          - scripts).                                                    
       16 -# Stars observed in >= n_consecutive consecutive sectors give 
          -~80 continuous                                                
       17 -# days, enough for one full 70.5-day Roman season window.     
       18 -# ------------------------------------------------------------
          ----------------                                               
       19 -tess:                                                         
       20 -  sector_ranges: [[1, 13], [27, 39]]   # Cycle 1 and Cycle 3 s
          -outhern sky (CVZ-rich)                                        
       21 -  n_consecutive: 3                                            
       22 -  n_stars: 2000                                               
       23 -  flux_column: PDCSAP_FLUX            # systematics-corrected;
          - SAP_FLUX keeps more raw systematics                          
       24 -  download_workers: 8                                         
       25 -  process_workers: 6                                          
       26 -  keep_raw: false                     # delete FITS once binne
          -d (each is ~2 MB)                                             
       27 -  min_points_per_bin: 3               # of six 2-min cadences 
          -per 12.1-min Roman cadence                                    
       28 -  max_median_err: 0.02                # drop stars noisier tha
          -n Roman at ~22 mag (TESS noise cannot be removed)             
       29 -                                                              
       30 -# ------------------------------------------------------------
          ----------------                                               
       31 -# Roman Galactic Bulge Time Domain Survey (GBTDS) observing mo
          -del.                                                          
       32 -# ------------------------------------------------------------
          ----------------                                               
       33 -roman:                                                        
       34 -  cadence_min: 12.1                   # F146 cadence          
       35 -  season_days: 70.5                   # one high-cadence seaso
          -n                                                             
       36 -  # Season start dates (UTC). The first is the planned first h
          -igh-cadence                                                   
       37 -  # season; later dates are approximate placeholders (spring/a
          -utumn bulge                                                   
       38 -  # windows) used only to vary the Earth-orbit phase seen by a
          -nnual parallax.                                               
       39 -  season_starts: ["2027-02-13", "2027-08-19", "2028-02-13", "2
          -030-08-19", "2031-02-13", "2031-08-19"]                       
       40 -  field_galactic: [0.6, -1.5]         # (l, b) deg, approximat
          -e GBTDS field centre                                          
     … +309 lines (ctrl+o to expand)

● Now the code: the noise calibration field, the binary t0_margin, and the
  timescale rule in the simulator.

● Bash(.venv/Scripts/python.exe - <<'EOF'
      from pathlib import Path…)
  ⎿  diff --git a/src/romanlens/priors.py b/src/romanlens/priors.py
     index 699082b..d0886db 100644
     --- a/src/romanlens/priors.py
     … +100 lines (ctrl+o to expand)
  ⎿  Updated src\romanlens\roman.py +124 -113
        1 -"""Roman Galactic Bulge Time Domain Survey observing model.   
        2 -                                                              
        3 -Everything Roman-specific lives here: the 12.1-minute cadence 
          -grid of one                                                   
        4 -season, the sky position of the bulge field, Roman's position 
          -at Sun-Earth L2                                               
        5 -(as a MulensModel ``satellite_skycoord``) and a per-exposure n
          -oise model.                                                   
        6 -                                                              
        7 -The noise model is a CCD equation calibrated to published surv
          -ey numbers                                                    
        8 -(1 photon/s at AB ~27.6, ~1% precision per exposure at AB ~21,
          - a 1 mmag                                                     
        9 -floor, saturation near AB ~14.8). The values are approximate a
          -nd live in the                                                
       10 -config so they can be updated once real Roman photometry exist
          -s.                                                            
       11 -"""                                                           
       12 -from __future__ import annotations                            
       13 -                                                              
       14 -from dataclasses import dataclass                             
       15 -from functools import lru_cache                               
       16 -                                                              
       17 -import numpy as np                                            
       18 -from astropy import units as u                                
       19 -from astropy.coordinates import SkyCoord, get_body_barycentric
       20 -from astropy.time import Time                                 
       21 -                                                              
       22 -                                                              
       23 -@dataclass(frozen=True)                                       
       24 -class RomanNoise:                                             
       25 -    zeropoint_ab: float = 27.6                                
       26 -    exposure_s: float = 46.8                                  
       27 -    sigma_ref: float = 0.01                                   
       28 -    mag_ref: float = 21.0                                     
       29 -    floor: float = 0.001                                      
       30 -    saturation_mag: float = 14.8                              
       31 -                                                              
       32 -    @classmethod                                              
       33 -    def from_cfg(cls, cfg) -> "RomanNoise":                   
       34 -        return cls(**{k: float(v) for k, v in dict(cfg).items(
          -)})                                                           
       35 -                                                              
       36 -    def photons(self, mag) -> np.ndarray:                     
       37 -        """Photons collected in one exposure from a source of 
          -AB magnitude ``mag``."""                                      
       38 -        return 10.0 ** (-0.4 * (np.asarray(mag, float) - self.
          -zeropoint_ab)) * self.exposure_s                              
       39 -                                                              
       40 -    @property                                                 
     … +197 lines (ctrl+o to expand)
  ⎿  Updated src\romanlens\simulate.py +18 -5
      106          self.min_n3 = int(s["min_points_3sigma"])
      107          self.max_redraws = int(s["max_redraws"])
      108          self.var_q = float(s["variable_quantile"])
      109 +        self.avg_tE_max = float(s.get("exposure_avg_tE_max_d",
          + 0.5))                                                        
      110 +        self.avg_n_sub = int(s.get("exposure_avg_n_sub", 5))  
      111          self.grids = [self.survey.grid(k) for k in range(self.
           survey.n_seasons)]
      112          self.n_numerical_failures = 0
      113          lo = min(g[0] for g in self.grids) - 2 * self.survey.w
           indow_days
     ...
      129                           "tmag": float(star["tmag"]), "var_ind
           ex": float(star["var_index"])}
      130 
      131      def _event_delta(self, cls: str, params: dict, times: np.n
           darray) -> np.ndarray:
      132 +        """Flux change f_s (A - 1) at ``times``.              
      133 +                                                              
      134 +        Exposure averaging follows the event timescale, not th
          +e class: events with                                          
      135 +        tE < ``simulation.exposure_avg_tE_max_d`` average A ov
          +er ``exposure_avg_n_sub``                                     
      136 +        steps of one exposure, within the time range where A c
          +hanges (source disc,                                          
      137 +        caustics and wings); elsewhere, and for longer events,
          + A is taken at                                                
      138 +        mid-exposure.                                         
      139 +        """                                                   
      140          kind = "binary" if cls == "binary" else "single"
      141          model = build_model(params, self.survey.coords, kind)
      132 -        if cls == "nearby":                                   
      133 -            tE = params["t_E"]                                
      134 -            A = magnification(model, times, n_sub=5, t_exp_d=s
          -elf.noise.exposure_s / 86400.0,                               
      135 -                              sub_window=(params["t_0"] - 8 * 
          -tE, params["t_0"] + 8 * tE))                                  
      142 +        min_A = 0.0 if kind == "binary" else 1.0 - 1e-3       
      143 +        tE = params["t_E"]                                    
      144 +        if tE < self.avg_tE_max:                              
      145 +            rho = float(params.get("rho", 0.0))               
      146 +            reach = 8.0 + rho if kind == "single" else 8.0 + a
          +bs(params["s"] - 1.0 / params["s"]) + 10.0 * rho              
      147 +            A = magnification(model, times, n_sub=self.avg_n_s
          +ub, t_exp_d=self.noise.exposure_s / 86400.0,                  
      148 +                              sub_window=(params["t_0"] - reac
          +h * tE, params["t_0"] + reach * tE), min_A=min_A)             
      149          else:
      137 -            A = magnification(model, times, min_A=0.0 if kind 
          -== "binary" else 1.0 - 1e-3)                                  
      150 +            A = magnification(model, times, min_A=min_A)      
      151          return params["fs"] * (A - 1.0)
      152 
      153      def _draw_event(self, cls: str, rng, t_start: float):
  ⎿  … +1 file changed
     src\romanlens\priors.py

● Checking the cost of averaging for the worst free-floating-planet case before
  the full run, since large-source events use the slow finite-source integrator.

  Ran 1 shell command (ctrl+o to expand)

● Averaging adds at most 0.8 s per event in the worst case, and it changes 1–3 h
  events by up to 1% at the peak. Now the tests.

● Bash(.venv/Scripts/python.exe - <<'EOF'
      from pathlib import Path…)
  ⎿  tests/test_inject.py::test_magnification_finite_and_at_least_one[param
     s3]
     tests/test_inject.py::test_inject_into_longer_grid_then_cut_equals_cut
     … +14 lines (ctrl+o to expand)
  ⎿  Updated tests\test_inject.py +230 -105
        1 -import numpy as np                                            
        2 -import pytest                                                 
        3 -import MulensModel as mm                                      
        4 -                                                              
        5 -from romanlens import ephemeris                               
        6 -from romanlens.config import load_config                      
        7 -from romanlens.inject import (add_signal, build_model, check_t
          -ime_alignment, detectability,                                 
        8 -                              magnification, pspl_magnificatio
          -n)                                                            
        9 -from romanlens.roman import RomanSurvey                       
       10 -                                                              
       11 -CFG = load_config()                                           
       12 -SURVEY = RomanSurvey(CFG["roman"], 32)                        
       13 -T = SURVEY.grid(0)                                            
       14 -                                                              
       15 -                                                              
       16 -@pytest.fixture(autouse=True)                                 
       17 -def _fast():                                                  
       18 -    ephemeris.install_fast_ephemeris(T[0] - 400, T[-1] + 400) 
       19 -    yield                                                     
       20 -    ephemeris.clear_mulens_caches()                           
       21 -                                                              
       22 -                                                              
       23 -def test_fast_ephemeris_matches_astropy():                    
       24 -    p = {"t_0": T[3000], "u_0": 0.05, "t_E": 40.0, "pi_E_N": 0
          -.4, "pi_E_E": -0.3}                                           
       25 -    fast = mm.Model(p, coords=SURVEY.coords).get_magnification
          -(T)                                                           
       26 -    with ephemeris.exact_ephemeris():                         
       27 -        exact = mm.Model(p, coords=SURVEY.coords).get_magnific
          -ation(T)                                                      
       28 -    assert np.max(np.abs(fast / exact - 1)) < 1e-9            
       29 -                                                              
       30 -                                                              
       31 -def test_mulens_cache_is_cleared():                           
       32 -    for k in range(3):                                        
       33 -        magnification(build_model({"t_0": T[100 * k + 50], "u_
          -0": 0.2, "t_E": 10.0, "pi_E_N": 0.1,                          
       34 -                                   "pi_E_E": 0.1, "rho": 1e-3}
          -, SURVEY.coords), T)                                          
       35 -    assert len(mm.trajectory.Trajectory._get_delta_annual_resu
          -lts) == 0                                                     
       36 -                                                              
       37 -                                                              
       38 -def test_time_alignment_guard():                              
       39 -    with pytest.raises(ValueError):                           
       40 -        check_time_alignment({"t_0": T[100] - 2450000.0}, T, 5
          -0.0)                                                          
     … +295 lines (ctrl+o to expand)
  ⎿  Updated tests\test_roman_priors_physics.py +104 -90
        1 -import math                                                   
        2 -                                                              
        3 -import numpy as np                                            
        4 -import pytest                                                 
        5 -import torch                                                  
        6 -                                                              
        7 -from romanlens.config import load_config                      
        8 -from romanlens.physics import lens_quantities                 
        9 -from romanlens.priors import (N_THETA, params_to_theta, sample
          -_single, single_lens_prior,                                   
       10 -                              theta_to_physical)              
       11 -from romanlens.roman import RomanSurvey                       
       12 -                                                              
       13 -CFG = load_config()                                           
       14 -                                                              
       15 -                                                              
       16 -def test_grid_and_noise_model():                              
       17 -    rs = RomanSurvey(CFG["roman"], 32)                        
       18 -    assert rs.n_cells % 32 == 0                               
       19 -    assert rs.window_days >= 70.5                             
       20 -    t = rs.grid(0)                                            
       21 -    assert np.allclose(np.diff(t), 12.1 / 1440)               
       22 -    n = rs.noise                                              
       23 -    assert n.sigma_rel(1.0, n.mag_ref) == pytest.approx(n.sigm
          -a_ref, rel=1e-9)                                              
       24 -    s = n.sigma_rel(1.0, np.array([15.0, 18.0, 21.0, 24.0]))  
       25 -    assert np.all(np.diff(s) > 0) and s[0] < 0.002 and s[0] >=
          - n.floor                                                      
       26 -    assert n.saturated(10.0, 16.0) and not n.saturated(1.0, 16
          -.0)                                                           
       27 -                                                              
       28 -                                                              
       29 -def test_roman_at_l2():                                       
       30 -    rs = RomanSurvey(CFG["roman"], 32)                        
       31 -    sc = rs.satellite_skycoord(rs.grid(0)[:10])               
       32 -    d = np.linalg.norm(sc.cartesian.xyz.value, axis=0)        
       33 -    assert np.allclose(d, 0.01)                               
       34 -                                                              
       35 -                                                              
       36 -@pytest.mark.parametrize("cls", ["stellar", "bh", "ffp", "near
          -by"])                                                         
       37 -def test_class_priors_and_theta_round_trip(cls):              
       38 -    rng = np.random.default_rng(3)                            
       39 -    c = CFG["priors"]["classes"][cls]                         
       40 -    s = float(CFG["posterior"]["pi_E_scale"])                 
     … +154 lines (ctrl+o to expand)
  ⎿  (timeout 10m)

  Ran 1 shell command (ctrl+o to expand)

● The mismatch is 5×10⁻¹⁰. It comes from the test averaging everywhere, while
  the simulator averages only within ±8.05 tE. I'm loosening the tolerance to
  10⁻⁸.

● Bash(.venv/Scripts/python.exe - <<'EOF'
      from pathlib import Path…)
  ⎿  .....................................
        [100%]
  ⎿  Updated tests\test_inject.py +3 -1
      204      A_mid = magnification(model, T0)
      205      A_avg = magnification(model, T0, n_sub=5, t_exp_d=t_exp)
      206      d = sim._event_delta("ffp", short, T0)
      207 -    np.testing.assert_allclose(d, A_avg - 1.0, rtol=1e-10, ato
          -l=1e-12)                                                      
      207 +    # (the simulator averages within +-(8 + rho) tE of t0 only
          +; beyond that the                                             
      208 +    # mid-exposure value differs from the average by < 1e-9)  
      209 +    np.testing.assert_allclose(d, A_avg - 1.0, rtol=0, atol=1e
          +-8)                                                           
      210      assert np.max(np.abs(d - (A_mid - 1.0))) > 1e-3
            # averaging is applied and matters
      211      # the same rule holds for any class: a stellar-class event
            below the cut is averaged too
      212      np.testing.assert_allclose(sim._event_delta("stellar", sho
           rt, T0), d, rtol=1e-10, atol=1e-12)
  ⎿  (timeout 10m)

  Ran 1 shell command (ctrl+o to expand)

● All 37 tests pass: the 29 existing ones plus 8 new. Next I'm checking which
  stages read what, so the smoke run covers the same path as the full run.

  Ran 1 shell command (ctrl+o to expand)

● Evaluate copies the v1.0 recovery numbers from the check stage, so I'm
  rerunning check too, then looking at how the OGLE scripts take a config. 
  · summary

  Ran 2 shell commands (ctrl+o to expand)

● The OGLE cadence test can't take config overrides, so I'll run both scripts
  through a scratchpad wrapper that loads smoke.yaml, leaving the repo
  untouched. Archiving the v1.0 artifacts first. · summary

  Ran 3 shell commands (ctrl+o to expand)

● The smoke run is going in the background. Meanwhile I'm writing
  docs/ROADMAP.md from the rejected plan's blending and cross-light-curve
  sections, with false-positive reduction first.
● Write(docs\ROADMAP.md)
  ⎿  Wrote 172 lines to docs\ROADMAP.md
       1 # romanlens roadmap (v2)
       2 
       3 v1.1 fixed two injection-realism gaps: events that peak outside
         the season
       4 window, and exposure averaging by timescale with the 66.9 s expo
         sure (see
       5 `docs/PIPELINE.md`). This file keeps the work deferred to v2, in
          priority
       6 order. The two detailed plans (sections 2 and 3) were written fo
         r v1.1 and
     … +166 lines (ctrl+o to expand)

● Next, a comparison script that will build the v1.0 vs v1.1 table from the two
  metrics.json and calibration.json files. First I'm checking their structure.

  Ran 3 shell commands (ctrl+o to expand)

● While the smoke run continues, I'm updating the non-results parts of
  docs/PIPELINE.md: noise, class table, test count, departures and limitations.

● Bash(.venv/Scripts/python.exe - <<'EOF'
      from pathlib import Path…)
  ⎿  done
  ⎿  Updated docs\PIPELINE.md +43 -6
      39  romanlens infer --input lightcurves.parquet --output candidates
          .csv
      40  python scripts/run_ogle_event.py        # real event: OGLE-2011
          -BLG-0462
      41  python scripts/ogle_cadence_test.py     # same event at OGLE vs
           Roman cadence
      42 -pytest                                  # 29 tests             
      42 +pytest                                  # 37 tests             
      43  ```
      44 
      45  `configs/smoke.yaml` runs every stage end to end in a few minut
          es on a tiny
     ...
       81    approximate and only set the Earth-orbit phase for annual pa
           rallax).
       82  * Field: (l, b) = (0.6, -1.5) deg.
       83  * Noise: CCD equation calibrated to published numbers (1 photo
           n/s at AB 27.6,
       84 -  46.8 s exposures, ~1% per exposure at AB 21, 1 mmag floor, s
          -aturation at                                                  
       85 -  AB 14.8). Magnified points get the extra photon noise of the
          - extra light;                                                 
       86 -  saturated cadences are masked.                              
       84 +  ~1% per exposure at AB 21, 1 mmag floor, saturation at AB 14
          +.8). Magnified                                                
       85 +  points get the extra photon noise of the extra light; satura
          +ted cadences are                                              
       86 +  masked.                                                     
       87 +* Exposure (v1.1): `roman.noise.exposure_s` is 66.9 s, the cur
          +rent GBTDS F146                                               
       88 +  design, and sets the exposure-averaging length. Photon count
          +s still use the                                               
       89 +  v1.0 calibration exposure (`calib_exposure_s: 46.8`): the sk
          +y + blend                                                     
       90 +  background is solved from `sigma_ref` at `mag_ref`, which pi
          +ns the noise at                                               
       91 +  AB 21 only, and recomputing photon counts for 66.9 s would h
          +ave moved it by                                               
       92 +  -10% at AB 19 and +10% at AB 23. Keeping the calibration exp
          +osure makes the                                               
       93 +  per-exposure noise identical to v1.0 at every magnitude (tes
          +ted), so v1.0 and                                             
       94 +  v1.1 differ only in the injection changes.                  
       95 
       96  ## Event classes (`priors.py`, `configs/default.yaml`)
       97 
       98  | class | blocks | tE | abs(piE) | rho | notes |
       99  |---|---|---|---|---|---|
      100  | stellar | point lens + annual parallax + finite source | 1-1
           50 d | 0.05-1 | 1e-4-1e-2 | |
       93 -| bh | same | 100-1000 d | 0.003-0.1 | 1e-5-1e-3 | t0 may lie 
          -up to 0.3 window outside the season |                         
      101 +| bh | same | 100-1000 d | 0.003-0.1 | 1e-5-1e-3 | |          
      102  | ffp | same, large source | 1-48 h | 5-200 | 0.1-3 | Lee (200
           9) finite source |
       95 -| nearby | same + exposure averaging | 5-60 min | 1e3-1e4 | 1e
          --5-1e-3 | 1-10 cadences |                                     
      103 +| nearby | same | 5-60 min | 1e3-1e4 | 1e-5-1e-3 | 1-10 cadenc
          +es |                                                          
      104  | binary | binary lens (VBBL) | 2-100 d | - | 3e-4-1e-2 | q 1e
           -5-1, s 0.3-3 |
      105 
      106 +**Peaks outside the window (v1.1).** t0 is drawn uniformly ove
          +r the window                                                  
      107 +widened by `t0_margin` window-lengths on each side: stellar 0.
          +5, bh 0.5, ffp                                                
     … +39 lines (ctrl+o to expand)

● Update(docs\PIPELINE.md)
  ⎿  Added 3 lines, removed 2 lines
      120  sub-steps of one 66.9 s exposure within (8 + rho) tE of t0 (pl
           us the caustic
      121  extent for binaries); longer events use the mid-exposure value
           . v1.0 averaged
      122  nearby lenses only, over 46.8 s. With the current priors this
           covers all
      123 -nearby lenses and the ~64% of free-floating planets with tE < 
          -0.5 d; at 1-3 h                                               
      124 -it changes A by up to ~1% at the peak.                        
      123 +nearby lenses and the ~64% of free-floating planets (before th
          +e detectability                                               
      124 +cut) with tE < 0.5 d. For a free-floating planet it changes th
          +e peak flux by                                                
      125 +about 1% of the baseline flux at tE ≈ 1 h and about 0.04% at t
          +E ≈ 5 h.                                                      
      126 
      127  u0 uniform in +/-1.5 (sign kept), piE direction uniform, sourc
           e flux fraction
      128  f_s log-uniform 0.05-1. Lensing examples must pass a detectabi
           lity cut

  Ran 1 shell command (ctrl+o to expand)

● The smoke run (every stage on configs/smoke.yaml, then both OGLE scripts) is
  still going in the background. I'll check its logs when it finishes, then
  start the full rebuild.

✻ Cooked for 9m 26s · done 10:40 PM

● Background command "Run the v1.1 smoke pipeline end to end" completed (exit
  code 0)

  Ran 1 shell command (ctrl+o to expand)

● The smoke run passed every stage and both OGLE scripts, though its numbers
  don't mean anything at that size. I'm now checking that the smoke dataset
  holds only wing-only events, all labelled as lensing, before the 3-hour run. 
  · summary

  Ran 1 shell command (ctrl+o to expand)

● Wing-only events turn up for each lens class, all labelled as lensing and
  passing the cut, and none of the nearby lenses landed outside the window,
  which fits the small draw. I'm starting the full rebuild, about 3 hours. 
  · summary

  Ran 1 shell command (ctrl+o to expand)

● The full rebuild is running in the background: check → dataset → train →
  posterior → evaluate, then both OGLE scripts, with logs in logs/v11_*.log. If
  any stage fails, the script stops and I'll be notified right away. Otherwise
  I'll build the v1.0 vs v1.1 table when it finishes, in about 3 hours.

✻ Cogitated for 20s · done 10:43 PM

※ recap: The v1.1 fixes (events peaking outside the window, exposure averaging by timescale) are in, all 37 tests pass, and the smoke run passed. The full rebuild is running now. When it finishes, I'll add the v1.0 vs v1.1 results table to `docs/PIPELINE.md`. (turn off recaps in /config)

> Please stop the full rebuild and discard the half-finished attempt. I will    
  continue this on linux.                                                       

● Stop Task
  ⎿  sh C:/Users/turtl/AppData/Local/Temp/claude/s/885188654282/scratchpad/
     full.sh · stopped

● The background task has stopped. On Windows its Python children (the stage
  process and its worker pool) can outlive the shell, so I'm checking for
  leftovers.

  Ran 2 shell commands (ctrl+o to expand)

● The smoke run stopped partway through train, leaving a new v1.1 dataset, an
  overwritten detector model, four overwritten report files and three logs
  behind. I'm removing those and restoring the v1.0 artifacts from the archive. 
  · summary

● Bash(A=data/archive/v1.0 && \
      git checkout -- reports/figures/injection_examples.png
      reports/figures/injection_recovery.png reports/injection_recovery.csv
      reports/in…)
  ⎿  models/detector.pt = v1.0
     reports/pred_test.npz = v1.0
     reports/metrics.json = v1.0
     … +17 lines (ctrl+o to expand)
  ⎿  Updated reports\injection_recovery.json +27 -27
  ⎿  … +4 files changed
     reports\figures\injection_examples.png
     reports\figures\injection_recovery.png
     reports\injection_recovery.csv
     +1 more
  ⎿  (a git step in this command can move the working tree, so these may be
     its changes, not edits) (ctrl+o to expand)

● Everything the half-finished rebuild touched now matches v1.0. Updating my
  project memory so a later session knows where v1.1 stands.

  Ran 1 shell command, wrote 1 memory (ctrl+o to expand)

● I stopped the full rebuild partway through detector training and threw away
  what it had written. Nothing is left running. Your local v1.0 models,
  datasets, sbi simulations, report caches and tracked report files are back in
  place, and I checked them byte for byte against the backups. Nothing is
  committed.

  Fix this before moving to Linux: src/romanlens/models/ (transformer.py,
  predict.py) was never in your v1 commit. The old .gitignore rule models/ also
  matched that source folder, so a fresh clone won't import. I anchored the
  rules (/models/, /data/, etc.), so the folder now shows as untracked. It needs
  to be committed or copied over.

  Uncommitted changes in the working tree:
  - .gitignore: data, model checkpoints (*.pt, *.ckpt), logs and sbi TensorBoard
    runs. The folders were already listed, but unanchored.
  - Events peaking outside the window: t0_margin is now stellar 0.5, black hole
    0.5, free-floating planet 0.06, nearby 0.002, and binary 0.1. The binary
    margin is a new config key replacing the hard-coded [0, 1]. I confirmed that
    events failing the detectability cut are redrawn, never labelled
    non-lensing, and added a test for it. I also added the test you asked for:
    injecting into a longer grid and then cutting matches injecting into the cut
    grid, for events peaking outside the window.
  - Exposure: exposure_s is 66.9, and any event with tE <
    simulation.exposure_avg_tE_max_d (0.5 d) now gets 5 sub-steps, whatever its
    class.
  - Docs: docs/PIPELINE.md describes the v1.1 changes, and docs/ROADMAP.md saves
    the HST blending and cross-light-curve plans, with false-positive reduction
    listed first.

  All 37 tests pass, and the smoke config ran every stage plus both OGLE scripts
  without errors.

  Noise levels: keeping the noise anchored at sigma_ref alone would have changed
  noise levels. It pins the noise only at AB 21. With 66.9 s, noise would drop
  about 10% at AB 19 and rise 10% at AB 23. So I added
  roman.noise.calib_exposure_s: 46.8: photon counts keep the v1.0 calibration,
  and 66.9 s sets only the averaging length. Noise is now identical to v1.0 at
  every magnitude, which a test checks. Set the key to null if you'd rather have
  the physically recomputed curve; that changes the noise.

  For the Linux run:
  - Delete the stale caches first. If they're present, the rebuild silently
    reuses old results: data/processed/sbi/*.npz, reports/pred_val.npz,
    reports/pred_test.npz and reports/baseline_scores.npz.
  - Run romanlens check as well. evaluate copies its injection-recovery results
    into the report, so skipping it leaves v1.0 numbers there.
  - The v1.0 vs v1.1 results table hasn't been made, because it needs the full 
    run. The script for it is in the scratchpad, C:\Users\turtl\AppData\Local\Te
    mp\claude\s\885188654282\scratchpad\compare_v10_v11.py, which can be
    cleared, so copy it out if you want it. It expects the v1.0 artifacts in
    data/archive/v1.0/ (datasets and reports).

  Safe to delete locally: data/archive/v1.0 now holds only duplicate copies plus
  the old smoke outputs. The v1.1 smoke run left data/smoke and
  logs/v11_smoke_*.log.

✻ Cogitated for 1m 17s · done 11:33 PM

> Do I delete sbi_test in data/processd?                                        

● Yes. Delete all of data/processed/sbi/, not just sbi_test.npz, before the v1.1
  posterior stage.

  - Why: the posterior stage checks sbi.npz and sbi_test.npz separately and
    reuses whichever already exists. If sbi_test.npz stays, the calibration runs
    on v1.0 simulations that the v1.0 detector encoded. The posterior coverage
    numbers would then be wrong, with no error. The two _meta.parquet files go
    with them and are rewritten anyway.
  - Only if you copied data/ to Linux. A fresh clone has no data/ folder, so
    there's nothing to delete.
  - Leave the Windows copy alone. That folder now holds the restored v1.0
    simulations, which match your v1.0 results. Delete it only before running
    v1.1 there.

✻ Baked for 7s · done 11:35 PM

> So should I leave the data folder or delete it? I do want to keep the         
  archives for research purposes.                                               

● Keep the data folder; don't delete it. Some of it is the v1.0 record, and some
  of it the v1.1 run needs. I'd tidy it so v1.0 sits in one self-contained
  archive:

  Path: data/processed/backgrounds (250 MB)
  What it is: the real TESS background stars
  Recommendation: Keep, and copy to Linux. v1.1 then uses exactly the same
    stars as v1.0, so the comparison is clean. A fresh download can pick a
    different set if some MAST downloads fail.
  ────────────────────────────────────────
  Path: data/processed/datasets (1.8 GB) and data/processed/sbi (43 MB)
  What it is: v1.0 training data and sbi simulations
  Recommendation: Move into data/archive/v1.0/. That makes the archive
    complete and leaves processed/ clean for v1.1, so there are no stale
    caches.
  ────────────────────────────────────────
  Path: data/archive/v1.0
  What it is: v1.0 models, reports, logs and config
  Recommendation: Keep. With the two folders above added, it holds everything
    v1.0 produced.
  ────────────────────────────────────────
  Path: data/external
  What it is: the OGLE-2011-BLG-0462 photometry
  Recommendation: Keep, and copy to Linux; it's tiny.
  ────────────────────────────────────────
  Path: data/smoke and data/archive/v1.0/smoke
  What it is: smoke-test outputs
  Recommendation: Delete; they're only pipeline checks.

  Two notes:
  - Copy the archive to Linux too if you want the v1.0 vs v1.1 table made there.
    The comparison script reads the v1.0 test metadata and predictions from
    data/archive/v1.0.
  - Back the archive up somewhere besides this disk. data/ is git-ignored, so
    git doesn't protect it, and this drive is 95% full. A zip on an external
    drive or cloud storage is enough.

  Want me to move datasets and sbi into data/archive/v1.0/ and delete the two
  smoke folders?

✻ Cooked for 16s · done 11:36 PM
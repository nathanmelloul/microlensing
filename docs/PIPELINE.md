# romanlens pipeline

Microlensing detection and parameter inference for Roman Galactic Bulge Time
Domain Survey (GBTDS) light curves, trained on **real TESS light curves** with
**MulensModel-injected events**, a **1D transformer** detector, and an **sbi
normalizing-flow posterior** converted to lens **mass and Einstein radius**.

```
TESS SPOC 2-min light curves (MAST)           MulensModel
  3 consecutive sectors per star                point lens + annual parallax + finite source,
  binned to Roman's 12.1-min grid               binary lens (VBBL), exposure averaging
  noise degraded to Roman at a drawn mag              |
            |                                         v
            +-----------> inject: add flux f_s (A - 1) + Roman photon noise <---- impostors:
                                     |                                           flares, outbursts,
                                     v                                           glitches, variables
                      70.7-day season windows (8,416 cadences)
                                     |
                1D transformer (conv patch tokens + time embedding + encoder)
                  |-- P(none / single lens / binary lens)   -> detection, natural-rate odds
                  |-- embedding + Gaussian head             -> sbi NPE (neural spline flow)
                                                                  |
                                       posterior over (tE, u0, t0, fs, piE_N, piE_E, rho)
                                                                  |
                               physics: theta_E, mass, D_L, R_E, r~_E, R_s, P(black hole)
```

## Quick start

```powershell
python -m venv .venv; .venv\Scripts\activate
pip install -r requirements.txt; pip install -e .
romanlens backgrounds        # ~8 min: 2,000 TESS stars -> data/processed/backgrounds (250 MB)
romanlens check              # injection gallery + MulensModel injection-recovery fits
romanlens dataset            # ~5 min: 30k/5k/10k simulated season windows
romanlens train              # transformer detector (CPU: ~5 min/epoch; GPU: seconds)
romanlens posterior          # sbi simulations + NPE + calibration
romanlens evaluate           # metrics, baselines, figures -> reports/REPORT.md
romanlens infer --input lightcurves.parquet --output candidates.csv
python scripts/run_ogle_event.py        # real event: OGLE-2011-BLG-0462
python scripts/ogle_cadence_test.py     # same event at OGLE vs Roman cadence
pytest                                  # 37 tests
```

`configs/smoke.yaml` runs every stage end to end in a few minutes on a tiny
dataset (outputs under `data/smoke/`), for checking the code rather than the science.

Every stage reads `configs/default.yaml`; override any key with
`--set section.key=value` or layer a YAML with `--config`. All randomness is
seeded per example (`seed`, split, index), so any dataset can be regenerated
exactly.

### Named data sets and runs (`sets.py`)

All simulation is CPU work. A *data set* does it once and is then read-only, so
training runs (CPU, GPU, different GPU settings, different training seeds) can be
compared on exactly the same windows:

```bash
romanlens dataset --new                 # fresh random seed every time -> data/sets/<id>/ (~4.5 GB)
romanlens dataset --new --seed 123      # recreate a set exactly; --name ID names it (and resumes it)
romanlens sets                          # list sets and the runs on each
romanlens train --data ID --run gpu-a   # -> runs/ID/gpu-a/{run.json,models,reports,sbi}
romanlens all --data ID --run gpu-a     # train -> posterior -> evaluate
romanlens compare --data ID             # every run of the set scored on the CPU, side by side
```

- A set holds train / val / test **and** the 62k posterior simulations as stored
  light curves. The posterior stage only encodes them with the run's detector
  (seconds on a GPU) instead of simulating them again for every detector (~28 min).
- Background stars keep their fixed train / test split, so a new set never puts
  test stars into training.
- A run on a set always uses the set's data settings (`roman`, `simulation`,
  `priors`, `impostors`, `tess`, posterior prior) and its seed; `train.seed` sets
  the initial weights and batch order (default: the data seed).
- `run.json` records the device, torch / HIP versions, `amdgpu cwsr_enable`, GPU
  environment variables, the attention path, skipped non-finite steps, timings and
  metrics. A failed stage is recorded there too.
- `model.attention`: `auto` (step-by-step softmax on ROCm GPUs, see
  `models/transformer.py`), `stock` (torch's fused kernel, for fault experiments) or
  `decomposed`.
- To judge whether a GPU run is accurate enough, compare it with the spread of two
  or three CPU runs that differ only in `train.seed`.
- `v11-base` is the v1.1 data registered as a set (seed 20261212);
  `data/processed/datasets` links to it, so commands without `--data` read the same
  files. `cpu-archive` on it is the CPU-trained v1.1 detector.

## Data: why TESS, and how it becomes Roman-like

RMDC26 was ruled out because every curve contains an event (no controls, no
impostors). The background set is **TESS SPOC 2-minute light curves**:

* public, already extracted light curves (no pixel work), 2-min cadence (finer
  than Roman's 12.1 min, so binning is lossless in time);
* real impostors come for free: flares, eclipsing binaries, rotation,
  pulsation, momentum-dump glitches, scattered-light ramps;
* stars observed in **three consecutive sectors** (~13k eligible in Cycles 1 and
  3) give ~80 continuous days, enough to fill a full **70.5-day Roman season**,
  which is the unit the detector sees (deployment is one season at a time).

Per star: QUALITY == 0 cadences, PDCSAP flux normalised per sector, stitched,
averaged onto the 12.1-minute grid (>= 3 of the ~6 two-minute points per cell).
Per window: renormalised to the window median, a baseline AB magnitude is drawn
(15.5-23), and white noise is added until the per-cadence error matches Roman's
noise model at that magnitude (noise can be added, never removed). Stars
noisier than Roman at ~22 mag are excluded.

**Splits** are by (first sector, camera, CCD) group: stars that share a
detector's systematics never straddle train and test; an injected copy and its
control come from the same split by construction.

## Roman observing model (`roman.py`)

* 12.1-minute F146 cadence, 70.5-day seasons; season start dates in the config
  (the first is the planned first high-cadence season, Feb 2027; later dates are
  approximate and only set the Earth-orbit phase for annual parallax).
* Field: (l, b) = (0.6, -1.5) deg.
* Noise: CCD equation calibrated to published numbers (1 photon/s at AB 27.6,
  ~1% per exposure at AB 21, 1 mmag floor, saturation at AB 14.8). Magnified
  points get the extra photon noise of the extra light; saturated cadences are
  masked.
* Exposure (v1.1): `roman.noise.exposure_s` is 66.9 s, the current GBTDS F146
  design, and sets the exposure-averaging length. Photon counts still use the
  v1.0 calibration exposure (`calib_exposure_s: 46.8`): the sky + blend
  background is solved from `sigma_ref` at `mag_ref`, which pins the noise at
  AB 21 only, and recomputing photon counts for 66.9 s would have moved it by
  -10% at AB 19 and +10% at AB 23. Keeping the calibration exposure makes the
  per-exposure noise identical to v1.0 at every magnitude (tested), so v1.0 and
  v1.1 differ only in the injection changes.

## Event classes (`priors.py`, `configs/default.yaml`)

| class | blocks | tE | abs(piE) | rho | notes |
|---|---|---|---|---|---|
| stellar | point lens + annual parallax + finite source | 1-150 d | 0.05-1 | 1e-4-1e-2 | |
| bh | same | 100-1000 d | 0.003-0.1 | 1e-5-1e-3 | |
| ffp | same, large source | 1-48 h | 5-200 | 0.1-3 | Lee (2009) finite source |
| nearby | same | 5-60 min | 1e3-1e4 | 1e-5-1e-3 | 1-10 cadences |
| binary | binary lens (VBBL) | 2-100 d | - | 3e-4-1e-2 | q 1e-5-1, s 0.3-3 |

**Peaks outside the window (v1.1).** t0 is drawn uniformly over the window
widened by `t0_margin` window-lengths on each side: stellar 0.5, bh 0.5, ffp
0.06, nearby 0.002, binary 0.1 (`priors.binary.t0_margin`; v1.0 hard-coded
binaries to [0, 1] and used 0 for every class except black holes, 0.3). Events
whose peak lies outside the window are seen only in a rising or falling wing,
cut off at the window edge as in real data. Magnification is evaluated
pointwise at each cadence, so injecting into a longer light curve and then
cutting the window gives exactly the same window (tested for an event peaking
outside it). Wing-only draws that fail the detectability cut are redrawn like
any other undetectable draw; they are never kept as non-lensing examples
(tested). The sbi prior's t0 support widens with the margins (-0.5 to 1.5).

**Exposure averaging (v1.1)** follows the timescale, not the class: every
event with tE < `simulation.exposure_avg_tE_max_d` (0.5 d) averages A over 5
sub-steps of one 66.9 s exposure within (8 + rho) tE of t0 (plus the caustic
extent for binaries); longer events use the mid-exposure value. v1.0 averaged
nearby lenses only, over 46.8 s. With the current priors this covers all
nearby lenses and the ~64% of free-floating planets (before the detectability
cut) with tE < 0.5 d. For a free-floating planet it changes the peak flux by
about 1% of the baseline flux at tE ≈ 1 h and about 0.04% at tE ≈ 5 h.

u0 uniform in +/-1.5 (sign kept), piE direction uniform, source flux fraction
f_s log-uniform 0.05-1. Lensing examples must pass a detectability cut
(Delta chi^2 >= 60 over the best-fit *flat* line, >= 2 points above 3 sigma);
undetectable draws are redrawn with the same baseline magnitude, so brightness
is identically distributed across classes and cannot become a shortcut.

Non-lensing examples (50% of training): untouched backgrounds, the most
variable 15% of stars, Davenport (2014) flares, dwarf-nova-like outbursts, and
one-to-three-cadence glitches (the natural impostor of nearby-lens events).

## Detector (`models/transformer.py`)

Input channels per cadence: deviation in units of the window's median error
(asinh), fractional deviation (asinh at 1%), log error, mask. A two-layer conv
stem keeps one-cadence spikes visible; strided "patch" convolutions make 263
tokens of 6.5 h each (plus a max/mean-pooled stem summary); a sinusoidal time
embedding is added; a pre-norm transformer encoder with a [CLS] token attends
over observed tokens only. Heads: 3-way class logits and a Gaussian over the
standardised inference vector (auxiliary loss that teaches the embedding about
parameters). Training: class-weighted cross-entropy + 0.3 x Gaussian NLL,
AdamW, warmup + cosine schedule, early stopping on validation loss.

## Posterior (`posterior.py`) and physics (`physics.py`)

The frozen transformer is a learned summary statistic. Detectable single-lens
simulations (train-split stars) are encoded once; sbi's NPE trains a neural
spline flow q(theta | x) with a small MLP embedding. theta = (log10 tE, u0,
t0/window, log10 f_s, asinh(piE_N/0.01), asinh(piE_E/0.01), log10 rho): asinh
keeps piE smooth through zero while spanning 0.003-10,000.

The sbi prior is the mixture of class priors with an exact density
(`SingleLensPrior`). Training oversamples rare classes; posterior samples are
importance-weighted to a "physical" mixture (90% stellar, 1% black hole, ...)
for reporting. Calibration (coverage and SBC) is measured on held-out
simulations from test-split stars.

Mass and radius: a point-source light curve measures tE and piE but not
theta_E. `physics.py` therefore uses theta_E = theta_*/rho when a source radius
is supplied, otherwise a lognormal relative-proper-motion prior (median
5 mas/yr) for Galactic lenses, or a log-uniform distance prior for
solar-system-scale lenses (piE >= 300), and reports which one was used. Outputs:
M = theta_E / (kappa piE), D_L, R_E = theta_E D_L (AU), r~_E = AU/piE (measured
directly), Schwarzschild radius, P(M > 2.5 M_sun) and the tE/piE black-hole cut.

## Evaluation (`eval/`)

* `check`: injection gallery and MulensModel fits of injected events (tE, u0,
  piE, f_s recovery; chi^2 at the truth per dof; chi^2(truth) - chi^2(best)).
* `evaluate`: ROC, efficiency vs Delta chi^2 / tE / u0 / magnitude per class,
  false positives per million non-lensing windows with Poisson upper limits,
  purity at a natural rate of 1e-5 per star per season, per-impostor false-alarm
  rates, 3-class confusion matrix, and the same metrics for two baselines on the
  same windows: an FFT matched filter (exact PSPL Delta chi^2 over every t0 on a
  tE x u0 grid) and a random forest on 20 hand-built features. Thresholds are set
  on validation windows only.

## Results (first full run, 2026-12-13, CPU only)

Full numbers and figures: `reports/REPORT.md` (regenerated by `romanlens evaluate`).

**Data.** 2,000 TESS stars (3 consecutive sectors each, 0 download failures),
split by (sector, camera, CCD) into 1,479 / 290 / 231 train / val / test stars;
30k / 5k / 10k season windows. Wall time: backgrounds 8 min, datasets 3 min,
detector 99 min (16 epochs), posterior 54 min (62k simulations + NPE), evaluate
~10 min.

**Injection-recovery** (150 MulensModel fits of injected stellar events):
chi^2/dof at the true parameters is 1.005 on quiet stars, so injected signal and
noise model are consistent. tE is recovered to 1.8-5% (median) for tE < 50 d and
41% for tE > 50 d (longer than the window). piE is unconstrained for tE < 5 d,
as expected from 70 days of annual parallax.

**Detection** (held-out test stars, thresholds fixed on validation):

| | AUC | efficiency @ FPR 1e-2 | @ 1e-3 | @ 1e-4 |
|---|---|---|---|---|
| transformer | 0.9925 | 0.879 | 0.689 | 0.654 |
| random forest (20 features) | 0.966 | 0.654 | 0.443 | - |
| matched filter (PSPL Delta chi^2) | 0.885 | 0.069 | 0.030 | - |

| class | stellar | bh | ffp | nearby | binary |
|---|---|---|---|---|---|
| efficiency @ 1e-2 | 0.950 | 0.995 | 0.736 | 0.331 | 0.982 |
| efficiency @ 1e-3 | 0.830 | 0.987 | 0.111 | 0.003 | 0.925 |

False positives: 43 / 5,005 test non-lensing windows at the 1e-2 threshold, 4 at
1e-3 (800 per million, 95% upper limit 1,830), 1 at 1e-4. Nearly all are
**outbursts** (fast rise, slower decay): they are what limits free-floating
planets (tE 1 h - 2 d) and nearby lenses (tE minutes). The matched filter is
poor because real variability and impostors produce Delta chi^2 as large as
lensing. Single vs binary is weak (the argmax moves wholesale with class
weights): most drawn binaries have no caustic crossing and look like point lenses.
Lens vs not, which sets the threshold, is unaffected.

**Posterior** (2,000 held-out simulations, 2,000 samples each): central-interval
coverage is within 2-4 points of nominal for all seven parameters and for log
mass (90% intervals cover 86-91%); SBC rank histograms are flat apart from a
slight U in piE (mildly overconfident). log10 tE is measured to 0.10 dex
(median); piE barely contracts from its prior within one season (contraction
0.03-0.06), so mass leans on the tE-class priors. The black-hole flag
(tE > 120 d, piE < 0.08) separates injected black holes from other lenses with
AUC 0.983 (precision 0.73, recall 0.85 at P > 0.5).

**OGLE-2011-BLG-0462** (`scripts/run_ogle_event.py`, real OGLE-IV photometry):
every 2011 window containing the event scores P(lens) 0.96-0.9998, and the 2010
baseline windows score <= 0.30. The tE posterior (7-12 d) is far from the
published ~270 d. `scripts/ogle_cadence_test.py` shows why: a clean injection of
the OGLE EWS solution on OGLE's own time stamps gives the same wrong answer as
the real data (so the photometry is fine and the cadence is the problem), while
the same event on Roman cadence recovers tE * f_s = 11.5 d [10.1, 13.8] against
a true 11.5 d. With one season and heavy blending (f_s = 0.08, u0 = 0.004)
only tE * f_s is measured, and the prior pulls toward short tE with a
brighter source. This event was identified as a black hole from several
seasons of photometry plus HST astrometry; a single Roman season would flag it
but would not weigh it. `infer` now reports `t_E_fs` and `t_eff` = |u0| tE, the
combinations a season constrains.

## Departures from the handoff, and why

* **Roman-frame simulation, no Earth-Roman satellite parallax.** With piE of
  1e3-1e4, geocentric parameters put the trajectory seen from L2 tens of Einstein
  radii away, so Roman would see no event. A single Roman light curve only
  constrains parameters in Roman's own frame; the Earth-L2 baseline (0.01 AU)
  is only observable with simultaneous ground data (handoff's "paired input",
  still future work). `roman.roman_skycoord` provides the L2 ephemeris for it.
* **Season windows on a fixed grid** instead of a short raw view plus a daily
  binned view: one 70.7-day window covers 5-minute to multi-season events, and
  the conv stem preserves single-cadence structure. Dense [N, L] arrays plus a
  mask replace the long-format Parquet observation table for training
  (`dataset.export_long_format` writes the long format on request).
* **Fast Earth ephemeris.** MulensModel recomputed Earth's position with
  `erfa.epv00` for every event (0.34 s per season window); a spline table of the
  same ephemeris inside `MulensModel.trajectory` makes it 0.006 s, identical to
  1e-13. MulensModel's parallax cache also grows ~140 kB per event and is
  cleared after each injection.
* **Finite-source method.** MulensModel's `finite_source_uniform_WittMao94` is
  singular where u = rho (returned -inf, and a wrong-but-plausible value one
  cadence away). Large-rho events use `finite_source_uniform_Lee09`.
* **Binary lenses can demagnify** (A < 1 in minor-image troughs), so the A >= 1
  assertion applies to single lenses only.
* **Exposure length vs. noise calibration (v1.1).** The 66.9 s exposure is used
  for exposure averaging; the noise curve keeps the v1.0 photon-count
  calibration (see the Roman observing model above).
* **Detectability uses a fitted flat line**, not the true baseline: a long event
  that lifts the whole window uniformly is invisible after normalisation and must
  not be labelled detectable.
* **OGLE impostor templates and Gaia DR4 backgrounds** are not implemented; real
  TESS variability plus synthetic flares/outbursts/glitches fill the impostor
  role for now.

## Known limitations

* **False-positive rates below ~1e-4 are not measured**: 5,000 validation and
  5,000 test non-lensing windows cannot set or verify them. Roman's ~1e8 bulge
  stars need ~1e-7 per window; that requires orders of magnitude more control
  windows (21k eligible TESS stars, many windows each) and probably a second
  stage (a fitted lens model vs. outburst/flare models) for the survivors.
* **Short events vs outbursts**: free-floating planets and nearby lenses lose
  most of their efficiency between FPR 1e-2 and 1e-3 to outburst impostors.
  More impostor training examples, real dwarf-nova/YSO templates (OGLE), and
  colour information (Roman's other filters) are the obvious next steps.
* **One season constrains tE * f_s, not tE**, for blended high-magnification
  events (see OGLE-2011-BLG-0462 above). Multi-season input is needed for
  black-hole masses.
* **Sparse data are out of distribution.** Windows with < 30% cadence coverage
  are scored but not flagged (`inference.min_coverage`); 17 OGLE points in a
  70-day window gave P(lens) 0.85 before this guard.
* TESS stars are bright, red-band and sparse-field; Roman sources are faint,
  infrared and crowded. The magnitude draw and noise degradation close the noise
  gap, not the astrophysical one (bulge variables, blending statistics). An
  adversarial "simulated vs real Roman" check should be run on the first season.
* Black holes (tE 100-1000 d) are only partially visible in one 70-day season;
  their posteriors widen accordingly. Multi-season stacking is future work.
* A light curve measures mass, not darkness: a nearby planet-mass black hole and
  a free-floating planet with the same mass and distance give identical curves.
* Mass is prior-dependent unless theta_E is measured (finite source with a
  known source radius, or astrometric microlensing).
* The noise model is not recalibrated for the 66.9 s exposure: it keeps the
  v1.0 sigma(mag) curve. A recalibration needs the published GBTDS per-exposure
  precision and sky background for the current design.
* Blending fractions are log-uniform and independent of brightness, and each
  light curve is processed alone. The HST-catalogue blending model and the
  cross-light-curve checks are planned for v2 (`docs/ROADMAP.md`).

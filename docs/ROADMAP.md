# romanlens roadmap (v2)

v1.1 fixed two injection-realism gaps: events that peak outside the season
window, and exposure averaging by timescale with the 66.9 s exposure (see
`docs/PIPELINE.md`). This file keeps the work deferred to v2, in priority
order. The two detailed plans (sections 2 and 3) were written for v1.1 and
left out of it; they are saved here as written, with notes where something
must be checked before implementation.

## 1. Top priority: reduce false positives

v1 is limited by false positives, not by efficiency on clean events. At the
1e-3 false-positive threshold nearly every false alarm is an outburst-like
impostor (fast rise, slower decay), and that threshold costs free-floating
planets and nearby lenses most of their efficiency. Rates below ~1e-4 are not
measured at all: 5,000 validation and 5,000 test non-lensing windows cannot
set or verify them, while Roman's ~1e8 bulge stars need ~1e-7 per window.

**1a. More and better impostors**

- Raise the impostor share of training, weighted toward the classes that cause
  false alarms (outbursts first, then flares), and oversample hard negatives
  (`train.hard_negative_weight`, currently 1.0).
- Replace or supplement synthetic outbursts with real templates: OGLE dwarf
  novae, young stellar object dippers and bursters, and flaring stars from the
  OGLE Collection of Variable Stars, fitted with smooth templates and
  re-rendered at Roman cadence (the handoff's `impostors.py` plan).
- Add OGLE eclipsing and ellipsoidal binaries and long-period variables as
  impostors for long events.
- Use colour where it exists: microlensing is achromatic, outbursts and flares
  are not. Roman's secondary filters (about every 12 h) would carry this.

**1b. Larger control sets**

- Measure false-positive rates down to ~1e-6 per window directly. With zero
  false alarms in N control windows, the 95% upper limit is 3/N, so 1e-6 needs
  ~3 million control windows; 1e-7 needs ~30 million.
- Source: ~21k eligible TESS stars (three consecutive sectors), many windows
  per star, plus Gaia DR4 epoch photometry once it is ingested. Keep splits by
  sky region so control windows from one star never straddle train and test.
- Score controls with the frozen detector in a streaming job (no need to store
  the windows); store only scores and metadata.

**1c. Second stage for the survivors**

- For windows above the detector threshold, fit a point-lens model and the
  impostor models (outburst, flare, eclipse) and compare evidence or Δχ².
  Report false-positive rates for detector alone and detector plus second stage.

**Done when:** false positives per million are reported at 1e-5 and 1e-6 per
window with Poisson upper limits, and free-floating-planet and nearby-lens
efficiency at those thresholds is stated next to the v1.1 numbers.

## 2. Realistic blending from an HST catalogue

v1 draws the source flux fraction `fs` log-uniform in 0.05–1, independently of
brightness (from the handoff). The requirement is a realistic value that
depends on *which star in the patch was lensed*: ideally from a space-based
star catalogue, otherwise from real-event fits.

**Data.** HST WFC3 Galactic Bulge Treasury HLSP (GO-11664). Fetch
`https://archive.stsci.edu/pub/hlsp/wfc3bulge/hlsp_wfc3bulge_hst_wfc3_<field>_multi_v2.0_cat.fits`
plus `_art.fits` (artificial-star tests) into `data/external/wfc3bulge/`.
Verify the exact file names on the archive before coding.

- Default field: stanek (l ≈ 0.25, b ≈ −2.15), the closest of the four to the
  GBTDS fields. sweeps and baade selectable via config.
- Reuse the download/retry logic of `io/tess.py:_download`.

**Magnitudes.**

- Convert STMAG to AB: m_AB = m_ST − 5·log10(λ_pivot/Å) + 18.692, with pivots
  F110W 11534 Å, F160W 15369 Å, F814W 8039 Å.
- F146 is the AB flux mean of F110W and F160W; F146 spans about 0.93–2.0 µm.
- Config `blending.extinction_offset_mag` and `blending.density_scale`
  (defaults 0 and 1) adjust between the HST field and the GBTDS field.
  Document them as approximate and run a sensitivity check.

**Completeness.** From the `_art` table, compute completeness against
magnitude, weight stars by 1/completeness, and drop stars below 50%
completeness.

**Patch table.** Treat every catalogue star as a possible source.

- F_patch = flux of all stars within `blending.radius_arcsec` (config; default
  ≈ Roman F146 PSF FWHM, value to be verified from the Roman WFI docs).
- Record fs = F_src / F_patch and patch_mag. Cache to
  `data/processed/blending/<field>.parquet`.

**BlendModel API** (new `src/romanlens/blending.py`).

- `draw_base_mag(rng)`: completeness-weighted marginal of patch_mag, restricted
  to `roman.baseline_mag_range`.
- `draw_fs(rng, base_mag)`: an fs from patches within ±0.1 mag of base_mag,
  i.e. "pick an actual star in a patch this bright".
- `log_density_fs(log_fs, base_mag)`: histogram density for importance weights.

**Simulator** (`simulate.py:Simulator.simulate`).

- Replace `rng.uniform(*mag_range)` with `BlendModel.draw_base_mag` for all
  classes, so lensing and non-lensing windows share one brightness
  distribution and there is no shortcut.
- Lens events take fs from `draw_fs(base_mag)` and redraw it with each event
  redraw: same patch brightness, different star.
- Config `blending.mode: catalog | loguniform` keeps the old behaviour for
  comparison.

**SBI consistency.**

- sbi simulations must draw θ from the training prior. Posterior simulations
  therefore use `fs_source="prior"`, a widened log-uniform `log_fs: [-3, 0]`
  (update the `SingleLensPrior` box), with base_mag still from the catalogue.
- The realistic fs prior then enters as an importance weight: extend
  `posterior.physical_weights(cfg, samples, base_mag=None)` with
  p_cat(log fs | base_mag) / p_train, the same mechanism as the existing
  class-weight reweighting.
- Inference passes base_mag when the input has magnitudes (table mag, OGLE
  I0), else uses the marginal.
- Detector datasets use `fs_source="catalog"`.

**Validation.**

- Rebuild the patch table in F814W (≈ I) with a ground-seeing radius (~1″).
- Compare its fs quantiles with real OGLE-IV EWS blending fits: the `fbl`
  column of `https://www.astrouw.edu.pl/ogle/ogle4/ews/<year>/lenses.par`,
  2011–2019, events with Amax > 1.5.
- Output `reports/figures/blending.png` plus a REPORT section showing the
  HST/Roman fs distribution, the OGLE comparison, and fs against base_mag.

**Tests.** fs ∈ (0, 1]; isolated stars have fs = 1; completeness weights are
finite; base-mag distributions are identical for lens and non-lens draws (KS
p > 0.01 on 5k draws); importance weights normalise.

**Done when:** `romanlens blending` prints the fs quantiles, the F814W/1″
median matches the OGLE `fbl` median to within a factor of ~1.5, and the
dataset meta shows fs matching the catalogue and base_mag equal across
classes. Re-run OGLE-2011-BLG-0462 and report whether the base_mag-conditioned
fs prior moves tE·fs or tE.

**Limitations to state.** The HST field is not the GBTDS field; F146 is
approximated from two HST filters.

## 3. Cross-light-curve checks

One real event can appear in several neighbouring stars' light curves (the
lensed source's light spills into neighbours' apertures), and a nearby lens
with high proper motion can lens a sequence of stars along a line. v1
processes each light curve alone.

New `src/romanlens/crossmatch.py`, wired into `infer.py`.

- `read_lightcurves` keeps optional ra/dec columns per star.
- **Neighbour contamination:** flagged windows on stars within
  `crossmatch.radius_arcsec` (default 3× the blend radius) whose posterior t0
  agree within max(1 d, 2·t_eff) form one `event_group`. The highest-amplitude
  member is `primary`, the others `neighbour_echo`.
- **Repeats along a line:** across seasons, ≥ 3 grouped events whose (t, ra,
  dec) fit constant-velocity motion (|μ| ≤ `crossmatch.max_pm_arcsec_yr`,
  default 5″/yr, which covers the nearby-lens class) get
  `repeat_line_candidate` plus the fitted μ.
- **Tests on synthetic positions:** echoes grouped, unrelated events not
  grouped, collinear repeats detected, random ones rejected.

## 4. Carried over from v1 (unchanged priority)

- Multi-season input: one season constrains tE·fs, not tE, for blended
  high-magnification events, so black-hole masses need several seasons.
- Paired Earth–Roman input for the nearby-lens class (satellite parallax).
- Gaia DR4 backgrounds for long events; adversarial simulated-vs-real check on
  the first Roman season.
- Recalibrate the Roman noise model for the 66.9 s exposure (v1.1 keeps the
  v1.0 photon-count calibration; see `roman.noise.calib_exposure_s`).

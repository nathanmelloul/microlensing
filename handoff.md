# Microlensing black-hole detector: implementation handoff

Dec 12, 2026 · @dining

## Goal and scope

Build a Python pipeline that injects simulated microlensing events into real survey light curves, then trains a model that detects lensing and estimates tE, u₀ and πE with uncertainty. Black-hole candidates are flagged from those parameter estimates, not from a black-hole class label.

The project is an undergraduate research and resume project. It should read as rigorous science: honest baselines, calibrated uncertainty, and stated limits.

**Stages**

- **Weekend MVP (by Sunday 2026-12-13):** single-lens injection with parallax, TESS backgrounds, OGLE impostors, a 1D CNN classifier, and a check on the real event OGLE-2011-BLG-0462.
- **Next:** a normalizing-flow posterior head via `sbi`, a transformer encoder, and Gaia DR4 backgrounds for long events.
- **Later:** Stage 2 astrometric mass measurement, then injection into real Roman bulge data after its first season (from Feb 2027).

**Success criteria**

- Injected parameters are recovered by an ordinary MulensModel fit (proves the injection is correct).
- False positives are reported per million real control light curves, at natural event rates.
- Posterior intervals are calibrated: 90% intervals contain the true value about 90% of the time.
- The model beats a χ² fit baseline and a random-forest feature baseline on the same test sets.

## System overview

&#91;embedded content: pipeline · data sources to black-hole score\]

Real light curves supply noise and impostors, MulensModel supplies the events, and the classifier gates which curves get a posterior and a black-hole score.

## Design decisions and rationale

Every choice below trades realism, cost and honesty of evaluation. The rejected options are listed so the implementer does not drift back to them.

| Decision | Chosen | Rejected | Why |
| --- | --- | --- | --- |
| Detection signal | Photometric light curves (brightness over time) | Image-distortion models; radiation-emission models | Black-hole Einstein radii are 1–3 mas, far below JWST or Roman resolution, so no image looks distorted. A 10-Earth-mass black hole has a Hawking temperature near 2 mK, colder than the CMB, so it emits nothing detectable. |
| Training data | MulensModel events injected into real light curves, plus RMDC26 for Roman cadence, positions and noise | RMDC26 alone; real data with catalog labels | RMDC26 has no event-free curves or impostors and has idealized noise. Real catalogs cannot label lens type, and black holes are about 1% of events. |
| Labels | Physical parameters (tE, u₀, πE, ρ); black-hole status derived from the posterior | A “black hole” class label | No real event has a trustworthy black-hole label. Parameters are known exactly for every injected event, so there is no label to get wrong. |
| Event generator | MulensModel; optional thin vectorized single-lens generator for speed | A full custom lensing library | A rewrite gives identical magnifications and only adds bugs. Binary lenses are very hard to reimplement. Vectorizing only the single-lens case buys speed for on-the-fly training. |
| Injection method | Add flux with a blend fraction, then inflate noise | Multiplying magnitudes; ignoring blending | Real photometry measures source plus blended light. Multiplying magnitudes, or adding signal without extra photon noise, makes peaks unrealistically clean, and the model learns that artifact. |
| Negatives | Untouched copies of the same backgrounds, plus curated impostors (flares, dwarf novae, eclipsing binaries, glitches) | Only flat curves | With flat negatives only, the model learns that any bump is lensing and flags every flare. |
| Class balance | Train roughly balanced; correct the odds and evaluate at natural rates | Training at natural rates | At about 10⁻⁵ events per star per year, a natural-rate model learns to always answer no. |
| Encoder | 1D CNN baseline, then a transformer over (time, flux, error, filter) points | A fixed time grid only | Roman's secondary filters are sampled about every 12 hours versus 12 minutes in the main filter. Point tokens with time embeddings handle uneven, multi-filter sampling. |
| Input scales | Raw short windows plus a daily-binned full-baseline view | One input length | Events span 2–7 points (nearby lens) to tens of thousands (black holes). Binning 119 points a day cuts length about 119× and noise about 11×. |
| Parameter estimation | Normalizing-flow posterior via `sbi` (neural posterior estimation) | Mean-squared-error regression; Gaussian head; per-event MCMC | Regression averages the ±u₀ degeneracy into a wrong value. A diagonal Gaussian ignores the tE–πE correlation the black-hole cut needs. MCMC takes minutes per event and assumes Gaussian noise. |
| Gating | Separate classifier before the posterior head | `sbi` alone | `sbi` always returns some tE, even for a flare. The classifier decides whether a posterior is meaningful. |
| Splits | By star ID, and by sky region for real data | Random rows or examples | The same star in train and test lets the model memorize its baseline. |
| Window placement | Event position randomized inside each window | Event centered | A centered peak teaches “bump in the middle” instead of lensing. |
| Mass measurement | Stage 2 astrometric microlensing for θE, combined with πE | Finite-source effects for black holes | Black-hole Einstein radii dwarf the source star, so the peak shows no finite-source rounding. The position shift (up to about 0.35 θE) is measurable instead. |
| Hardware | CPU locally; free Colab or Kaggle NVIDIA GPUs for transformer and `sbi` training | ROCm on the local RX 5700 XT | gfx1010 is not on ROCm's supported list, and unofficial builds lack flash attention. |

## Data sources

No single dataset matches Roman, so each source has one job. TESS is the main real background for this weekend; Gaia DR4 follows for long events.

| Dataset | Role | Cadence | Access | Notes |
| --- | --- | --- | --- | --- |
| [RMDC26 ML tier](https://huggingface.co/datasets/RGES-PIT/MachineLearning) | Roman conditions: timestamps, Roman X/Y/Z positions, noise model; planet and binary-source classes | \~12 min, six 72-day seasons | Hugging Face Parquet; stream a subset | About 373k simulated events; every curve contains an event; observation table about 160 GB. Columns include flux, flux error, true flux and a saturation flag. |
| [TESS full-frame images](https://heasarc.gsfc.nasa.gov/docs/tess/data-products.html) | Main real background; real flare impostors | 200 s (Cycle 5 onward) | MAST; `lightkurve`; ready-made light curves for stars brighter than Tmag 13.5 | Red band (600–1000 nm), 21″ pixels, mostly bright stars. Subsample to Roman's \~12-minute spacing. |
| [Gaia DR4](https://www.cosmos.esa.int/web/gaia/data-release-4) epoch photometry | Real background for long events | Irregular, typically weeks apart | Gaia archive; query a bulge subset | Released 2026-12-02. G, BP and RP time series over 66 months (2014–2020). Remove known microlensing events first. |
| OGLE Collection of Variable Stars | Hard negatives (impostors) | Ground, I and V bands | [OGLE archive](https://ogle.astrouw.edu.pl) downloads | 1.33 million eclipsing and ellipsoidal binaries; 18,443 spotted, flaring stars; RR Lyrae, Miras, dwarf novae. Fit smooth templates and re-render at Roman cadence. |
| OGLE and KMTNet published events | Real-event test set | Ground | Event pages and papers | Includes OGLE-2011-BLG-0462 (tE about 270 days, lens mass 7.1 ± 1.3 solar masses). |
| Kepler K2 Campaign 9 | Realism check on crowded bulge fields | 30 min, about 3.7 deg² | Raw pixel data | Later. Needs light-curve extraction and removal of its known events. |
| Roman Galactic Bulge Time Domain Survey | Final background | \~12 min | MAST and Roman Research Nexus; no exclusive-access period | First high-cadence season 2027-02-13 to 2027-04-25. |

**Not used now:** KMTNet and MOA publish only event light curves, not random stars. Rubin data previews are proprietary, and alert light curves are sampled every few days.

**Check early:** the RMDC26 challenge asked teams to classify all targets, so its Beginner or Experienced files may contain non-event targets. Inspect their labels before building negatives by hand.

## Event classes and parameter priors

Each training class is a recipe of MulensModel building blocks plus sampling ranges. Ranges below are starting values: sample broadly (log-uniform for scale parameters), then reweight to physical rates at evaluation.

| Class | MulensModel blocks | `t_E` | `u_0` | πE magnitude | `rho` | Viewpoints |
| --- | --- | --- | --- | --- | --- | --- |
| Ordinary star lens | Point lens + annual parallax | 5–100 d | ±1.5 | 0.05–1 | none | Earth, Roman |
| Stellar-mass black hole | Point lens + annual + satellite parallax | 100–1,000 d | ±1.5 | 0–0.1 | none | Earth, Roman |
| Nearby planetary-mass dark lens | Point lens + satellite parallax | 5–60 min (0.0035–0.042 d) | ±1.5 | 1,000–10,000 | none (point source) | Earth, Roman |
| Free-floating planet (impostor for the nearby class) | Finite source + limb darkening | 1–48 h | ±1.5 | 5–200 | 0.1–3 | Earth, Roman |
| Xallarap impostor | Point lens + xallarap | 100–1,000 d | ±1.5 | 0–0.1 | none | Roman |
| Bound planet; binary source | Taken from RMDC26 as-is | — | — | — | — | Roman |

**Shared draws for every injected class**

- `t_0`: uniform inside an observed season, so the peak is sampled.
- `u_0`: keep the sign; ±u₀ matters once parallax is on.
- `pi_E_N`, `pi_E_E`: magnitude from the table, direction uniform in angle.
- `t_0_par`: set equal to `t_0`.
- Blend fraction f\_s / (f\_s + f\_b): log-uniform 0.05–1, drawn separately per filter.
- Xallarap orbit (`xi_period`, `xi_semimajor_axis`, `xi_inclination`, `xi_eccentricity`, and related terms): no ranges have been settled. Start broad, e.g. periods of 50–500 days, and tune after looking at injected curves.

**Non-lensing classes** (labeled “not lensing”): untouched background copies, OGLE variables re-rendered at Roman cadence, TESS flare stars, and synthetic single-point glitches.

**Expected event lengths on Roman's \~12-minute cadence** (bright source, u₀ near 0): the nearby lens gives about 2–3 strongly magnified points; an Earth-mass free-floating planet about 20; ordinary stars thousands; black holes span several 72-day seasons. These are estimates from tE × cadence, not measured values.

## Injection pipeline spec

One injection changes one star's light curve. MulensModel returns a magnification array A(t) at that star's own timestamps; `inject()` turns it into a new flux curve. The ML model never calls MulensModel.

1. **Load backgrounds.** Per star: times, flux, flux error, filter, star ID, sky coordinates. Drop bad-quality points and remove known real events by cross-match. Convert all times to BJD\_TDB.
2. **Make non-Roman data Roman-like.** Subsample to the point nearest each \~12-minute step. TESS sectors are about 27 days, so use TESS for short classes only. Degrade signal-to-noise toward values drawn from RMDC26 by adding Gaussian noise (noise can be added, never removed).
3. **Build Roman's noise model and positions from RMDC26.** Fit the scatter of (flux − true flux) against brightness. Take Roman's X/Y/Z per epoch and interpolate it to any background's timestamps.
4. **Sample event parameters** for the chosen class (Event classes section). Save every value as the label.
5. **Compute magnification** at the star's timestamps, per filter, with Roman positions for the satellite view.
6. **Inject** by adding flux and inflating noise (code below).
7. **Keep controls**: untouched copies of backgrounds, plus impostors, labeled “not lensing.”
8. **Save as a new table.** Never overwrite the original background; it is the control, and it lets the dataset be regenerated from a seed.

```python
import numpy as np
import MulensModel as mm

def build_model(params, coords):
    model = mm.Model(params, coords=coords)
    if 'rho' in params:                      # finite source: slower method near the peak
        t_star = params['rho'] * params['t_E']
        model.set_magnification_methods(
            [params['t_0'] - 5 * t_star, 'finite_source_uniform_Gould94', params['t_0'] + 5 * t_star])
    return model

def magnification(model, t, sat_at=None, n_sub=1, t_exp=67 / 86400):
    """A at mid-exposure (n_sub=1) or averaged over n_sub steps of one exposure."""
    offs = ((np.arange(n_sub) + 0.5) / n_sub - 0.5) * t_exp
    tt = (t[:, None] + offs[None, :]).ravel()
    A = model.get_magnification(tt, satellite_skycoord=sat_at(tt) if sat_at else None)
    A = A.reshape(len(t), n_sub).mean(axis=1)
    assert np.all(np.isfinite(A)) and np.all(A >= 1 - 1e-9)
    return A

def inject(F_obs, sigma_obs, A, blend_frac, rng):
    F_base = np.median(F_obs)
    f_s = blend_frac * F_base
    F_sig = F_obs + f_s * (A - 1.0)                       # add flux, never multiply
    sigma_new = sigma_obs * np.sqrt(1.0 + f_s * (A - 1.0) / F_base)  # photon-noise regime
    extra = np.sqrt(np.clip(sigma_new**2 - sigma_obs**2, 0.0, None))
    return F_sig + rng.normal(0.0, extra), sigma_new
```

**Gotchas**

- **Time systems must match.** If data is BJD − 2460000 and `t_0` is full BJD, A is 1 everywhere and nothing errors. Assert that `t_0` lies inside the data's time range.
- **Filters have different timestamps.** Call `magnification` once per filter, with the same event parameters and that filter's own blend fraction.
- **Exposure averaging** matters only for the nearby class (tE of minutes against 67-second exposures). Use `n_sub=5` there; the midpoint is fine for events longer than a few hours.
- **Finite-source events** need `set_magnification_methods`; otherwise MulensModel appears to fall back to point-source math and ignore `rho`.
- **Masks first.** Choose dropped or saturated points before injecting, then apply the same mask to every array.
- **Extreme parallax.** πE of 1,000–10,000 is far outside normal use. Plot a few trajectories and confirm the Earth and Roman curves separate as expected.
- **Clip the noise term.** Rounding can make `sigma_new**2 - sigma_obs**2` slightly negative; unclipped, `sqrt` returns NaN.

## Dataset packaging

Store light curves in long format (one row per star, time and filter) as Parquet, with star-level and label data in separate tables keyed by ID.

| Table | Columns |
| --- | --- |
| `observations` | `example_id`, `star_id`, `time_bjd_tdb`, `filter`, `flux`, `flux_err`, `saturated`, `masked` |
| `stars` | `star_id`, `ra`, `dec`, `source_dataset`, `sky_region`, `split` |
| `labels` | `example_id`, `star_id`, `class`, `t_0`, `u_0`, `t_E`, `pi_E_N`, `pi_E_E`, `rho`, `blend_frac` (per filter), `detectability`, `seed` |

**Detectability.** Store a signal score per injected event, such as the number of points more than 3σ above baseline, or the χ² gain of the true model over a flat line. Drop or down-weight undetectable events in training; forcing the model to find invisible events teaches it to hallucinate. Keep the score for efficiency plots.

**Model inputs.** Each stored curve becomes one or more inputs:

- **Short view:** raw points in a window of a few days (about 360 points at 12-minute cadence). Used for the nearby-lens and free-floating-planet classes.
- **Long view:** daily-binned points over the full baseline. Used for ordinary stars and black holes.
- **Normalization:** flux as F / F\_base − 1, errors scaled the same way, times relative to the window start, a filter ID per point.
- **Event position:** randomized within each window, never centered.
- **Fixed length:** pad to a set length with a mask; `sbi` expects same-length inputs.

**Splits.** Assign train, validation and test (70 / 15 / 15) by `star_id`, and by `sky_region` for real data. An injected copy and its untouched control must land in the same split. Fix all random seeds so any dataset version can be regenerated exactly.

## Model architecture

One shared encoder turns a light curve into an embedding; a classifier head and a flow posterior head sit on top. Sizes below are starting points to tune, not requirements.

**Encoder v0: 1D CNN (weekend).** Input is the windowed or binned flux with a mask channel and one channel per filter. Use a few residual convolution blocks, then global average and max pooling. It is fast on CPU and gives the baseline every later model must beat.

**Encoder v1: transformer.** Each observation is a token built from normalized flux, normalized error and a filter embedding, plus a continuous sinusoidal embedding of its time. A learned summary token feeds the heads. Start with 4 layers, width 128 and 4 heads. Attention runs within one light curve, never across stars. Use an efficient-attention variant only if the long view's length forces it; flash attention is unavailable on the local AMD GPU.

**Classifier head.** Softmax over lens setups: not lensing, single lens, binary lens, binary source. Single-lens sub-types (ordinary star, black-hole candidate, free-floating planet, nearby-lens candidate) come from the posterior, not from classifier labels.

**Posterior head.** A normalizing flow (masked autoregressive or neural spline) over θ = (log tE, u₀, πE,N, πE,E), plus log ρ for finite-source classes. Build it with `sbi`'s neural posterior estimation, passing the encoder as the embedding network. Train it only on single-lens injections, and run it only on curves the classifier passes. A Gaussian head (mean plus variance) is an acceptable interim version.

**Derived outputs.** Draw about 1,000 posterior samples per candidate and count:

- **Black-hole probability:** fraction of samples with tE > 120 d and πE < 0.08.
- **Nearby-lens probability:** fraction with πE in the thousands and tE under about an hour.

**Known gap.** The strongest signature of the nearby class is that Earth and Roman see different events. A single-curve encoder cannot see that. A later version needs paired inputs (a Roman curve and a ground curve for the same star) through two encoder towers.

## Training procedure

Train in two stages: the classifier first, then the posterior head on the same encoder. Every curve in the training split is used, as a separate example in shuffled mini-batches.

1. **Balance the mix.** Start at about 50% lensing (spread across classes) and 50% not lensing (half untouched controls, half impostors). Oversample hard impostors rather than flat stars.
2. **Batch.** Mini-batches of about 64 shuffled curves, AdamW, early stopping on validation loss. Many passes over the data.
3. **Classifier loss.** Cross-entropy, class-weighted if the mix drifts from balanced.
4. **Posterior loss.** Negative log-probability of the true parameters under the flow, −log q(θ | x). Mask it to zero for non-lensing examples; their parameters do not exist.
5. **Encoder sharing.** Either freeze the trained classifier encoder and train the flow on its embeddings, or fine-tune both together. Freezing first is simpler and safer.
6. **On-the-fly injection (optional).** Inject a fresh event into each background every epoch. This gives effectively unlimited data and makes memorizing much harder. A vectorized single-lens generator makes this fast enough.

**Correct for real rarity at deployment.** The model's odds reflect the training mix, not the sky. Rescale them with the real prior π\_real (about 10⁻⁵ events per star per year in the bulge) and the training prior π\_train:

```latex
\text{odds}_{\text{real}} = \text{odds}_{\text{model}} \times \frac{\pi_{\text{real}} / (1 - \pi_{\text{real}})}{\pi_{\text{train}} / (1 - \pi_{\text{train}})}
```

The training set's event rate is chosen by hand, so never estimate real event rates from it. Rates come from injection-recovery on real data.

## Evaluation and validation

The evaluation is the research contribution; reviewers judge it before the architecture. Run the injection check before any training.

**1. Injection-recovery (before training).** Fit a few hundred injected curves with MulensModel and a standard optimizer. If the fit cannot recover the injected parameters, the injection is broken and the network would learn the bug. Also eyeball random samples and check the final distributions of tE, u₀ and detectability.

**2. Three held-out test sets, reported separately.**

| Test set | What it measures |
| --- | --- |
| RMDC26-condition injections | Performance on Roman-like cadence and simulated noise |
| TESS injections and controls | Performance on real sensor noise; the drop from the first row estimates the simulation-to-reality gap |
| OGLE and TESS impostors | False alarms on things that mimic lensing |

**3. Metrics.**

- Detection efficiency as a function of tE, u₀ and detectability.
- False positives per million control light curves, at natural rates (not accuracy on a balanced set).
- Posterior calibration: coverage of 50%, 90% and 95% intervals, or simulation-based calibration.
- Black-hole flag precision and recall on injected black-hole and xallarap events.

**4. Baselines.** A point-lens χ² fit with a Δχ² detection threshold, and a random forest on hand-built light-curve features. Without these, a model's score has no reference point.

**5. Adversarial validation.** Train a quick classifier to tell simulated event-free curves from real ones. If it succeeds easily, the simulations miss something, and its strongest features say what.

**6. Real events.** Run the trained model on published OGLE and KMTNet events, starting with OGLE-2011-BLG-0462. Its posterior should land on a long tE and a small πE.

## Environment and hardware constraints

The owner's local GPU is an AMD Radeon RX 5700 XT (RDNA1, gfx1010). gfx1010 is not on ROCm's supported GPU list; unofficial PyTorch builds exist but cannot use flash or memory-efficient attention. Do not spend time on a ROCm build.

| Work | Where |
| --- | --- |
| Data download, injection, dataset building | Local CPU |
| CNN classifier, baselines, injection-recovery fits | Local CPU |
| Transformer and `sbi` flow training | Free Colab or Kaggle NVIDIA GPU |

Keep all code device-agnostic (`torch.device` chosen at runtime) so the same scripts run on both.

**Libraries.** Python 3.11+, `numpy`, `pandas`, `pyarrow`, `astropy`, `astroquery`, `lightkurve`, `MulensModel` (3.x; latest seen 3.11.0), `torch`, `sbi`, optionally `zuko` for hand-built flows, `scikit-learn` and `lightgbm` for baselines, `huggingface_hub` for RMDC26, `matplotlib`. Pin versions in a lock file; `sbi` has renamed classes between releases (older versions call `NPE` `SNPE`).

## Repo layout and build order

Build the data path and its tests before any model. The first eight tasks are the weekend MVP.

```text
microlens-bh/
  configs/                 # class priors, splits, training settings (YAML)
  data/raw/  data/processed/
  src/mlbh/
    io/        rmdc26.py  tess.py  ogle.py  gaia.py
    roman.py               # epochs, X/Y/Z positions, noise model
    priors.py              # per-class parameter sampling
    inject.py              # build_model, magnification, inject
    impostors.py           # template re-rendering, glitches
    dataset.py             # windows, binning, padding, star-ID splits
    models/    cnn.py  transformer.py  heads.py
    train_classifier.py  train_posterior.py
    eval/      recovery.py  metrics.py  calibration.py  baselines.py
  tests/       test_inject.py  test_dataset.py
  notebooks/
```

- [ ] (MVP) `roman.py`: load RMDC26 epochs and Roman positions; fit the noise model from flux versus true flux
- [ ] (MVP) `io/tess.py`: load TESS light curves; subsample to \~12-minute spacing
- [ ] (MVP) `priors.py` and `inject.py`, with tests for time alignment, A ≥ 1, NaN-free noise and finite-source methods
- [ ] (MVP) Injection-recovery check with MulensModel fits
- [ ] (MVP) `io/ogle.py` and `impostors.py`: OGLE variables re-rendered at Roman cadence
- [ ] (MVP) `dataset.py`: windows, binning, star-ID splits, Parquet output
- [ ] (MVP) CNN classifier, with false positives per million and efficiency plots
- [ ] (MVP) Run on OGLE-2011-BLG-0462
- [ ] Posterior head (Gaussian first, then `sbi` flow) with calibration checks
- [ ] χ² fit and random-forest baselines
- [ ] Transformer encoder (cloud GPU)
- [ ] `io/gaia.py`: Gaia DR4 backgrounds for long events
- [ ] Adversarial validation (simulated versus real)
- [ ] Paired Earth–Roman input for the nearby class
- [ ] Stage 2: astrometric θE and mass for black-hole candidates
- [ ] Injection into real Roman data after the first bulge season (from 2027-04-25)

## Known limitations and open questions

The pipeline can flag a nearby, very-large-πE dark lens, but it cannot prove that lens is a black hole. State that plainly in any write-up.

**Limitations**

- **Light curves measure mass, not darkness.** A 10-Earth-mass black hole and a rogue planet of the same mass and distance produce identical light curves. Telling them apart needs deep infrared follow-up showing no emission.
- **Mass for the nearby class is weakly constrained.** πE comes from Earth versus Roman, but θE does not: the source is far too small for finite-source effects, and the position shift would be about 0.5 mas lasting minutes.
- **Rarity.** A rough estimate gives about 0.1 nearby-lens events per 72-day season, and only if such an object sits in front of Roman's roughly 2 deg² field. Treat expected yield as very low.
- **Simulation-to-reality gap.** TESS differs from Roman in band, pixel size and star brightness; RMDC26 noise is idealized. The gap is measured (Evaluation section), not assumed away.
- **No real Roman bulge data** until after the first high-cadence season (2027-02-13 to 2027-04-25).
- **Back-of-envelope physics.** The nearby-lens figures (tE of about 10–20 minutes, projected Einstein ring of about 29,000 km, πE around 5,000) are hand calculations, not published values. Recheck them before quoting.

**Open questions**

- Do the RMDC26 Beginner or Experienced files contain non-event targets?
- Does MulensModel behave correctly at πE of 1,000–10,000?
- What xallarap ranges make realistic black-hole impostors?
- How should paired Earth–Roman inputs be built when TESS supplies only one view?
- Which known Gaia microlensing events must be removed from Gaia DR4 backgrounds?

## Sources

**Pages opened in full**

- [RMDC26 machine-learning tier (Hugging Face)](https://huggingface.co/datasets/RGES-PIT/MachineLearning)
- [Roman Microlensing Data Challenge 2026](https://rges-pit.org/data-challenge/)
- [MulensModel repository](https://github.com/rpoleski/MulensModel)
- [MulensModel ModelParameters documentation](https://rpoleski.github.io/MulensModel/MulensModel.modelparameters.html)

**Consulted through search results** (verify details on the page before quoting)

- [MulensModel Model documentation](https://rpoleski.github.io/MulensModel/MulensModel.model.html)
- [Roman observations in the first two years of science operations](https://roman-docs.stsci.edu/roman-community-defined-surveys/roman-observations-in-the-first-two-years-of-science-operations)
- [Accessing Roman WFI data](https://roman-docs.stsci.edu/data-handbook-home/accessing-wfi-data)
- [Roman Core Community Surveys report](https://arxiv.org/html/2505.10574v2)
- [TESS data products](https://heasarc.gsfc.nasa.gov/docs/tess/data-products.html)
- [Gaia Data Release 4](https://www.cosmos.esa.int/web/gaia/data-release-4)
- [OGLE collection of eclipsing and ellipsoidal binaries](https://arxiv.org/pdf/2611.25024)
- [OGLE collection of rotating variables toward the bulge](https://arxiv.org/abs/2406.18728v1)
- [Kepler K2 Campaign 9 planet discovery paper](https://arxiv.org/pdf/2203.16959)
- [Sahu et al. 2022: an isolated stellar-mass black hole](https://arxiv.org/pdf/2201.13296)
- [Lam et al. 2020: PopSyCLE](https://arxiv.org/pdf/1912.04510)
- [Karolinski and Zhu 2020: black holes without detectable parallax](https://ar5iv.arxiv.org/html/2006.02441)
- [Johnson et al. 2020: Roman free-floating planet predictions and false positives](https://arxiv.org/pdf/2006.10760)
- [ROCm build scripts for RDNA1 GPUs](https://github.com/TheTrustedComputer/ROCm-RDNA1)

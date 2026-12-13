### Why did I do this?

As you may know, the Nancy Grace Roman telescope launched this August. For someone interested in microlensing, this is cause for huge celebration. Why?

Roman essentially captures the whole sky at once, with a field of view 100x bigger than JWST's. It stares at one field for weeks, making it excellent at tracking moving bodies, exoplanets, and potentially lenses.

Fast lensing events happen at the scale of days, sometimes hours. With it's 12-minute imaging gap, Roman is better suited to finding these events than any other telescope in history. High cadence is planned to begin on February 12, 2027. I want my model to be ready and trained on Roman data by then.

### Training data flow

- Load light curves.
- Pick one light curve.
- Inject event with MulensModel.
- Classify with 1D transformer, using all light curves.
- Estimate tE, u₀ and πE with Simulation Based Inference (sbi-package).
- Use this to recover mass and radius.
- Rinse and repeat.

### Visual models vs Light curve models

Don't get me wrong, visual models are extremely useful. They've been used to classify lensing events of massive black holes much faster than humans can. A recent paper published in 2026 achieved a 10 million times speedup over human classifiers [insert source]. In short, neural networks are the future of astronomical sensor technology.

However, when you're observing objects one-hundredth times the size of a sensor pixel, visual models become limited, and you have to get creative. 

### Terminology

We most commonly measure direction in the sky using degrees. 
1 degree = 60 arcminutes, 1 arcminute = 60 arcseconds, 1 arcsecond = 1000 milliarcseconds.
We measure distances in astronomical units, which is the distance from the sun to the earth.

What is Einstein radius? Imagine you and a planet sit an equal distance away from a black hole, lined up perfectly. Look forward, and the planet's image is warped into a ring that sits around the black hole. The angular radius of this ring is the Einstein radius.

### The resolution problem

The finest resolution that JWST's Near-Infrared camera (NIRCam) can achieve is 31 mas (milliarcseconds). Given a dark body of 5 earth masses, we get these measurements:
[credit: Claude]

| Lens distance | Einstein radius | Apparent speed  | Event timescale | Sky covered per year |
| ------------- | --------------- | --------------- | --------------- | -------------------- |
| 500 AU        | ~7 mas          | ~7 arcsec/day   | ~1.4 min        | ~37 arcsec²          |
| 5,000 AU      | ~2 mas          | ~0.7 arcsec/day | ~5 min          | ~1 arcsec²           |
| 0.5 ly        | ~0.9 mas        | ~0.1 arcsec/day | ~11 min         | ~0.07 arcsec²        |

Effectively, small objects that exhibit lensing are invisible to JWST. From a distance, their Einstein radius is far below what's needed to register on a single pixel.

[insert figure with square pixel and tiny dot, "this is what we're dealing with"]

The blur from telescope optics often covers at least 2 pixels, and ideal lensing candidates must be larger than this size. At less than 1/5 pixel across, a lens sitting 500 AU away will not be detected. So what do we do now? To solve these issues, we use something called the Light Curve model. What is a light curve?

### Light curves

A light curve is the brightness of a patch of sky, measured over time through one filter. Rather than a large 2D image, each curve's information is stored in an SQL table using: 
- sky coordinates
- brightness
- exact time measured

To get the actual curves, plot brightness over time. 

[insert photo of light curve]

A downside to light curve data is how drastically the formats can vary between surveys and telescopes, which becomes a huge issue in this project.

Some use magnitude for brightness, others use flux, and others use difference flux. They usually have different time scales and offsets, which must be accounted for. They all use different methods to correct their data and reduce error. Therefore, errors must be normalized between surveys before the data can be used together.

### Data from multiple telescopes

Each telescope is built for its own, unique purpose. Apart from rare exceptions, no two telescopes will share the same combination of sensors, filters, spectra, and processing. The rate at which they capture data also varies dramatically; Roman captures wide-filter images every 12.1 minutes, while other telescopes like Rubin's LSST take nearly three days.

Telescopes have filters for isolating specific wavelengths of interest. For example, JWST's Infrared NIRCam has 29 different bandpass filters, broken up into wide primary and narrow secondary for specific compound detection [insert citation]. It uses #F164N for Iron(II), and #F300M for water-ice. The newest telescope, Roman, has a wide-filter #F146, z-filter #F087, and k-filter #F213. 

Interestingly, Roman switches between high-cadence and low-cadence seasons. [explain what this means, insert link to learn more]

How can we guarantee the model's accuracy across different sensors, if data and spectra can be drastically different? My first instinct was to normalize data from the Roman telescope, and train on this. Once trained, any set of normalized data would work. I realized this would fail if we analyzed data from a new telescope.

The consensus among researchers today say it's not worth the effort, and that full retrains are necessary. A group in 2026 fell into the same multi-telescope trap: [single-survey models generally need a full retrain before they work on another telescope's data]

### Hypothetical training on multiple telescopes

The smartest way is to create your own baseline format, and normalize data from multiple telescopes into one training set. By doing this, the model learns to detect lensing events under:
- Different noise profile from each telescope
- Different time intervals
- Different effective resolution

### Simulated vs real data

The RMDC26 dataset is very nice. Every light curve contains an event, which are classified into three categories: single lenses, star-plus-planet lenses, and possibly-binary sources [insert source].

The downside of RMDC26 is that the dataset is simulated. With no events happening, the backdrop is just flat stars. If we were to test an RMDC26-trained model on real astronomical data, it would raise many false alarms. This is because RMDC26 data lacks any control group, since every light curve contains an event. Additionally, real data has stellar flares, dwarf-nova outbursts, eclipsing binaries, slow variables and single-point detector glitches [insert source].

[i decided the better approach was] The solution is to use real astronomical data and inject our own microlensing events, which is easier said than done. 


### What dataset should we use?

[more explanation needed]

### But isn't real data noisy?

I thought this would be quite a big problem. Real astronomical data contains microlensing events that no human has ever classified. It would slip through our training data, and become a false positive for the model, since we tell it "nothing is there".

Then, I learned how easily neural networks shrug off noise. The chance of lensing events are one in one hundred thousand, per star, per year in the bulge, according to a Roman survey [insert source]. In comparison with stellar flares and other previously-named conditions, along with simple noise introduced by measurements, a 0.001% error rate is negligible.

So we're back in business, and can train with real sensor data. Now we need to worry about event injection, which is actually training our models.

### Injecting fake events

Since microlensing events are exceedingly rare (1/100,000), finding enough to train on is simply not feasible. Most examples we have are from human classifiers split across many surveys [insert source] which, given each survey's data normalization gap, won't work for our model.

For the sake of simplicity, we're using the MulensModel library for python. It handles a lot of physics calculations, here's what the pipeline looks like:

1. Collect background light curves
2. Build telescope observer position (JWST) from dataset, turning it into a format that MulensModel accepts.
3. Sample event parameters we want (planet crossing, black hole crossing, star crossing)
4. MulensModel turns these into a physics calculation
5. It solves for magnification at each timestep, A(t), and returns an array of values

Now we have a function for the magnification multiplier. We need to carefully apply this to our data. Here is the process:

```python
def inject(t, F_obs, sigma_obs, params, blend_frac, rng):
    A = mm.Model(params).get_magnification(t) # MulensModel's job ends here
    f_s = blend_frac * np.median(F_obs)
    F_sig = F_obs + f_s * (A - 1)
    sigma_new = sigma_obs * np.sqrt(F_sig / F_obs)
    F_inj = F_sig + rng.normal(0, np.sqrt(sigma_new**2 - sigma_obs**2))
    return F_inj, sigma_new # this is what gets saved and fed to the model
```

| Array        | Name                                                                |
| ------------ | ------------------------------------------------------------------- |
| `t`          | Observation times                                                   |
| `F_obs`      | Brightness (flux) of a patch of sky                                 |
| `sigma_obs`  | Uncertainty (error bar) of each F_obs value                         |
| `params`     | Settings for the fake event. [longer explanation]                   |
| `blend_frac` | Light emitted by star vs. light emitted by surrounding patch of sky |
| `rng`        | Used to create random noise                                         |
| `A`          | Magnification at each time                                          |

Calling np.median(F_obs) gets the average brightness of this patch of sky. The blend_frac procedure ensures that we only magnify the flux contribution of a single star, not the entire patch.

### Customizing events

MulensModel has multiple parameters per event. I'm using the default presets, but plan to make my own events in the future. [source: Claude]

|Parameter|Meaning|Units|How we use it|
|---|---|---|---|
|`t_0`|The moment the source passes closest to the lens's center of mass: the peak|Days (BJD)|Uniform inside an observed season|
|`u_0`|That closest distance: small means a tall, sharp peak, large means a low, broad bump|Einstein radii|±0–1.5; the sign matters once parallax is on|
|`t_E`|The Einstein timescale: how long it takes to cross one Einstein radius, so the event's width|Days|Per class: 15 min = 0.0104 d, up to 1,000 d for black holes|
|`pi_E_N`, `pi_E_E`|North and east components of the microlensing parallax vector. Its size says how much the observer's own motion distorts the event, and its direction is the direction of the lens's motion relative to the source|Dimensionless|Black hole 0–0.1; nearby lens 1,000–10,000|
|`t_0_par`|Reference time for the parallax calculation: fixed, not fitted, and defaulting to t_0|Days|Leave it at t_0|
|`rho`|The source star's radius as a fraction of the Einstein radius, which rounds off the peak|Einstein radii|Free-floating-planet impostor class only (0.1–3)|
Some parameters are shared by all events:

|Argument|Where|Meaning|
|---|---|---|
|`coords`|`mm.Model(params, coords=...)`|The event's sky position (RA, Dec). Required for parallax, because how Earth's motion projects onto the event depends on where it is in the sky|
|`[t_start, method, t_stop]`|`set_magnification_methods(...)`|The window where the slower finite-source calculation runs, e.g. t_0 ± 5·ρ·tE. Needed only when `rho` is set|
|`time`|`get_magnification(time, ...)`|The star's own timestamps, in the same time system as `t_0`|
|`satellite_skycoord`|`get_magnification(..., satellite_skycoord=...)`|Roman's position at each timestamp. Leave it out for Earth's view|

### Why do we use sbi-library?

We use Simulation Based Inference for the same reason we use MulensModel. It takes care of the heavy gravitational math that lensing depends on, but in reverse.

When injecting events, we give parameters to MulensModel, who's calculations change the intensity of the light curve. SBI's job is to work backwards. Given a certain light curve result, can we perform calculations on it to estimate the original conditions?

The benefit of SBI over a traditional transformer is how quickly it estimates parameters. It goes through a similar training phase as the transformer, but is orders of magnitude faster [insert source]. Many data science and simulation projects use it for this reason [insert source].

| Head                                       | Uncertainty? | Handles two equally good solutions (±u₀)? | Handles correlated parameters (tE ↔ u₀ ↔ blending)? |
| ------------------------------------------ | ------------ | ----------------------------------------- | --------------------------------------------------- |
| Plain regression <br>(mean squared error)  | No           | Averages them into a wrong answer (No)    | No                                                  |
| Gaussian head (predicts mean + variance)   | Yes          | No                                        | Only with a full covariance matrix (No)             |
| Mixture of Gaussians                       | Yes          | A few modes                               | Partly                                              |
| Normalizing flow <br>(what `sbi` provides) | Yes          | Yes                                       | Yes                                                 |
[source: Claude]
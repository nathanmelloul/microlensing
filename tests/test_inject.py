import numpy as np
import pytest
import MulensModel as mm

from romanlens import ephemeris
from romanlens.config import load_config
from romanlens.inject import (add_signal, build_model, check_time_alignment, detectability,
                              magnification, pspl_magnification)
from romanlens.roman import RomanSurvey

CFG = load_config()
SURVEY = RomanSurvey(CFG["roman"], 32)
T = SURVEY.grid(0)


@pytest.fixture(autouse=True)
def _fast():
    ephemeris.install_fast_ephemeris(T[0] - 400, T[-1] + 400)
    yield
    ephemeris.clear_mulens_caches()


def test_fast_ephemeris_matches_astropy():
    p = {"t_0": T[3000], "u_0": 0.05, "t_E": 40.0, "pi_E_N": 0.4, "pi_E_E": -0.3}
    fast = mm.Model(p, coords=SURVEY.coords).get_magnification(T)
    with ephemeris.exact_ephemeris():
        exact = mm.Model(p, coords=SURVEY.coords).get_magnification(T)
    assert np.max(np.abs(fast / exact - 1)) < 1e-9


def test_mulens_cache_is_cleared():
    for k in range(3):
        magnification(build_model({"t_0": T[100 * k + 50], "u_0": 0.2, "t_E": 10.0, "pi_E_N": 0.1,
                                   "pi_E_E": 0.1, "rho": 1e-3}, SURVEY.coords), T)
    assert len(mm.trajectory.Trajectory._get_delta_annual_results) == 0


def test_time_alignment_guard():
    with pytest.raises(ValueError):
        check_time_alignment({"t_0": T[100] - 2450000.0}, T, 50.0)
    check_time_alignment({"t_0": T[100]}, T, 50.0)


@pytest.mark.parametrize("params", [
    {"t_0": None, "u_0": 0.01, "t_E": 20.0, "pi_E_N": 0.2, "pi_E_E": 0.0, "rho": 0.003},   # stellar
    {"t_0": None, "u_0": -0.3, "t_E": 400.0, "pi_E_N": 0.02, "pi_E_E": 0.03, "rho": 1e-4},  # black hole
    {"t_0": None, "u_0": 0.2, "t_E": 0.5, "pi_E_N": 20.0, "pi_E_E": -5.0, "rho": 1.5},      # FFP, big source
    {"t_0": None, "u_0": 0.05, "t_E": 0.01, "pi_E_N": 3000.0, "pi_E_E": 500.0, "rho": 1e-4},  # nearby
])
def test_magnification_finite_and_at_least_one(params):
    p = dict(params, t_0=T[4000])
    A = magnification(build_model(p, SURVEY.coords), T, n_sub=5 if p["t_E"] < 0.05 else 1,
                      t_exp_d=SURVEY.noise.exposure_s / 86400)
    assert np.all(np.isfinite(A)) and np.all(A >= 1.0)
    assert A.max() > 1.05


def test_finite_source_is_applied():
    p = {"t_0": T[4000], "u_0": 0.0, "t_E": 1.0, "rho": 0.8}
    A_fs = magnification(build_model(p, SURVEY.coords), T)
    A_ps = pspl_magnification(T, p["t_0"], 1e-3, p["t_E"])
    assert A_fs.max() < 0.5 * A_ps.max()        # a big source caps the peak
    # uniform-disk peak magnification at u0 = 0: sqrt(1 + 4 / rho^2)
    assert A_fs.max() == pytest.approx(np.sqrt(1 + 4 / 0.8 ** 2), rel=2e-3)


def test_no_singularity_where_u_equals_rho():
    """MulensModel's WittMao94 is singular at u = rho; the injector must not be."""
    p = {"t_0": 2461854.2065037736, "u_0": -0.8838026328955332, "t_E": 0.8678331248531927,
         "pi_E_N": -32.35704445553885, "pi_E_E": 6.530035669914545, "rho": 1.3237741247945312}
    t = SURVEY.grid(2)
    A = magnification(build_model(p, SURVEY.coords), t)
    seg = A[4820:4835]
    assert np.all(np.isfinite(seg))
    assert np.max(np.abs(np.diff(seg))) < 0.05   # smooth through u = rho


def test_binary_lens_runs():
    p = {"t_0": T[4000], "u_0": 0.1, "t_E": 20.0, "s": 1.1, "q": 1e-3, "alpha": 30.0, "rho": 1e-3}
    A = magnification(build_model(p, SURVEY.coords, "binary"), T, min_A=0.0)
    assert np.all(np.isfinite(A)) and A.max() > 5


def test_add_signal_zero_is_identity_and_noise_grows():
    rng = np.random.default_rng(1)
    f = np.ones(5000)
    e = np.full(5000, 0.01)
    out, err = add_signal(f, e, np.zeros(5000), 21.0, SURVEY.noise, rng)
    assert np.array_equal(out, f) and np.array_equal(err, e)
    delta = np.full(5000, 3.0)
    out, err = add_signal(f, e, delta, 21.0, SURVEY.noise, rng)
    assert np.all(np.isfinite(out)) and np.all(err > e)
    extra = np.sqrt(SURVEY.noise.sigma_rel(4.0, 21.0) ** 2 - SURVEY.noise.sigma_rel(1.0, 21.0) ** 2)
    assert np.std(out - f - delta) == pytest.approx(extra, rel=0.05)


def test_detectability_ignores_constant_offsets():
    err = np.full(1000, 0.01)
    valid = np.ones(1000, bool)
    d, n3 = detectability(np.full(1000, 0.2), err, valid)
    assert d < 1e-6 and n3 == 0
    bump = np.zeros(1000)
    bump[500:510] = 0.1
    d, n3 = detectability(bump, err, valid)
    assert d > 900 and n3 == 10


# ---------------------------------------------------------------------------
# v1.1: events peaking outside the window, exposure averaging by timescale
# ---------------------------------------------------------------------------
class _FixedNormal:
    """Stand-in for a Generator whose ``normal`` returns pre-drawn deviates."""

    def __init__(self, z):
        self.z = z

    def normal(self, loc, scale, size):
        assert np.shape(self.z) == tuple(np.atleast_1d(size))
        return loc + scale * self.z


def _simulator(cfg):
    import pandas as pd
    from romanlens.simulate import Simulator
    split = pd.read_parquet(cfg.path("backgrounds") / "stars.parquet")["split"].iloc[0]
    return Simulator(cfg, split)


@pytest.mark.parametrize("cls,params,where", [
    # stellar lens with parallax and finite source, peak 0.3 windows before the window opens
    ("stellar", {"u_0": 0.2, "t_E": 30.0, "pi_E_N": 0.3, "pi_E_E": -0.2, "rho": 3e-3, "fs": 0.5}, -0.3),
    # free-floating planet (exposure-averaged, Lee09 finite source), peak 0.02 windows before
    ("ffp", {"u_0": 0.1, "t_E": 0.3, "pi_E_N": 20.0, "pi_E_E": 5.0, "rho": 1.2, "fs": 0.8}, -0.02),
    # nearby lens (exposure-averaged), peak 0.001 windows (~1.7 h) after the window closes
    ("nearby", {"u_0": 0.05, "t_E": 0.02, "pi_E_N": 3000.0, "pi_E_E": 500.0, "rho": 1e-4, "fs": 1.0}, 1.001),
    # binary lens (VBBL), peak 0.05 windows after the window closes
    ("binary", {"u_0": 0.1, "t_E": 25.0, "s": 1.1, "q": 1e-2, "alpha": 60.0, "rho": 1e-3, "fs": 0.7}, 1.05),
])
def test_inject_into_longer_grid_then_cut_equals_cut_grid(cfg_synthetic, cls, params, where):
    """Injecting into a light curve three windows long and then cutting the middle
    window gives exactly the window injected on its own, for an event whose
    peak lies outside that window (so edge events look cut off, as in real data)."""
    sim = _simulator(cfg_synthetic)
    dt, n, W = sim.survey.cadence_d, sim.survey.n_cells, sim.survey.window_days
    start = sim.survey.season_starts[0]
    t_cut = sim.grids[0]
    t_long = start + (np.arange(-n, 2 * n) + 0.5) * dt     # same formula, one extra window each side
    sl = slice(n, 2 * n)
    assert np.array_equal(t_long[sl], t_cut)
    p = dict(params, t_0=start + where * W)
    assert not (t_cut[0] <= p["t_0"] <= t_cut[-1])

    d_long = sim._event_delta(cls, p, t_long)
    d_cut = sim._event_delta(cls, p, t_cut)
    assert np.max(np.abs(d_cut)) > 2e-3                    # a visible wing, not an empty window
    np.testing.assert_allclose(d_long[sl], d_cut, rtol=1e-12, atol=1e-15)

    # the full injection (signal + extra photon noise) also commutes with the cut
    rng = np.random.default_rng(7)
    f_long = 1.0 + 1e-3 * rng.standard_normal(3 * n)
    e_long = np.full(3 * n, 1e-3)
    z_long = rng.standard_normal(3 * n)
    o_long, s_long = add_signal(f_long, e_long, d_long, 19.0, sim.noise, _FixedNormal(z_long))
    o_cut, s_cut = add_signal(f_long[sl], e_long[sl], d_cut, 19.0, sim.noise, _FixedNormal(z_long[sl]))
    np.testing.assert_allclose(o_long[sl], o_cut, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(s_long[sl], s_cut, rtol=1e-12, atol=1e-15)


def test_undetectable_draws_are_redrawn_not_relabelled(cfg_synthetic, monkeypatch):
    """An event that fails the detectability cut (here: peak far outside the
    window) is replaced by a new draw of the same class; it is never kept as a
    non-lensing example."""
    from romanlens.constants import head_label
    sim = _simulator(cfg_synthetic)
    W = sim.survey.window_days
    draws = []

    def fake_draw(cls, rng, t_start):
        k = len(draws)
        p = {"u_0": 0.5, "t_E": 1.0, "pi_E_N": 0.1, "pi_E_E": 0.1, "rho": 1e-3, "fs": 1.0,
             "t_0": t_start - 0.4 * W} if k < 3 else \
            {"u_0": 0.1, "t_E": 10.0, "pi_E_N": 0.1, "pi_E_E": 0.1, "rho": 1e-3, "fs": 1.0,
             "t_0": t_start + 0.5 * W}
        draws.append(p)
        return dict(p)

    monkeypatch.setattr(sim, "_draw_event", fake_draw)
    ex = sim.simulate("stellar", np.random.default_rng(3), base_mag=20.0)
    assert len(draws) == 4 and ex.meta["redraws"] == 3
    assert ex.meta["t_0"] == draws[-1]["t_0"]
    assert ex.meta["label"] == head_label("stellar") == 1
    assert ex.meta["delta_chi2"] >= sim.min_dchi2


def test_exposure_averaging_follows_timescale(cfg_synthetic):
    sim = _simulator(cfg_synthetic)
    T0 = sim.grids[0]
    t_exp = sim.noise.exposure_s / 86400.0
    assert sim.noise.exposure_s == pytest.approx(66.9)
    assert sim.avg_tE_max == pytest.approx(0.5) and sim.avg_n_sub == 5
    short = {"t_0": T0[4000] + 0.002, "u_0": 0.02, "t_E": 0.08, "pi_E_N": 10.0, "pi_E_E": 0.0,
             "rho": 0.05, "fs": 1.0}                           # a ~2 h free-floating planet
    model = build_model(short, sim.survey.coords)
    A_mid = magnification(model, T0)
    A_avg = magnification(model, T0, n_sub=5, t_exp_d=t_exp)
    d = sim._event_delta("ffp", short, T0)
    # (the simulator averages within +-(8 + rho) tE of t0 only; beyond that the
    # mid-exposure value differs from the average by < 1e-9)
    np.testing.assert_allclose(d, A_avg - 1.0, rtol=0, atol=1e-8)
    assert np.max(np.abs(d - (A_mid - 1.0))) > 1e-3            # averaging is applied and matters
    # the same rule holds for any class: a stellar-class event below the cut is averaged too
    np.testing.assert_allclose(sim._event_delta("stellar", short, T0), d, rtol=1e-10, atol=1e-12)
    long_ = dict(short, t_E=0.6, rho=0.01)                     # above the cut: mid-exposure value
    np.testing.assert_allclose(sim._event_delta("ffp", long_, T0),
                               magnification(build_model(long_, sim.survey.coords), T0) - 1.0,
                               rtol=0, atol=0)


def test_noise_levels_unchanged_by_longer_exposure():
    """exposure_s = 66.9 s sets the averaging length only: sigma(mag, flux) is the
    v1.0 curve (46.8 s calibration) at every magnitude, not just at mag_ref."""
    from romanlens.roman import RomanNoise
    v10 = RomanNoise(exposure_s=46.8)
    n = SURVEY.noise
    assert n.exposure_s == pytest.approx(66.9)
    mags = np.linspace(14.0, 24.0, 41)
    for flux in (1.0, 3.0, 30.0):
        np.testing.assert_allclose(n.sigma_rel(flux, mags), v10.sigma_rel(flux, mags), rtol=1e-12)
    assert n.sigma_rel(1.0, n.mag_ref) == pytest.approx(n.sigma_ref, rel=1e-12)
    # without the calibration exposure the curve would change away from mag_ref
    moved = RomanNoise(exposure_s=66.9)
    assert moved.sigma_rel(1.0, 23.0) / v10.sigma_rel(1.0, 23.0) > 1.05

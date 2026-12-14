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
                      t_exp_d=46.8 / 86400)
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

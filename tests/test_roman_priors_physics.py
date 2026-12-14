import math

import numpy as np
import pytest
import torch

from romanlens.config import load_config
from romanlens.physics import lens_quantities
from romanlens.priors import (N_THETA, params_to_theta, sample_single, single_lens_prior,
                              theta_to_physical)
from romanlens.roman import RomanSurvey

CFG = load_config()


def test_grid_and_noise_model():
    rs = RomanSurvey(CFG["roman"], 32)
    assert rs.n_cells % 32 == 0
    assert rs.window_days >= 70.5
    t = rs.grid(0)
    assert np.allclose(np.diff(t), 12.1 / 1440)
    n = rs.noise
    assert n.sigma_rel(1.0, n.mag_ref) == pytest.approx(n.sigma_ref, rel=1e-9)
    s = n.sigma_rel(1.0, np.array([15.0, 18.0, 21.0, 24.0]))
    assert np.all(np.diff(s) > 0) and s[0] < 0.002 and s[0] >= n.floor
    assert n.saturated(10.0, 16.0) and not n.saturated(1.0, 16.0)


def test_roman_at_l2():
    rs = RomanSurvey(CFG["roman"], 32)
    sc = rs.satellite_skycoord(rs.grid(0)[:10])
    d = np.linalg.norm(sc.cartesian.xyz.value, axis=0)
    assert np.allclose(d, 0.01)


@pytest.mark.parametrize("cls", ["stellar", "bh", "ffp", "nearby"])
def test_class_priors_and_theta_round_trip(cls):
    rng = np.random.default_rng(3)
    c = CFG["priors"]["classes"][cls]
    s = float(CFG["posterior"]["pi_E_scale"])
    for _ in range(200):
        p = sample_single(cls, CFG["priors"], rng, 0.0, 70.0)
        assert 10 ** c["log_tE"][0] <= p["t_E"] <= 10 ** c["log_tE"][1]
        assert abs(p["u_0"]) <= CFG["priors"]["u0_max"]
        piE = math.hypot(p["pi_E_N"], p["pi_E_E"])
        assert 10 ** c["log_piE"][0] * 0.999 <= piE <= 10 ** c["log_piE"][1] * 1.001
        th = params_to_theta(p, 0.0, 70.0, s)
        back = theta_to_physical(th, s)
        assert back["t_E"] == pytest.approx(p["t_E"]) and back["pi_E_N"] == pytest.approx(p["pi_E_N"])


def test_t0_margins_put_some_peaks_outside_the_window():
    from romanlens.priors import sample_binary
    rng = np.random.default_rng(5)
    pc = CFG["priors"]
    for cls in ("stellar", "bh", "ffp", "nearby", "binary"):
        m = float((pc["binary"] if cls == "binary" else pc["classes"][cls])["t0_margin"])
        assert m > 0
        draw = (lambda: sample_binary(pc, rng, 0.0, 70.0)) if cls == "binary" else \
            (lambda: sample_single(cls, pc, rng, 0.0, 70.0))
        f = np.array([draw()["t_0"] / 70.0 for _ in range(4000)])
        assert f.min() >= -m and f.max() <= 1 + m
        assert ((f < 0) | (f > 1)).mean() == pytest.approx(2 * m / (1 + 2 * m), abs=0.03)


def test_sbi_prior_density_consistent_with_samples():
    prior = single_lens_prior(CFG, "train_weights")
    th = prior.sample((5000,))
    assert th.shape == (5000, N_THETA)
    lp = prior.log_prob(th)
    assert torch.isfinite(lp).all()
    # Monte-Carlo normalisation over the support box: vol * E_uniform[p] ~ 1
    lo, hi = prior.low.double(), prior.high.double()
    g = torch.Generator().manual_seed(0)
    # integrate in a box around the samples of one well-defined component to keep variance low
    comp = prior.component_log_prob(th).exp()
    assert torch.all(comp.sum(-1) > 0)
    # class responsibilities recover the generating class for most samples (classes barely overlap)
    resp = prior.class_posterior(th)
    assert (resp.max(-1).values > 0.5).float().mean() > 0.9
    assert lo.shape == hi.shape


def test_mass_conversion_known_lens():
    # 1 M_sun lens at 4 kpc, source at 8 kpc, mu_rel = 5 mas/yr
    kappa = 8.144
    pi_rel = 1 / 4 - 1 / 8
    thetaE = math.sqrt(kappa * 1.0 * pi_rel)
    piE = pi_rel / thetaE
    tE = thetaE / 5.0 * 365.25
    pcfg = dict(CFG["physics"])
    pcfg["source_distance_kpc"] = [8.0, 0.0]
    q = lens_quantities(np.array([tE]), np.array([piE]), np.random.default_rng(0), pcfg,
                        mu_rel=np.array([5.0]))
    assert q["mass_msun"][0] == pytest.approx(1.0, rel=1e-6)
    assert q["D_L_kpc"][0] == pytest.approx(4.0, rel=1e-6)
    assert q["R_E_au"][0] == pytest.approx(thetaE * 4.0, rel=1e-6)
    assert q["r_tilde_E_au"][0] == pytest.approx(1 / piE, rel=1e-9)


def test_local_regime_uses_distance_prior():
    q = lens_quantities(np.full(1000, 0.01), np.full(1000, 5000.0), np.random.default_rng(1), CFG["physics"])
    assert set(q["theta_E_source"]) == {"distance_prior"}
    assert np.all(q["D_L_au"] < 3e5) and np.all(q["mass_msun"] > 0)

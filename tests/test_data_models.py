import numpy as np
import pandas as pd
import pytest
import torch

from romanlens.dataset import WindowDataset, class_schedule, example_rng, generate_split
from romanlens.eval.baselines import MatchedFilter, feature_matrix
from romanlens.eval.metrics import roc_auc, threshold_at_fpr, tpr_at_fpr
from romanlens.features import window_features
from romanlens.inject import pspl_magnification
from romanlens.io.tess import bin_to_grid
from romanlens.models.transformer import LightCurveTransformer


def test_bin_to_grid():
    t = np.arange(0, 1, 2 / 1440)               # 2-minute cadence for one day
    f = 1 + 0.01 * np.sin(t * 20)
    e = np.full(t.size, 1e-3)
    cad = 12.1 / 1440
    fb, eb, valid = bin_to_grid(t, f, e, 0.0, cad, None, 3)
    k = np.floor(t / cad).astype(int)
    assert np.allclose(fb[valid], [f[k == j].mean() for j in np.nonzero(valid)[0]])
    n = np.bincount(k)[valid]
    assert np.allclose(eb[valid], 1e-3 / np.sqrt(n))


def test_splits_are_disjoint_by_star_and_group(cfg_synthetic):
    stars = pd.read_parquet(cfg_synthetic.path("backgrounds") / "stars.parquet")
    for g, sub in stars.groupby("group"):
        assert sub["split"].nunique() == 1
    assert stars["star_id"].is_unique


def test_simulation_is_reproducible(cfg_synthetic):
    from romanlens.simulate import Simulator
    split = pd.read_parquet(cfg_synthetic.path("backgrounds") / "stars.parquet")["split"].iloc[0]
    sim = Simulator(cfg_synthetic, split)
    a = sim.simulate("stellar", example_rng(1, "train", 5))
    b = sim.simulate("stellar", example_rng(1, "train", 5))
    assert np.array_equal(a.flux, b.flux) and a.meta["t_E"] == b.meta["t_E"]
    assert a.meta["delta_chi2"] >= cfg_synthetic["simulation"]["min_delta_chi2"]
    c = sim.simulate("control", example_rng(1, "train", 6))
    assert c.meta["label"] == 0 and a.meta["label"] == 1


def test_generate_and_load_split(cfg_synthetic, tmp_path):
    split = pd.read_parquet(cfg_synthetic.path("backgrounds") / "stars.parquet")["split"].iloc[0]
    classes = class_schedule({"control": 0.5, "stellar": 0.3, "flare": 0.2}, 12, np.random.default_rng(0))
    # floor of each share, remainder to the largest class
    assert sorted(pd.Series(classes).value_counts().to_dict().items()) == [("control", 7), ("flare", 2), ("stellar", 3)]
    out = generate_split(cfg_synthetic, split, classes, tmp_path / "ds", workers=1, chunk=4)
    ds = WindowDataset(out)
    assert len(ds) == 12
    item = ds[0]
    assert item["flux"].shape == item["mask"].shape
    assert np.isfinite(ds.theta[ds.has_theta]).all() and (~ds.has_theta).sum() == 9


def test_features_and_transformer_masking():
    L, patch = 64 * 32, 32
    m = LightCurveTransformer(L, patch, 12.1 / 1440, stem_channels=8, d_model=32, n_layers=2, n_heads=4, d_ff=64)
    m.eval()
    flux = 1 + 0.01 * torch.randn(3, L)
    err = torch.full((3, L), 0.01)
    mask = torch.rand(3, L) > 0.2
    mask[2] = False                               # an all-masked window must not produce NaN
    x = window_features(flux, err, mask)
    assert torch.isfinite(x).all() and x.shape == (3, 4, L)
    with torch.no_grad():
        o1 = m(flux, err, mask)
        f2 = flux.clone()
        f2[~mask] = 1e6                           # values at masked cadences must not matter
        o2 = m(f2, err, mask)
    assert torch.isfinite(o1["logits"]).all()
    assert torch.allclose(o1["logits"], o2["logits"], atol=1e-5)
    assert o1["embedding"].shape == (3, 64)


def test_matched_filter_matches_direct_fit():
    L, cad = 2048, 12.1 / 1440
    t = (np.arange(L) + 0.5) * cad
    rng = np.random.default_rng(0)
    A = pspl_magnification(t, t[900], 0.3, 1.0)
    err = np.full(L, 0.005)
    flux = 1 + 0.5 * (A - 1) + err * rng.standard_normal(L)
    mask = np.ones(L, bool)
    mf = MatchedFilter(L, cad, tE_grid=[1.0], u0_grid=[0.3])
    score = mf.score(flux[None], err[None], mask[None])[0]
    # direct weighted least squares at the true template
    base = np.median(flux)
    y = flux / base - 1
    w = (base / err) ** 2
    x = (A - 1) / (A - 1).max()
    X = np.stack([np.ones(L), x], 1)
    beta = np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * y))
    chi_flat = np.sum(w * (y - np.average(y, weights=w)) ** 2)
    chi_fit = np.sum(w * (y - X @ beta) ** 2)
    assert score == pytest.approx(chi_flat - chi_fit, rel=1e-4)
    feats = feature_matrix(flux[None], err[None], mask[None], cad)
    assert np.isfinite(feats).all()


def test_metrics():
    y = np.r_[np.zeros(1000, bool), np.ones(100, bool)]
    s = np.r_[np.linspace(0, 1, 1000), np.full(100, 2.0)]
    assert roc_auc(y, s) == 1.0
    thr = threshold_at_fpr(s[~y], 0.01)
    assert (s[~y] >= thr).mean() <= 0.01
    assert tpr_at_fpr(y, s, 0.01) == 1.0


def test_inference_reader_and_windows(tmp_path):
    from romanlens.config import load_config
    from romanlens.infer import make_windows, read_lightcurves
    from romanlens.roman import RomanSurvey
    cfg = load_config()
    rs = RomanSurvey(cfg["roman"], 32)
    t = rs.grid(0)[::2]                                    # every other Roman cadence
    t = np.r_[t, t[-1] + 30 + t[: t.size // 2] - t[0]]     # a second, partial stretch after a gap
    mag = 20.0 + 0.01 * np.random.default_rng(0).standard_normal(t.size)
    df = pd.DataFrame({"star_id": "s1", "bjd": t - 2450000.0, "mag": mag, "mag_err": 0.01, "filter": "F146"})
    path = tmp_path / "lc.csv"
    df.to_csv(path, index=False)
    curves = read_lightcurves(path, "table")
    lc = curves["s1"]
    assert lc["time"].iloc[0] == pytest.approx(t[0])       # BJD - 2450000 restored to full BJD
    assert np.allclose(lc["flux_err"] / lc["flux"], 0.4 * np.log(10) * 0.01)
    wins = make_windows(lc, rs)
    assert len(wins) >= 2
    t0, f, e, m = wins[0]
    assert f.shape == (rs.n_cells,) and m.mean() == pytest.approx(0.5, abs=0.01)

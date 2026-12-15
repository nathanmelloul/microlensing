"""Neural posterior estimation (sbi) of single-lens parameters.

Design: the trained transformer is frozen and used as a learned summary
statistic. For each simulation we keep x = [embedding, Gaussian-head mean,
Gaussian-head log-variance]; an sbi neural spline flow, with a small MLP
embedding of its own, learns q(theta | x). Freezing makes the posterior stage
cheap on a CPU (the light curve passes through the transformer once), and NPE
stays calibrated whatever the summary is: a weaker summary only gives wider
posteriors, never overconfident ones (checked on held-out simulations).

Simulations follow the *training* prior (``posterior.train_weights``), which
oversamples rare classes such as black holes. Posterior samples are reweighted
to the *physical* prior (``posterior.physical_weights``) for reporting:
w = p_phys(theta) / p_train(theta).

The posterior is conditional on detection: simulations obey the same
detectability cut as the training set, and the posterior is applied only to
windows the detector flags.
"""
from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .dataset import SBI_SPLITS, WindowDataset, _init_worker, _work, class_schedule, SPLIT_IDS
from .models.predict import predict_arrays, predict_dataset, resolve_device, summary_features
from .models.transformer import load_detector
from .priors import N_THETA, single_lens_prior

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Simulation of (theta, x) pairs
# ---------------------------------------------------------------------------
def simulate_summaries(cfg, model, seed_split: str, bank_split: str, n: int, workers: int,
                       device="cpu", chunk: int = 16, encode_batch: int = 512):
    """Simulate ``n`` detectable single-lens windows and encode them with the detector."""
    weights = dict(cfg["posterior"]["train_weights"])
    rng = np.random.default_rng([int(cfg["seed"]), SPLIT_IDS[seed_split], 999_999_999])
    classes = class_schedule(weights, n, rng)
    items = [(i, str(c)) for i, c in enumerate(classes)]
    chunks = [items[k:k + chunk] for k in range(0, n, chunk)]
    theta = np.zeros((n, N_THETA), np.float32)
    feats: np.ndarray | None = None
    probs = np.zeros((n, int(cfg["model"]["n_classes"])), np.float32)
    metas: list = [None] * n
    buf: list = []
    cfg_dict = cfg.to_dict()
    t0 = time.time()
    done = 0

    def flush():
        nonlocal feats, buf
        if not buf:
            return
        idx = np.array([b[0] for b in buf])
        pred = predict_arrays(model, np.stack([b[1] for b in buf]), np.stack([b[2] for b in buf]),
                              np.stack([b[3] for b in buf]), batch_size=256, device=device)
        x = summary_features(pred)
        if feats is None:
            feats = np.zeros((n, x.shape[1]), np.float32)
        feats[idx] = x
        probs[idx] = pred["probs"]
        buf = []

    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                             initargs=(cfg_dict, bank_split)) as pool:
        futs = [pool.submit(_work, seed_split, ch) for ch in chunks]
        last = time.time()
        for fut in as_completed(futs):
            for i, f, e, m, th, meta in fut.result():
                theta[i] = th
                metas[i] = meta
                buf.append((i, f, e, m))
            done += len(fut.result())
            if len(buf) >= encode_batch:
                flush()
            if time.time() - last > 30:
                rate = done / (time.time() - t0)
                log.info("%s sims: %d/%d (%.1f/s, eta %.0fs)", seed_split, done, n, rate, (n - done) / rate)
                last = time.time()
    flush()
    import pandas as pd
    return theta, feats, probs, pd.DataFrame(metas)


def encode_stored(model, split_dir: Path, device="cpu"):
    """Encode a stored posterior split (``dataset.sbi_split``) with the detector: no simulation."""
    ds = WindowDataset(split_dir, in_memory=False)
    pred = predict_dataset(model, ds, batch_size=256, device=device)
    return ds.theta.astype(np.float32), summary_features(pred), pred["probs"].astype(np.float32), ds.meta


def sbi_dir(cfg) -> Path:
    """Where encoded (theta, x) pairs go: ``paths.sbi`` (a run's own folder) or next to the datasets."""
    if cfg["paths"].get("sbi"):
        return cfg.path("sbi")
    return cfg.path("datasets").parent / "sbi"


def file_sha1(path: Path) -> str:
    import hashlib
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Posterior training and use
# ---------------------------------------------------------------------------
class SummaryEmbedding(nn.Module):
    def __init__(self, d_in: int, hidden: int, d_out: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, d_out))

    def forward(self, x):
        return self.net(x)


def train_npe(cfg, theta: np.ndarray, x: np.ndarray):
    from sbi.inference import NPE
    from sbi.neural_nets import posterior_nn
    pc = cfg["posterior"]
    prior = single_lens_prior(cfg, "train_weights")
    torch.manual_seed(int(cfg["seed"]))
    emb = SummaryEmbedding(x.shape[1], int(pc["embedding_hidden"]))
    de = posterior_nn(model=str(pc["density_estimator"]), hidden_features=int(pc["hidden_features"]),
                      num_transforms=int(pc["num_transforms"]), embedding_net=emb,
                      z_score_x="independent", z_score_theta="independent")
    inference = NPE(prior=prior, density_estimator=de, device="cpu", show_progress_bars=False)
    inference.append_simulations(torch.as_tensor(theta), torch.as_tensor(x))
    est = inference.train(training_batch_size=int(pc["batch_size"]), learning_rate=float(pc["lr"]),
                          stop_after_epochs=int(pc["stop_after_epochs"]),
                          max_num_epochs=int(pc["max_epochs"]), show_train_summary=False)
    posterior = inference.build_posterior(est)
    summary = getattr(inference, "summary", {}) or getattr(inference, "_summary", {})
    return posterior, prior, {k: [float(v) for v in vals] for k, vals in dict(summary).items()
                              if isinstance(vals, (list, tuple))}


def sample_posterior(posterior, prior, x: np.ndarray, n_samples: int, batch: int = 256) -> np.ndarray:
    """Posterior samples [N, S, D] for summaries x [N, d]; prior-zero samples are redrawn."""
    out = np.zeros((len(x), n_samples, N_THETA), np.float32)
    for i in range(0, len(x), batch):
        xb = torch.as_tensor(x[i:i + batch])
        s = posterior.sample_batched((n_samples,), x=xb, show_progress_bars=False)  # [S, B, D]
        s = s.permute(1, 0, 2).contiguous()
        lp = prior.log_prob(s.reshape(-1, N_THETA)).reshape(s.shape[:2])
        bad = ~torch.isfinite(lp)
        if bad.any():   # leakage into gaps between class boxes: resample those rows
            for r in torch.nonzero(bad.any(1)).flatten().tolist():
                row = s[r]
                ok = torch.isfinite(lp[r])
                tries = 0
                while (~ok).any() and tries < 20:
                    extra = posterior.sample((n_samples,), x=xb[r:r + 1], show_progress_bars=False)
                    lpx = prior.log_prob(extra)
                    good = extra[torch.isfinite(lpx)]
                    need = int((~ok).sum())
                    take = good[:need]
                    row[torch.nonzero(~ok).flatten()[:take.shape[0]]] = take
                    ok = torch.isfinite(prior.log_prob(row))
                    tries += 1
                s[r] = row
        out[i:i + batch] = s.numpy()
    return out


def physical_weights(cfg, samples: np.ndarray) -> np.ndarray:
    """Importance weights p_phys / p_train for samples [..., D] (normalised per event)."""
    p_train = single_lens_prior(cfg, "train_weights")
    p_phys = single_lens_prior(cfg, "physical_weights")
    flat = torch.as_tensor(samples.reshape(-1, N_THETA))
    lw = (p_phys.log_prob(flat) - p_train.log_prob(flat)).numpy().reshape(samples.shape[:-1])
    lw = np.where(np.isfinite(lw), lw, -np.inf)
    lw -= lw.max(axis=-1, keepdims=True)
    w = np.exp(lw)
    return w / w.sum(axis=-1, keepdims=True)


def save_posterior(path: Path, posterior, meta: dict) -> None:
    torch.save({"posterior": posterior, "meta": meta}, path)


def load_posterior(path: Path):
    obj = torch.load(path, map_location="cpu", weights_only=False)
    return obj["posterior"], obj["meta"]


def train_posterior(cfg) -> Path:
    pc = cfg["posterior"]
    device = resolve_device(str(cfg["train"]["device"]))
    det_path = cfg.path("models") / "detector.pt"
    model, ckpt = load_detector(det_path, device)
    det_sha1 = file_sha1(det_path)
    workers = int(cfg["simulation"]["workers"])
    out_dir = sbi_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    for seed_split, bank_split, n_key in SBI_SPLITS:
        n = int(pc[n_key])
        out = out_dir / f"{seed_split}.npz"
        if out.exists():
            # Features depend on the detector: reuse them only if this detector made them.
            z = np.load(out)
            if "detector_sha1" in z.files and str(z["detector_sha1"]) == det_sha1 and len(z["theta"]) == n:
                log.info("reusing %s (same detector)", out)
                continue
            log.info("%s was encoded by another detector; encoding again", out)
        t0 = time.time()
        stored = cfg.path("datasets") / seed_split
        if (stored / "info.json").exists():
            th, x, probs, meta = encode_stored(model, stored, device)
            how = f"encoded {len(th)} stored simulations from {stored}"
        else:
            th, x, probs, meta = simulate_summaries(cfg, model, seed_split, bank_split, n, workers, device)
            how = f"simulated and encoded {n} windows"
        np.savez(out, theta=th, x=x, probs=probs, detector_sha1=np.array(det_sha1))
        meta.to_parquet(out_dir / f"{seed_split}_meta.parquet", index=False)
        log.info("%s: %s in %.0fs", seed_split, how, time.time() - t0)
    z = np.load(out_dir / "sbi.npz")
    t0 = time.time()
    posterior, prior, summary = train_npe(cfg, z["theta"], z["x"])
    log.info("NPE trained in %.0fs", time.time() - t0)
    path = cfg.path("models") / "posterior.pt"
    save_posterior(path, posterior, {"theta_dim": N_THETA, "x_dim": int(z["x"].shape[1]),
                                     "n_sims": int(len(z["theta"])), "train_summary": summary})
    with open(cfg.path("models") / "posterior_training.json", "w") as fh:
        json.dump(summary, fh)
    from .eval.calibration import run_calibration
    run_calibration(cfg)
    return path

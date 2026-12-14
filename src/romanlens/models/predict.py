"""Batched inference helpers shared by evaluation, sbi and the inference CLI."""
from __future__ import annotations

import numpy as np
import torch


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


@torch.no_grad()
def predict_arrays(model, flux, err, mask, batch_size: int = 128, device="cpu") -> dict:
    """Run the detector on [N, L] arrays (numpy or torch). Returns numpy arrays."""
    model.eval()
    n = len(flux)
    outs = {"probs": [], "theta_mu": [], "theta_logvar": [], "embedding": []}
    for i in range(0, n, batch_size):
        f = torch.as_tensor(np.asarray(flux[i:i + batch_size], np.float32), device=device)
        e = torch.as_tensor(np.asarray(err[i:i + batch_size], np.float32), device=device)
        m = torch.as_tensor(np.asarray(mask[i:i + batch_size], bool), device=device)
        o = model(f, e, m)
        outs["probs"].append(torch.softmax(o["logits"], -1).cpu().numpy())
        for k in ("theta_mu", "theta_logvar", "embedding"):
            outs[k].append(o[k].cpu().numpy())
    return {k: np.concatenate(v) if v else np.zeros((0,)) for k, v in outs.items()}


def predict_dataset(model, ds, batch_size: int = 128, device="cpu", indices=None) -> dict:
    """Run the detector over a ``WindowDataset`` (stored windows)."""
    idx = np.arange(len(ds)) if indices is None else np.asarray(indices)
    outs = []
    for i in range(0, idx.size, 2048):
        sl = idx[i:i + 2048]
        flux = 1.0 + ds.dev[sl].astype(np.float32)
        err = ds.err[sl].astype(np.float32)
        mask = np.asarray(ds.mask[sl], bool)
        outs.append(predict_arrays(model, flux, err, mask, batch_size, device))
    return {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}


def summary_features(pred: dict) -> np.ndarray:
    """Input vector for the sbi posterior: embedding + Gaussian-head mean and log-variance."""
    return np.concatenate([pred["embedding"], pred["theta_mu"], pred["theta_logvar"]], axis=1).astype(np.float32)

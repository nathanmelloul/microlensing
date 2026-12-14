"""Light-curve window -> network input channels (shared by training and inference).

Input: relative flux, error and mask on the Roman cadence grid, shape [B, L].
Each window is renormalised to the median of its valid cadences, so absolute
TESS/Roman flux levels never reach the network. Channels:

0. deviation in units of the window's median error, asinh-compressed (signal-to-noise view)
1. fractional deviation from baseline, asinh-compressed at 1% (amplitude view)
2. log10 of the fractional error (noise level, rises at magnified points)
3. mask (1 = observed)

Masked cadences are zero in every channel.
"""
from __future__ import annotations

import torch

N_CHANNELS = 4


def _masked_median(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    xm = torch.where(mask, x, torch.full_like(x, float("nan")))
    med = torch.nanmedian(xm, dim=-1).values
    return torch.nan_to_num(med, nan=1.0)


def window_features(flux: torch.Tensor, err: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    flux = flux.float()
    err = err.float()
    mask = mask.bool()
    base = _masked_median(flux, mask).clamp_min(1e-6).unsqueeze(-1)
    dev = flux / base - 1.0
    rel = (err / base).clamp_min(1e-6)
    sig = _masked_median(rel, mask).clamp_min(1e-6).unsqueeze(-1)
    c0 = torch.asinh(dev / sig) / 4.0
    c1 = torch.asinh(dev / 0.01) / 4.0
    c2 = (torch.log10(rel) + 2.5)
    m = mask.float()
    x = torch.stack([c0 * m, c1 * m, c2 * m, m], dim=1)
    return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

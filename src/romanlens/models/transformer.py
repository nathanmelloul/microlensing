"""1D transformer over a light-curve window.

Architecture (sizes from ``config.model``):

    [B, 4, L] channels on the 12.1-min grid (see features.py)
      -> conv stem (two kernel-5 convolutions): local shape at full cadence, so
         a one-cadence spike or a 1-hour bump survives tokenisation
      -> patch tokens: strided conv over ``patch`` cadences (32 x 12.1 min = 6.5 h)
         plus a max-pooled stem summary of the same patch
      -> + sinusoidal embedding of each token's time (days into the window)
      -> [CLS] + tokens through a pre-norm transformer encoder; tokens with no
         observed cadence are masked out of attention
      -> embedding = [CLS output, masked mean of token outputs]
      -> heads: class logits (none / single lens / binary lens) and a Gaussian
         over the standardised inference vector theta (auxiliary task that makes
         the embedding carry parameter information for the sbi posterior)

Attention is over one light curve's tokens only (~264 for a 70.7-day season),
so plain scaled-dot-product attention is cheap on CPU and on any GPU.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..features import N_CHANNELS, window_features


def _on_rocm(t: torch.Tensor) -> bool:
    return t.is_cuda and torch.version.hip is not None


# Which attention EncoderLayer computes (``model.attention`` in the config):
#   auto        decomposed on ROCm GPUs, stock everywhere else
#   stock       always torch's own layer (fused softmax kernel; for GPU fault experiments)
#   decomposed  always the explicit max/exp/sum/div path (any device)
ATTENTION_MODES = ("auto", "stock", "decomposed")
_attention_mode = "auto"


def set_attention_mode(mode: str) -> None:
    global _attention_mode
    if mode not in ATTENTION_MODES:
        raise ValueError(f"model.attention must be one of {ATTENTION_MODES}, got {mode!r}")
    _attention_mode = mode


def attention_path(device) -> str:
    """'stock' or 'decomposed': what EncoderLayer computes on ``device`` in the current mode."""
    if _attention_mode != "auto":
        return _attention_mode
    rocm = torch.device(device).type == "cuda" and torch.version.hip is not None
    return "decomposed" if rocm else "stock"


def _use_decomposed(t: torch.Tensor) -> bool:
    if _attention_mode != "auto":
        return _attention_mode == "decomposed"
    return _on_rocm(t)


def decomposed_softmax(scores: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Softmax built from max / exp / sum / div instead of the fused softmax kernel.

    On the community gfx1010 (RX 5700 XT) ROCm build, the fused softmax kernel that attention
    uses (rows of ~265 keys) intermittently returns NaN, while elementwise ops and reductions
    test clean. This path only uses the latter, forward and backward. Subtracting a detached
    row max is exact (softmax is shift-invariant). Fully masked rows give 0, like
    torch's _safe_softmax, instead of NaN.
    """
    m = scores.amax(dim, keepdim=True).detach()
    m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    e = torch.exp(scores - m)
    return e / e.sum(dim, keepdim=True).clamp_min(torch.finfo(e.dtype).tiny)


def _as_additive_mask(mask: torch.Tensor | None, dtype: torch.dtype) -> torch.Tensor | None:
    if mask is None:
        return None
    if mask.dtype == torch.bool:   # True = do not attend
        return torch.zeros(mask.shape, dtype=dtype, device=mask.device).masked_fill(mask, float("-inf"))
    return mask.to(dtype)


class EncoderLayer(nn.TransformerEncoderLayer):
    """nn.TransformerEncoderLayer with the same parameters (checkpoints load unchanged).

    On a ROCm GPU, self-attention is computed explicitly with ``decomposed_softmax`` and the
    eval-time fast path (``_transformer_encoder_layer_fwd``, which uses the same fused masked
    softmax) is skipped. Elsewhere (CPU, CUDA) it is the stock layer.
    """

    def forward(self, src, src_mask=None, src_key_padding_mask=None, is_causal=False):
        if not _use_decomposed(src):
            return super().forward(src, src_mask=src_mask, src_key_padding_mask=src_key_padding_mask,
                                   is_causal=is_causal)
        x = src
        if self.norm_first:
            x = x + self._explicit_sa_block(self.norm1(x), src_mask, src_key_padding_mask)
            x = x + self._ff_block(self.norm2(x))
        else:
            x = self.norm1(x + self._explicit_sa_block(x, src_mask, src_key_padding_mask))
            x = self.norm2(x + self._ff_block(x))
        return x

    def _explicit_sa_block(self, x, attn_mask, key_padding_mask):
        mha = self.self_attn
        if not mha.batch_first:
            x = x.transpose(0, 1)
        B, T, D = x.shape
        H = mha.num_heads
        q, k, v = (F.linear(x, mha.in_proj_weight, mha.in_proj_bias)
                   .view(B, T, 3, H, D // H).permute(2, 0, 3, 1, 4))          # each [B, H, T, hd]
        scores = (q @ k.transpose(-2, -1)) * (D // H) ** -0.5               # [B, H, T, T]
        am = _as_additive_mask(attn_mask, scores.dtype)
        if am is not None:
            scores = scores + am
        kpm = _as_additive_mask(key_padding_mask, scores.dtype)
        if kpm is not None:
            scores = scores + kpm[:, None, None, :]
        p = decomposed_softmax(scores, -1)
        if self.training and mha.dropout > 0:
            p = F.dropout(p, mha.dropout)
        out = mha.out_proj((p @ v).transpose(1, 2).reshape(B, T, D))
        if not mha.batch_first:
            out = out.transpose(0, 1)
        return self.dropout1(out)


def sinusoidal_time_features(t_days: torch.Tensor, n_freq: int = 16,
                             p_min: float = 0.05, p_max: float = 400.0) -> torch.Tensor:
    periods = torch.logspace(math.log10(p_min), math.log10(p_max), n_freq, dtype=torch.float32)
    ang = 2 * math.pi * t_days[..., None] / periods
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class LightCurveTransformer(nn.Module):
    def __init__(self, n_cells: int, patch: int, cadence_d: float, in_channels: int = N_CHANNELS,
                 stem_channels: int = 32, d_model: int = 96, n_layers: int = 4, n_heads: int = 4,
                 d_ff: int = 192, dropout: float = 0.1, n_classes: int = 3, n_theta: int = 7):
        super().__init__()
        if n_cells % patch:
            raise ValueError("n_cells must be a multiple of patch")
        self.n_cells, self.patch, self.n_tokens = n_cells, patch, n_cells // patch
        self.hparams = dict(n_cells=n_cells, patch=patch, cadence_d=cadence_d, in_channels=in_channels,
                            stem_channels=stem_channels, d_model=d_model, n_layers=n_layers,
                            n_heads=n_heads, d_ff=d_ff, dropout=dropout, n_classes=n_classes,
                            n_theta=n_theta)
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, stem_channels, 5, padding=2), nn.GELU(),
            nn.Conv1d(stem_channels, stem_channels, 5, padding=2), nn.GELU(),
        )
        self.patch_embed = nn.Conv1d(stem_channels + in_channels, d_model, kernel_size=patch, stride=patch)
        self.pool_proj = nn.Linear(2 * stem_channels, d_model)
        t_tok = (torch.arange(self.n_tokens, dtype=torch.float32) + 0.5) * patch * cadence_d
        self.register_buffer("time_feats", sinusoidal_time_features(t_tok), persistent=False)
        self.time_proj = nn.Linear(self.time_feats.shape[-1], d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        # No dropout inside the encoder: on CPU the Bernoulli masks over the attention
        # matrices cost as much as the rest of the step. Regularisation comes from
        # weight decay, fresh noise per example and dropout in the heads.
        layer = EncoderLayer(d_model, n_heads, d_ff, 0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.embed_dim = 2 * d_model
        self.cls_head = nn.Sequential(nn.Linear(self.embed_dim, d_model), nn.GELU(), nn.Dropout(dropout),
                                      nn.Linear(d_model, n_classes))
        self.theta_head = nn.Sequential(nn.Linear(self.embed_dim, d_model), nn.GELU(),
                                        nn.Linear(d_model, 2 * n_theta))
        nn.init.normal_(self.cls_token, std=0.02)

    def embed(self, flux: torch.Tensor, err: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = window_features(flux, err, mask)                     # [B, C, L]
        h = self.stem(x)
        B = x.shape[0]
        tok = self.patch_embed(torch.cat([h, x], dim=1)).transpose(1, 2)        # [B, T, d]
        hp = h.view(B, h.shape[1], self.n_tokens, self.patch)
        pooled = torch.cat([hp.amax(-1), hp.mean(-1)], dim=1).transpose(1, 2)  # [B, T, 2*stem]
        tok = tok + self.pool_proj(pooled) + self.time_proj(self.time_feats)[None]
        valid = mask.view(B, self.n_tokens, self.patch).any(-1)                # [B, T]
        tok = torch.cat([self.cls_token.expand(B, -1, -1), tok], dim=1)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=mask.device), ~valid], dim=1)
        out = self.norm(self.encoder(tok, src_key_padding_mask=pad))
        v = valid.float().unsqueeze(-1)
        mean = (out[:, 1:] * v).sum(1) / v.sum(1).clamp_min(1.0)
        return torch.cat([out[:, 0], mean], dim=-1)

    def forward(self, flux, err, mask) -> dict:
        z = self.embed(flux, err, mask)
        th = self.theta_head(z)
        mu, logvar = th.chunk(2, dim=-1)
        return {"logits": self.cls_head(z), "theta_mu": mu,
                "theta_logvar": logvar.clamp(-12.0, 8.0), "embedding": z}


def gaussian_nll(mu: torch.Tensor, logvar: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return 0.5 * (logvar + (target - mu) ** 2 * torch.exp(-logvar)).mean(-1)


def build_model(cfg, n_cells: int) -> LightCurveTransformer:
    m = cfg["model"]
    return LightCurveTransformer(
        n_cells=n_cells, patch=int(cfg["simulation"]["patch"]),
        cadence_d=float(cfg["roman"]["cadence_min"]) / 1440.0, in_channels=int(m["in_channels"]),
        stem_channels=int(m["stem_channels"]), d_model=int(m["d_model"]), n_layers=int(m["n_layers"]),
        n_heads=int(m["n_heads"]), d_ff=int(m["d_ff"]), dropout=float(m["dropout"]),
        n_classes=int(m["n_classes"]))


def load_detector(path, device="cpu") -> tuple[LightCurveTransformer, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = LightCurveTransformer(**ckpt["hparams"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt

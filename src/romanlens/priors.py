"""Event-parameter priors.

Two views of the same priors:

* ``sample_single`` / ``sample_binary`` draw MulensModel parameter dicts for
  injection, one lensing class at a time (``priors.classes`` in the config).
* ``SingleLensPrior`` is the mixture of the single-lens classes written as a
  torch distribution over the inference vector

      theta = [log10 tE, u0, t0_frac, log10 fs, asinh(piE_N/s), asinh(piE_E/s), log10 rho]

  with an exact ``log_prob``; ``sbi`` uses it as the prior of the posterior.
  ``t0_frac`` is the peak time as a fraction of the window, ``fs`` the source
  flux fraction of the baseline (1 - blend), and ``s`` = ``posterior.pi_E_scale``.
  asinh keeps piE continuous through zero while compressing the 0.003 - 10,000
  range the classes span.

Per-class draws: log-uniform tE, uniform signed u0, |piE| log-uniform with a
uniform direction, log-uniform rho, log-uniform fs, uniform t0 over the window
widened by ``t0_margin`` window-lengths on each side.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch.distributions import Distribution, constraints

THETA_NAMES = ("log10_tE", "u0", "t0_frac", "log10_fs", "asinh_piEN", "asinh_piEE", "log10_rho")
THETA_LABELS = (r"$\log_{10} t_E$", r"$u_0$", r"$t_0$ (frac)", r"$\log_{10} f_s$",
                r"asinh($\pi_{E,N}/s$)", r"asinh($\pi_{E,E}/s$)", r"$\log_{10}\rho$")
N_THETA = len(THETA_NAMES)


def _u(rng, lo_hi):
    lo, hi = lo_hi
    return float(rng.uniform(lo, hi))


def sample_single(cls: str, pcfg, rng: np.random.Generator, t_start: float,
                  window_days: float) -> dict:
    """Draw point-lens parameters (annual parallax, finite source) for ``cls``."""
    c = pcfg["classes"][cls]
    margin = float(c.get("t0_margin", 0.0))
    t0 = t_start + window_days * rng.uniform(-margin, 1.0 + margin)
    tE = 10.0 ** _u(rng, c["log_tE"])
    u0 = float(rng.uniform(-pcfg["u0_max"], pcfg["u0_max"]))
    piE = 10.0 ** _u(rng, c["log_piE"])
    phi = rng.uniform(0.0, 2.0 * np.pi)
    rho = 10.0 ** _u(rng, c["log_rho"])
    fs = 10.0 ** _u(rng, pcfg["log_fs"])
    return {"t_0": t0, "u_0": u0, "t_E": tE, "pi_E_N": piE * math.cos(phi),
            "pi_E_E": piE * math.sin(phi), "rho": rho, "fs": fs}


def sample_binary(pcfg, rng: np.random.Generator, t_start: float, window_days: float) -> dict:
    """Binary lens: planets (small q) through stellar binaries (q ~ 1), no parallax."""
    b = pcfg["binary"]
    margin = float(b.get("t0_margin", 0.0))
    return {
        "t_0": t_start + window_days * rng.uniform(-margin, 1.0 + margin),
        "u_0": float(rng.uniform(-b["u0_max"], b["u0_max"])),
        "t_E": 10.0 ** _u(rng, b["log_tE"]),
        "s": 10.0 ** _u(rng, b["log_s"]),
        "q": 10.0 ** _u(rng, b["log_q"]),
        "alpha": float(rng.uniform(0.0, 360.0)),
        "rho": 10.0 ** _u(rng, b["log_rho"]),
        "fs": 10.0 ** _u(rng, pcfg["log_fs"]),
    }


# ---------------------------------------------------------------------------
# theta <-> parameter dict
# ---------------------------------------------------------------------------
def params_to_theta(p: dict, t_start: float, window_days: float, s: float) -> np.ndarray:
    return np.array([
        math.log10(p["t_E"]), p["u_0"], (p["t_0"] - t_start) / window_days, math.log10(p["fs"]),
        math.asinh(p["pi_E_N"] / s), math.asinh(p["pi_E_E"] / s), math.log10(p["rho"]),
    ], dtype=np.float64)


def theta_to_physical(theta: np.ndarray, s: float) -> dict:
    """Vectorised: theta [..., 7] -> dict of physical arrays."""
    theta = np.asarray(theta, float)
    piN = s * np.sinh(theta[..., 4])
    piE_ = s * np.sinh(theta[..., 5])
    return {
        "t_E": 10.0 ** theta[..., 0], "u_0": theta[..., 1], "t0_frac": theta[..., 2],
        "fs": 10.0 ** theta[..., 3], "pi_E_N": piN, "pi_E_E": piE_,
        "pi_E": np.hypot(piN, piE_), "rho": 10.0 ** theta[..., 6],
    }


# ---------------------------------------------------------------------------
# sbi prior
# ---------------------------------------------------------------------------
class SingleLensPrior(Distribution):
    """Mixture of single-lens class priors in theta space, with exact density."""

    arg_constraints: dict = {}
    has_rsample = False

    def __init__(self, pcfg, weights: dict, pi_E_scale: float, validate_args=False):
        self.classes = [c for c, w in weights.items() if float(w) > 0]
        w = np.array([float(weights[c]) for c in self.classes])
        self.weights = torch.tensor(w / w.sum(), dtype=torch.float32)
        self.s = float(pi_E_scale)
        self.u0_max = float(pcfg["u0_max"])
        self.log_fs = tuple(float(x) for x in pcfg["log_fs"])
        self.comp = []
        for c in self.classes:
            cc = pcfg["classes"][c]
            m = float(cc.get("t0_margin", 0.0))
            self.comp.append({
                "log_tE": tuple(float(x) for x in cc["log_tE"]),
                "log_piE": tuple(float(x) for x in cc["log_piE"]),
                "log_rho": tuple(float(x) for x in cc["log_rho"]),
                "t0": (-m, 1.0 + m),
            })
        lo = [min(c["log_tE"][0] for c in self.comp), -self.u0_max, min(c["t0"][0] for c in self.comp),
              self.log_fs[0], None, None, min(c["log_rho"][0] for c in self.comp)]
        hi = [max(c["log_tE"][1] for c in self.comp), self.u0_max, max(c["t0"][1] for c in self.comp),
              self.log_fs[1], None, None, max(c["log_rho"][1] for c in self.comp)]
        y_max = math.asinh(10.0 ** max(c["log_piE"][1] for c in self.comp) / self.s)
        lo[4] = lo[5] = -y_max
        hi[4] = hi[5] = y_max
        self.low = torch.tensor(lo, dtype=torch.float32)
        self.high = torch.tensor(hi, dtype=torch.float32)
        super().__init__(batch_shape=torch.Size(), event_shape=torch.Size([N_THETA]),
                         validate_args=validate_args)

    @property
    def support(self):
        return constraints.independent(constraints.interval(self.low, self.high), 1)

    @property
    def mean(self):
        return self.sample((4096,)).mean(0)

    @property
    def variance(self):
        return self.sample((4096,)).var(0)

    def sample(self, sample_shape=torch.Size()):
        shape = torch.Size(sample_shape)
        n = int(np.prod(shape)) if len(shape) else 1
        gen = np.random.default_rng(int(torch.randint(0, 2**62, (1,)).item()))
        k = gen.choice(len(self.classes), size=n, p=self.weights.numpy().astype(float))
        out = np.empty((n, N_THETA))
        for j, c in enumerate(self.comp):
            idx = np.nonzero(k == j)[0]
            m = idx.size
            if m == 0:
                continue
            piE = 10.0 ** gen.uniform(*c["log_piE"], m)
            phi = gen.uniform(0.0, 2.0 * np.pi, m)
            out[idx, 0] = gen.uniform(*c["log_tE"], m)
            out[idx, 1] = gen.uniform(-self.u0_max, self.u0_max, m)
            out[idx, 2] = gen.uniform(*c["t0"], m)
            out[idx, 3] = gen.uniform(*self.log_fs, m)
            out[idx, 4] = np.arcsinh(piE * np.cos(phi) / self.s)
            out[idx, 5] = np.arcsinh(piE * np.sin(phi) / self.s)
            out[idx, 6] = gen.uniform(*c["log_rho"], m)
        t = torch.as_tensor(out, dtype=torch.float32)
        return t.reshape(shape + (N_THETA,)) if len(shape) else t[0]

    def component_log_prob(self, theta: torch.Tensor) -> torch.Tensor:
        """log p_c(theta) for every class c; returns [..., n_classes]."""
        theta = torch.as_tensor(theta, dtype=torch.float64)
        s = self.s
        x, y = s * torch.sinh(theta[..., 4]), s * torch.sinh(theta[..., 5])
        r = torch.sqrt(x ** 2 + y ** 2).clamp_min(1e-300)
        # density of (y_N, y_E): p(piN, piE) |d pi / d y|, with
        # p(piN, piE) = 1 / (2 pi r^2 ln(r_max / r_min)) for log-uniform r and uniform angle
        log_jac = math.log(s) * 2 + torch.log(torch.cosh(theta[..., 4])) + torch.log(torch.cosh(theta[..., 5]))
        common = (-math.log(2 * self.u0_max) - math.log(self.log_fs[1] - self.log_fs[0]))
        inside_common = ((theta[..., 1].abs() <= self.u0_max)
                         & (theta[..., 3] >= self.log_fs[0]) & (theta[..., 3] <= self.log_fs[1]))
        outs = []
        ln10 = math.log(10.0)
        for c in self.comp:
            a, b = c["log_piE"]
            lr = torch.log10(r)
            lp = (common - math.log(c["log_tE"][1] - c["log_tE"][0])
                  - math.log(c["t0"][1] - c["t0"][0])
                  - math.log(c["log_rho"][1] - c["log_rho"][0])
                  - math.log(2 * math.pi) - 2 * torch.log(r) - math.log((b - a) * ln10)
                  + log_jac)
            inside = (inside_common
                      & (theta[..., 0] >= c["log_tE"][0]) & (theta[..., 0] <= c["log_tE"][1])
                      & (theta[..., 2] >= c["t0"][0]) & (theta[..., 2] <= c["t0"][1])
                      & (theta[..., 6] >= c["log_rho"][0]) & (theta[..., 6] <= c["log_rho"][1])
                      & (lr >= a) & (lr <= b))
            outs.append(torch.where(inside, lp, torch.full_like(lp, -math.inf)))
        return torch.stack(outs, dim=-1)

    def log_prob(self, theta):
        comp = self.component_log_prob(theta)
        lw = torch.log(self.weights.to(torch.float64))
        return torch.logsumexp(comp + lw, dim=-1).to(torch.float32)

    def class_posterior(self, theta) -> torch.Tensor:
        """Responsibility of each class component for a theta sample: p(c | theta)."""
        comp = self.component_log_prob(theta) + torch.log(self.weights.to(torch.float64))
        return torch.softmax(comp, dim=-1).to(torch.float32)


def single_lens_prior(cfg, which: str = "train_weights") -> SingleLensPrior:
    return SingleLensPrior(cfg["priors"], cfg["posterior"][which], cfg["posterior"]["pi_E_scale"])

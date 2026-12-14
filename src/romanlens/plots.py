"""Diagnostic figures (matplotlib, Agg backend)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK = "#1f2430"
MUTED = "#6b7280"
GRID = "#e5e7eb"
SERIES = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed", "#0891b2", "#be185d", "#4d7c0f"]


def _style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)


def plot_lightcurve(ax, t, flux, err, mask, title="", model=None, bin_n: int = 0):
    t, flux, err, mask = map(np.asarray, (t, flux, err, mask))
    tt, ff, ee = t[mask], flux[mask], err[mask]
    ax.errorbar(tt, ff, ee, fmt=".", ms=1.5, color=SERIES[0], ecolor="#93c5fd", elinewidth=0.4,
                alpha=0.6, rasterized=True)
    if bin_n > 1 and tt.size > bin_n:
        k = tt.size // bin_n
        tb = tt[: k * bin_n].reshape(k, bin_n).mean(1)
        fb = ff[: k * bin_n].reshape(k, bin_n).mean(1)
        ax.plot(tb, fb, ".", ms=2.5, color=INK)
    if model is not None:
        ax.plot(t, model, "-", color=SERIES[1], lw=1.0)
    ax.set_title(title, fontsize=8, color=INK, loc="left")
    _style(ax)


def save(fig, path: str | Path, dpi: int = 130) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_examples(examples, t_grid_fn, path, ncols: int = 3):
    n = len(examples)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 2.3 * nrows), squeeze=False)
    for ax, ex in zip(axes.ravel(), examples):
        m = ex.meta
        t = t_grid_fn(m) - m["t_start"]
        title = f"{m['source_class']}  mag={m['base_mag']:.1f}"
        if "t_E" in m:
            title += f"  tE={m['t_E']:.3g}d u0={m['u_0']:.2f}"
        if "delta_chi2" in m:
            title += f"  dchi2={m['delta_chi2']:.3g}"
        plot_lightcurve(ax, t, ex.flux, ex.err, ex.mask, title, bin_n=8)
        ax.set_xlabel("days into window", fontsize=7, color=MUTED)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.tight_layout()
    return save(fig, path)

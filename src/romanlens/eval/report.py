"""End-to-end evaluation: detector vs baselines, efficiencies, false-positive
rates at natural event rates, gated posteriors, and a Markdown report.

Thresholds are always chosen on the *validation* non-lensing windows and then
applied to the test split, so reported false-positive rates are honest
out-of-sample numbers (with Poisson 95% upper limits when few or none occur).
"""
from __future__ import annotations

import json
import logging
import time

import numpy as np
import pandas as pd

from ..constants import LENS_CLASSES, NONLENS_CLASSES
from ..dataset import WindowDataset
from ..models.predict import predict_dataset, resolve_device, summary_features
from ..models.transformer import load_detector
from ..posterior import file_sha1
from .baselines import FEATURE_NAMES, MatchedFilter, feature_matrix
from .metrics import (binned_efficiency, rate_per_million, roc_auc, roc_curve, threshold_at_fpr)

log = logging.getLogger(__name__)


def _cached_predictions(model, ds, path, device, detector_sha1: str = ""):
    """Detector outputs on a split, cached; the cache is used only for the same detector."""
    if path.exists():
        z = np.load(path)
        same = "detector_sha1" in z.files and str(z["detector_sha1"]) == detector_sha1
        if same and len(z["probs"]) == len(ds):
            return {k: z[k] for k in z.files if k != "detector_sha1"}
    pred = predict_dataset(model, ds, batch_size=128, device=device)
    np.savez(path, **pred, detector_sha1=np.array(detector_sha1))
    return pred


def _subset(meta: pd.DataFrame, n: int, seed: int) -> np.ndarray:
    idx = np.arange(len(meta))
    if n >= len(idx):
        return idx
    return np.sort(np.random.default_rng(seed).choice(idx, n, replace=False))


def detection_summary(score: np.ndarray, meta: pd.DataFrame, thresholds: dict, pi_real: float,
                      pi_train: float) -> dict:
    y = (meta["label"] > 0).to_numpy()
    cls = meta["source_class"].to_numpy()
    out = {"auc": roc_auc(y, score), "n_lens": int(y.sum()), "n_nonlens": int((~y).sum()), "at_fpr": {}}
    for name, thr in thresholds.items():
        det = score >= thr
        k = int((det & ~y).sum())
        tpr = float(det[y].mean())
        fpr_test = k / max((~y).sum(), 1)
        purity = (tpr * pi_real) / (tpr * pi_real + fpr_test * (1 - pi_real)) if (tpr + fpr_test) > 0 else 0.0
        out["at_fpr"][name] = {
            "threshold": float(thr), "tpr": tpr,
            "false_positives": rate_per_million(k, int((~y).sum())),
            "purity_at_natural_rate": purity,
            "tpr_by_class": {c: float(det[cls == c].mean()) for c in LENS_CLASSES if (cls == c).any()},
            "fpr_by_class": {c: float(det[cls == c].mean()) for c in NONLENS_CLASSES if (cls == c).any()},
        }
    return out


def run_evaluation(cfg) -> dict:
    from ..plots import SERIES, _style, plt, save
    t_start = time.time()
    rep = cfg.path("reports")
    fig_dir = rep / "figures"
    rep.mkdir(parents=True, exist_ok=True)
    ev = cfg["evaluation"]
    device = resolve_device(str(cfg["train"]["device"]))
    det_path = cfg.path("models") / "detector.pt"
    model, ckpt = load_detector(det_path, device)
    det_sha1 = file_sha1(det_path)
    root = cfg.path("datasets")
    val = WindowDataset(root / "val", in_memory=False)
    test = WindowDataset(root / "test", in_memory=False)
    cad = float(cfg["roman"]["cadence_min"]) / 1440.0
    pv = _cached_predictions(model, val, rep / "pred_val.npz", device, det_sha1)
    pt = _cached_predictions(model, test, rep / "pred_test.npz", device, det_sha1)
    s_val, s_test = 1 - pv["probs"][:, 0], 1 - pt["probs"][:, 0]
    y_val = (val.meta["label"] > 0).to_numpy()
    y_test = (test.meta["label"] > 0).to_numpy()
    fprs = [float(f) for f in ev["fpr_targets"]]
    thr = {f"{f:g}": threshold_at_fpr(s_val[~y_val], f) for f in fprs}
    pi_real = float(ev["pi_real"])
    pi_train = float(y_val.mean())
    results = {"detector": detection_summary(s_test, test.meta, thr, pi_real, pi_train),
               "thresholds_from_validation": thr, "pi_real": pi_real, "pi_train": pi_train}
    # 3-class confusion matrix
    pred_cls = pt["probs"].argmax(1)
    lab = test.meta["label"].to_numpy()
    results["confusion_matrix"] = [[int(((lab == i) & (pred_cls == j)).sum()) for j in range(3)] for i in range(3)]
    log.info("detector: AUC %.5f, %s", results["detector"]["auc"],
             {k: round(v["tpr"], 4) for k, v in results["detector"]["at_fpr"].items()})

    # ------------------------------------------------------------------ baselines
    bl = compute_baselines(cfg, val, test)
    iv, it = bl["iv"], bl["it"]
    mf_val, mf_test, rf_val, rf_test = bl["mf_val"], bl["mf_test"], bl["rf_val"], bl["rf_test"]
    yv_s, yt_s = y_val[iv], y_test[it]
    base = {}
    for name, sv, st in (("transformer", s_val[iv], s_test[it]), ("matched_filter_dchi2", mf_val, mf_test),
                         ("random_forest", rf_val, rf_test)):
        th = {f"{f:g}": threshold_at_fpr(sv[~yv_s], f) for f in fprs}
        base[name] = detection_summary(st, test.meta.iloc[it].reset_index(drop=True), th, pi_real, pi_train)
    results["baselines_same_subset"] = base
    results["random_forest_feature_importance"] = dict(zip(FEATURE_NAMES, np.round(bl["rf_importance"], 4).tolist()))

    # ------------------------------------------------------------------ figures
    fig, ax = plt.subplots(figsize=(5, 4))
    for k, (name, sc) in enumerate((("transformer", s_test[it]), ("matched-filter Δχ²", mf_test),
                                    ("random forest", rf_test))):
        fpr, tpr, _ = roc_curve(yt_s, sc)
        ax.plot(np.clip(fpr, 1e-5, 1), tpr, "-", color=SERIES[k], lw=1.4,
                label=f"{name} (AUC {roc_auc(yt_s, sc):.4f})")
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 1)
    ax.set_xlabel("false-positive rate (non-lensing windows)", fontsize=8)
    ax.set_ylabel("detection efficiency", fontsize=8)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.set_title("Test split, same windows for all methods", fontsize=9, loc="left")
    _style(ax)
    save(fig, fig_dir / "roc.png")

    key = "0.001" if "0.001" in thr else list(thr)[0]
    meta_t = test.meta
    lens = y_test
    det_tr = s_test >= thr[key]
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.4))
    panels = [("delta_chi2", np.logspace(np.log10(50), 7, 14), True, "injected signal Δχ²"),
              ("t_E", np.logspace(-2.5, 3, 14), True, "tE [days]"),
              ("u_0", np.linspace(0, 1.5, 11), False, "|u0|"),
              ("base_mag", np.linspace(15.5, 23, 11), False, "baseline AB mag")]
    for ax, (col, bins, logx, xl) in zip(axes, panels):
        for k, cls in enumerate(LENS_CLASSES):
            sel = lens & (meta_t["source_class"] == cls).to_numpy()
            if col not in meta_t or sel.sum() < 20:
                continue
            xv = meta_t.loc[sel, col].to_numpy()
            xv = np.abs(xv) if col == "u_0" else xv
            eff, lo, hi, n = binned_efficiency(xv, det_tr[sel], bins)
            xc = np.sqrt(bins[1:] * bins[:-1]) if logx else 0.5 * (bins[1:] + bins[:-1])
            ok = n >= 5
            ax.plot(xc[ok], eff[ok], "-o", ms=3, color=SERIES[k], label=cls)
            ax.fill_between(xc[ok], lo[ok], hi[ok], color=SERIES[k], alpha=0.12, lw=0)
        if logx:
            ax.set_xscale("log")
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel(xl, fontsize=8)
        _style(ax)
    axes[0].set_ylabel(f"efficiency at FPR={key} (val threshold)", fontsize=8)
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    save(fig, fig_dir / "efficiency.png")

    # ------------------------------------------------------------------ gated posteriors on test windows
    post_path = cfg.path("models") / "posterior.pt"
    if post_path.exists():
        results["gated_posterior"] = _gated_posterior(cfg, test, pt, s_test, thr[key], fig_dir)
    for extra in ("calibration.json", "injection_recovery.json"):
        p = rep / extra
        if p.exists():
            results[extra.replace(".json", "")] = json.loads(p.read_text())
    results["eval_seconds"] = time.time() - t_start
    results["detector_checkpoint"] = {"epoch": int(ckpt.get("epoch", -1)), "val": ckpt.get("val")}
    with open(rep / "metrics.json", "w") as fh:
        json.dump(results, fh, indent=1, default=float)
    write_markdown(cfg, results)
    log.info("evaluation written to %s", rep)
    return results


def compute_baselines(cfg, val=None, test=None) -> dict:
    """Matched-filter and random-forest scores on fixed val/test subsets (cached:
    they do not depend on the transformer, so they can run while it trains)."""
    rep = cfg.path("reports")
    rep.mkdir(parents=True, exist_ok=True)
    cache = rep / "baseline_scores.npz"
    root = cfg.path("datasets")
    val = val if val is not None else WindowDataset(root / "val", in_memory=False)
    test = test if test is not None else WindowDataset(root / "test", in_memory=False)
    nb = int(cfg["evaluation"]["baseline_max_curves"])
    iv, it = _subset(val.meta, nb, 1), _subset(test.meta, nb, 2)
    if cache.exists():
        z = np.load(cache)
        if np.array_equal(z["iv"], iv) and np.array_equal(z["it"], it):
            return {k: z[k] for k in z.files}
    cad = float(cfg["roman"]["cadence_min"]) / 1440.0

    def arrays(ds, idx):
        return (1.0 + ds.dev[idx].astype(np.float32), ds.err[idx].astype(np.float32), np.asarray(ds.mask[idx], bool))

    fv, ev_, mv = arrays(val, iv)
    ft, et, mt = arrays(test, it)
    t0 = time.time()
    mf = MatchedFilter(val.dev.shape[1], cad)
    mf_val, mf_test = mf.score(fv, ev_, mv), mf.score(ft, et, mt)
    log.info("matched filter on %d+%d curves in %.0fs", len(iv), len(it), time.time() - t0)
    t0 = time.time()
    train = WindowDataset(root / "train", in_memory=False)
    itr = _subset(train.meta, min(3 * nb, len(train.meta)), 3)
    ftr, etr, mtr = arrays(train, itr)
    Xtr = feature_matrix(ftr, etr, mtr, cad)
    Xv, Xt = feature_matrix(fv, ev_, mv, cad), feature_matrix(ft, et, mt, cad)
    from sklearn.ensemble import RandomForestClassifier
    rf = RandomForestClassifier(n_estimators=400, min_samples_leaf=2, n_jobs=-1, random_state=0)
    rf.fit(Xtr, (train.meta["label"].to_numpy()[itr] > 0).astype(int))
    out = {"iv": iv, "it": it, "mf_val": mf_val, "mf_test": mf_test,
           "rf_val": rf.predict_proba(Xv)[:, 1], "rf_test": rf.predict_proba(Xt)[:, 1],
           "rf_importance": rf.feature_importances_}
    log.info("random forest on %d features (%d training windows) in %.0fs", Xtr.shape[1], len(itr),
             time.time() - t0)
    np.savez(cache, **out)
    return out


def _gated_posterior(cfg, test, pt, score, thr, fig_dir) -> dict:
    """Posterior for single-lens test windows that the detector flags."""
    from ..physics import physical_summary
    from ..plots import SERIES, _style, plot_lightcurve, plt, save
    from ..posterior import load_posterior, physical_weights, sample_posterior
    from ..priors import single_lens_prior, theta_to_physical
    from .metrics import central_interval_coverage
    s = float(cfg["posterior"]["pi_E_scale"])
    meta = test.meta
    single = test.has_theta
    flagged = np.nonzero(single & (score >= thr))[0]
    idx = flagged[:: max(1, len(flagged) // 1500)][:1500]
    posterior, _ = load_posterior(cfg.path("models") / "posterior.pt")
    prior = single_lens_prior(cfg, "train_weights")
    x = summary_features({k: pt[k][idx] for k in ("embedding", "theta_mu", "theta_logvar")})
    samp = sample_posterior(posterior, prior, x, 1000)
    truth = test.theta[idx]
    cov = central_interval_coverage(samp, truth, [0.5, 0.9])
    out = {"n_flagged_single": int(len(flagged)), "n_evaluated": int(len(idx)),
           "coverage_50": cov[0].round(3).tolist(), "coverage_90": cov[1].round(3).tolist(),
           "note": "test-split windows from the classifier dataset (mixture of class priors), gated by the detector"}
    # example posteriors: one stellar, one black hole, one free-floating planet
    rng = np.random.default_rng(0)
    w = physical_weights(cfg, samp)
    cad = float(cfg["roman"]["cadence_min"]) / 1440.0
    picks = []
    for cls in ("stellar", "bh", "ffp"):
        cand = [j for j, i in enumerate(idx) if meta["source_class"].iloc[i] == cls]
        if cand:
            picks.append(cand[0])
    if picks:
        fig, axes = plt.subplots(len(picks), 3, figsize=(14, 3.1 * len(picks)), squeeze=False)
        rows = []
        for r, j in enumerate(picks):
            i = idx[j]
            m = meta.iloc[i]
            ph = theta_to_physical(samp[j], s)
            summ = physical_summary(ph["t_E"], ph["pi_E"], ph["rho"], w[j], rng, cfg["physics"])
            rows.append({"source_class": m["source_class"], "t_E_true": m["t_E"],
                         "pi_E_true": float(np.hypot(m["pi_E_N"], m["pi_E_E"])), **summ})
            L = test.dev.shape[1]
            t = (np.arange(L) + 0.5) * cad
            plot_lightcurve(axes[r, 0], t, 1 + test.dev[i].astype(np.float32), test.err[i].astype(np.float32),
                            np.asarray(test.mask[i], bool),
                            f"{m['source_class']}: tE={m['t_E']:.3g} d, |piE|={np.hypot(m['pi_E_N'], m['pi_E_E']):.3g}, "
                            f"P(lens)={score[i]:.3f}", bin_n=8)
            ax = axes[r, 1]
            ax.scatter(np.log10(ph["t_E"]), np.log10(ph["pi_E"]), s=2, alpha=0.3, color=SERIES[0])
            ax.plot(np.log10(m["t_E"]), np.log10(np.hypot(m["pi_E_N"], m["pi_E_E"])), "*", ms=12, color=SERIES[1])
            ax.set_xlabel("log10 tE [d]", fontsize=8); ax.set_ylabel("log10 |piE|", fontsize=8)
            _style(ax)
            ax = axes[r, 2]
            from ..physics import lens_quantities
            q = lens_quantities(ph["t_E"], ph["pi_E"], rng, cfg["physics"])
            ax.hist(np.log10(q["mass_msun"]), bins=40, weights=w[j], color=SERIES[2], alpha=0.85)
            ax.set_xlabel("log10 lens mass [M_sun] (physical prior)", fontsize=8)
            ax.set_title(f"P(M>{cfg['physics']['bh_mass_msun']} Msun)={summ['p_bh_mass']:.2f}, "
                         f"R_E={summ['R_E_au_p50']:.2g} AU", fontsize=8, loc="left")
            _style(ax)
        fig.tight_layout()
        save(fig, fig_dir / "example_posteriors.png")
        out["examples"] = rows
    return out


def _fmt(x, nd=4):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{nd}g}"
    return str(x)


def write_markdown(cfg, r: dict) -> None:
    rep = cfg.path("reports")
    L = ["# romanlens evaluation report", "",
         "Generated by `romanlens evaluate`. Thresholds are set on validation non-lensing windows "
         "and applied to the held-out test split (different TESS stars and detectors).", ""]
    d = r["detector"]
    L += ["## Detection (transformer, full test split)", "",
          f"ROC AUC (lens vs not): **{d['auc']:.5f}** on {d['n_lens']} lensing and {d['n_nonlens']} non-lensing windows.", "",
          "| target FPR | efficiency | false positives (per million, 95% UL) | purity at natural rate |",
          "|---|---|---|---|"]
    for k, v in d["at_fpr"].items():
        fp = v["false_positives"]
        L.append(f"| {k} | {v['tpr']:.4f} | {fp['count']} / {fp['n']} ({fp['per_million']:.0f}, <{fp['per_million_95ul']:.0f}) "
                 f"| {v['purity_at_natural_rate']:.2e} |")
    L += ["", f"Natural rate assumed: {r['pi_real']:.0e} lensing events per star per season window.", ""]
    k1 = "0.001" if "0.001" in d["at_fpr"] else list(d["at_fpr"])[0]
    v = d["at_fpr"][k1]
    L += [f"Efficiency by lensing class at FPR={k1}: " +
          ", ".join(f"{c} {x:.3f}" for c, x in v["tpr_by_class"].items()) + ".", "",
          f"False-positive rate by non-lensing class at FPR={k1}: " +
          ", ".join(f"{c} {x:.4f}" for c, x in v["fpr_by_class"].items()) + ".", ""]
    L += ["## Baselines (same test windows)", "", "| method | AUC | eff. @1e-2 | eff. @1e-3 |", "|---|---|---|---|"]
    for name, b in r["baselines_same_subset"].items():
        a = b["at_fpr"]
        L.append(f"| {name} | {b['auc']:.5f} | {a.get('0.01', {}).get('tpr', float('nan')):.4f} | "
                 f"{a.get('0.001', {}).get('tpr', float('nan')):.4f} |")
    L += ["", "![ROC](figures/roc.png)", "", "![efficiency](figures/efficiency.png)", ""]
    if "injection_recovery" in r:
        ir = r["injection_recovery"]
        L += ["## Injection-recovery (MulensModel fits)", "",
              f"{ir['n']} stellar events: median |tE error| {100 * ir['median_abs_frac_err_tE']:.2f}%, "
              f"{100 * ir['frac_tE_within_10pct']:.0f}% within 10%; median |du0| {ir['median_abs_du0']:.4f}; "
              f"median |dpiE| {ir['median_abs_dpiE']:.4f}; median |dfs| {ir['median_abs_dfs']:.4f}. "
              f"chi2/dof at the truth: {ir['median_chi2_true_per_dof_quiet_stars']:.3f} (quiet stars), "
              f"{ir['median_chi2_true_per_dof_all']:.3f} (all). Median chi2(truth) - chi2(best): "
              f"{ir['median_dchi2_true_minus_best']:.2f}.", ""]
        if "by_tE_bin" in ir:
            L += ["| tE bin [d] (quiet stars) | n | median abs tE error | median abs piE error | median chi2(truth)-chi2(best) |",
                  "|---|---|---|---|---|"]
            for b, v in sorted(ir["by_tE_bin"].items(), key=lambda kv: float(kv[0].strip("([").split(",")[0])):
                L.append(f"| {b} | {v['n']} | {100 * v['median_abs_frac_err_tE']:.1f}% | {v['median_abs_dpiE']:.3f} | "
                         f"{v['median_dchi2_true_minus_best']:.2f} |")
            L += [""]
        L += ["![recovery](figures/injection_recovery.png)", ""]
    if "calibration" in r:
        c = r["calibration"]
        L += ["## Posterior calibration (sbi NPE, held-out simulations)", "",
              "| parameter | 50% | 68% | 90% | 95% | contraction |", "|---|---|---|---|---|---|"]
        for name, cv in c["coverage"].items():
            L.append(f"| {name} | " + " | ".join(f"{cv[str(lv)]:.3f}" for lv in c["levels"]) +
                     f" | {c['contraction'][name]:.3f} |")
        cm = c["coverage_log10_mass"]
        L.append("| log10 mass | " + " | ".join(f"{cm[str(lv)]:.3f}" for lv in c["levels"]) + " | - |")
        b = c["bh_flag"]
        L += ["", f"Black-hole flag (tE>120 d, piE<0.08): AUC {_fmt(b['auc_injected_bh_vs_rest_train_prior'])} "
              f"for injected black holes vs other classes; precision {_fmt(b['precision_at_p>0.5'])}, "
              f"recall {_fmt(b['recall_at_p>0.5'])} at P>0.5.", "",
              "![coverage](figures/posterior_coverage.png)", "", "![sbc](figures/posterior_sbc.png)", "",
              "![recovery](figures/posterior_recovery.png)", "", "![piE and mass](figures/posterior_piE_mass.png)", ""]
    if "gated_posterior" in r:
        g = r["gated_posterior"]
        L += ["## Posteriors behind the detector gate", "",
              f"{g['n_evaluated']} flagged single-lens test windows; 90% coverage per theta component: "
              f"{g['coverage_90']}.", "", "![examples](figures/example_posteriors.png)", ""]
    (rep / "REPORT.md").write_text("\n".join(L), encoding="utf-8")

"""Train the 1D transformer detector.

Loss = class-weighted cross-entropy over (none, single lens, binary lens)
     + ``aux_weight`` x Gaussian negative log-likelihood of the standardised
       inference vector theta, on single-lens examples only (non-lensing
       examples have no parameters, so their term is masked out).

The auxiliary head is the interim "Gaussian posterior" of the handoff; its main
job is to force the shared embedding to carry parameter information, which the
sbi normalizing flow then turns into a proper posterior (posterior.py).
"""
from __future__ import annotations

import json
import logging
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import save_config
from .dataset import WindowDataset
from .eval.metrics import roc_auc, tpr_at_fpr
from .models.predict import resolve_device
from .models.transformer import build_model, gaussian_nll

log = logging.getLogger(__name__)


def _lr_lambda(warmup: int, total: int):
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        p = min((step - warmup) / max(total - warmup, 1), 1.0)
        return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * p))
    return f


def _batch_to(batch: dict, device) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def _losses(out: dict, b: dict, class_w: torch.Tensor, aux_weight: float):
    l_cls = F.cross_entropy(out["logits"], b["label"], weight=class_w)
    has = b["has_theta"]
    if has.any():
        l_aux = gaussian_nll(out["theta_mu"][has], out["theta_logvar"][has], b["theta"][has]).mean()
    else:
        l_aux = torch.zeros((), device=l_cls.device)
    return l_cls + aux_weight * l_aux, l_cls, l_aux


@torch.no_grad()
def evaluate_loader(model, loader, class_w, aux_weight, device) -> dict:
    model.eval()
    tot = cls = aux = 0.0
    n = 0
    probs, labels = [], []
    for batch in loader:
        b = _batch_to(batch, device)
        out = model(b["flux"], b["err"], b["mask"])
        l, lc, la = _losses(out, b, class_w, aux_weight)
        k = b["label"].shape[0]
        tot += l.item() * k; cls += lc.item() * k; aux += la.item() * k; n += k
        probs.append(torch.softmax(out["logits"], -1).cpu().numpy())
        labels.append(b["label"].cpu().numpy())
    p = np.concatenate(probs)
    y = np.concatenate(labels)
    p_lens = 1.0 - p[:, 0]
    is_lens = y > 0
    return {"loss": tot / n, "loss_cls": cls / n, "loss_aux": aux / n,
            "acc": float((p.argmax(1) == y).mean()),
            "auc": roc_auc(is_lens, p_lens),
            "tpr_at_fpr_1e-2": tpr_at_fpr(is_lens, p_lens, 1e-2)}


def train_detector(cfg) -> dict:
    t_cfg = cfg["train"]
    # train.seed (initial weights, batch order) defaults to the data seed; set it to repeat a run
    # on the same data with a different initialisation.
    t_seed = int(cfg["seed"]) if t_cfg.get("seed") is None else int(t_cfg["seed"])
    torch.manual_seed(t_seed)
    np.random.seed(t_seed % (2**32))
    if int(t_cfg.get("num_threads", 0)) > 0:
        torch.set_num_threads(int(t_cfg["num_threads"]))
    device = resolve_device(str(t_cfg["device"]))
    root = cfg.path("datasets")
    train_ds = WindowDataset(root / "train")
    val_ds = WindowDataset(root / "val", theta_mean=train_ds.theta_mean, theta_std=train_ds.theta_std)
    n_cells = train_ds.dev.shape[1]
    model = build_model(cfg, n_cells).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log.info("detector: %d parameters, %d train / %d val windows, device %s", n_params, len(train_ds),
             len(val_ds), device)

    counts = np.bincount(train_ds.labels, minlength=int(cfg["model"]["n_classes"])).astype(float)
    class_w = torch.tensor(counts.sum() / (len(counts) * np.maximum(counts, 1)), dtype=torch.float32,
                           device=device)
    bs = int(t_cfg["batch_size"])
    g = torch.Generator().manual_seed(t_seed)
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, drop_last=True, generator=g)
    val_loader = DataLoader(val_ds, batch_size=2 * bs, shuffle=False)
    opt = torch.optim.AdamW(model.parameters(), lr=float(t_cfg["lr"]),
                            weight_decay=float(t_cfg["weight_decay"]))
    epochs = int(t_cfg["epochs"])
    total = epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda(int(t_cfg["warmup_steps"]), total))
    aux_w = float(t_cfg["aux_weight"])

    out_dir = cfg.path("models")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "detector.pt"
    best, bad, history = math.inf, 0, []
    t_start = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        run = run_c = run_a = 0.0
        skipped = 0
        t_ep = time.time()
        for step, batch in enumerate(train_loader, 1):
            b = _batch_to(batch, device)
            out = model(b["flux"], b["err"], b["mask"])
            loss, lc, la = _losses(out, b, class_w, aux_w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not (torch.isfinite(loss) and torch.isfinite(gnorm)):
                # A transient GPU fault (or a real blow-up) must not reach the weights. Skip the
                # update; a few skips are tolerable, a steady stream means real divergence.
                skipped += 1
                log.warning("epoch %d step %d: non-finite loss/grad, update skipped (%d this epoch)",
                            epoch, step, skipped)
                if skipped > max(5, len(train_loader) // 100):
                    raise RuntimeError(f"{skipped} non-finite steps in epoch {epoch}; training diverged "
                                       "or the GPU is still producing bad results")
                sched.step()
                continue
            opt.step()
            sched.step()
            run += loss.item(); run_c += lc.item(); run_a += la.item()
            if step % 100 == 0:
                rate = step / (time.time() - t_ep)
                log.info("epoch %d step %d/%d loss %.4f (cls %.4f aux %.4f) %.1f it/s, epoch eta %.0fs",
                         epoch, step, len(train_loader), run / step, run_c / step, run_a / step, rate,
                         (len(train_loader) - step) / max(rate, 1e-9))
        val = evaluate_loader(model, val_loader, class_w, aux_w, device)
        rec = {"epoch": epoch, "train_loss": run / len(train_loader), "train_cls": run_c / len(train_loader),
               "train_aux": run_a / len(train_loader), **{f"val_{k}": v for k, v in val.items()},
               "lr": sched.get_last_lr()[0], "seconds": time.time() - t_ep, "skipped_steps": skipped}
        history.append(rec)
        log.info("epoch %d: train %.4f | val loss %.4f cls %.4f aux %.4f acc %.4f auc %.5f tpr@1e-2 %.4f (%.0fs)",
                 epoch, rec["train_loss"], val["loss"], val["loss_cls"], val["loss_aux"], val["acc"],
                 val["auc"], val["tpr_at_fpr_1e-2"], rec["seconds"])
        if val["loss"] < best - 1e-4:
            best, bad = val["loss"], 0
            torch.save({"state_dict": model.state_dict(), "hparams": model.hparams,
                        "theta_mean": train_ds.theta_mean, "theta_std": train_ds.theta_std,
                        "class_weights": class_w.cpu().numpy(), "epoch": epoch, "val": val,
                        "config": cfg.to_dict()}, ckpt_path)
        else:
            bad += 1
            if bad >= int(t_cfg["patience"]):
                log.info("early stopping after epoch %d (best val loss %.4f)", epoch, best)
                break
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt["history"] = history
    ckpt["train_seconds"] = time.time() - t_start
    ckpt["train_seed"] = t_seed
    torch.save(ckpt, ckpt_path)
    rep = cfg.path("reports")
    rep.mkdir(parents=True, exist_ok=True)
    with open(rep / "train_history.json", "w") as fh:
        json.dump(history, fh, indent=1)
    save_config(cfg, out_dir / "config_used.yaml")
    _plot_history(history, rep / "figures" / "train_history.png")
    log.info("training done in %.0fs; best epoch %d", time.time() - t_start, ckpt["epoch"])
    return ckpt


def _plot_history(history, path):
    from .plots import SERIES, _style, plt, save
    ep = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3))
    axes[0].plot(ep, [h["train_loss"] for h in history], "-o", ms=3, color=SERIES[0], label="train")
    axes[0].plot(ep, [h["val_loss"] for h in history], "-o", ms=3, color=SERIES[1], label="validation")
    axes[0].set_title("total loss", fontsize=9, loc="left")
    axes[0].legend(fontsize=8, frameon=False)
    axes[1].plot(ep, [h["val_auc"] for h in history], "-o", ms=3, color=SERIES[2])
    axes[1].set_title("validation ROC AUC (lens vs not)", fontsize=9, loc="left")
    axes[2].plot(ep, [h["val_tpr_at_fpr_1e-2"] for h in history], "-o", ms=3, color=SERIES[3])
    axes[2].set_title("validation TPR at FPR = 1%", fontsize=9, loc="left")
    for ax in axes:
        _style(ax)
        ax.set_xlabel("epoch", fontsize=8)
    fig.tight_layout()
    save(fig, path)

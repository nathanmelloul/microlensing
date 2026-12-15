"""Named, frozen data sets and the training runs made on them.

A *set* holds every simulated window one pipeline run needs. It is generated once (all of the
CPU-bound simulation) and afterwards only read::

    data/sets/<set_id>/
        manifest.json         seed, sizes, timings, the data-defining config, background fingerprint
        train/ val/ test/     detector windows (layout in dataset.py)
        sbi/ sbi_test/        single-lens windows for the posterior, stored as light curves, so
                              any detector encodes them in seconds instead of re-simulating

``romanlens dataset --new`` draws a fresh seed every time; ``--seed N`` recreates a set exactly,
because every window is seeded by (seed, split, index). Background stars keep their fixed
train / test split (it lives in the background bank), so new sets never mix test stars into
training.

A *run* is one detector (plus, optionally, its posterior and evaluation) trained on a set::

    runs/<set_id>/<run>/
        run.json              environment (device, torch / HIP, amdgpu cwsr, GPU env vars,
                              attention path), seeds, timings, skipped steps, metrics, errors
        models/ reports/ sbi/

``romanlens compare --data <set_id>`` scores every run on the set's validation and test windows
on the CPU and tabulates them against a reference run.
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import platform
import re
import secrets
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from .config import PROJECT_ROOT, Config
from .dataset import SBI_SPLITS, detector_split, sbi_split

log = logging.getLogger(__name__)

DETECTOR_SPLITS = ("train", "val", "test")
ALL_SPLITS = DETECTOR_SPLITS + tuple(s for s, _, _ in SBI_SPLITS)
# Config sections that define the simulated data. A run on a set always uses the set's values.
DATA_SECTIONS = ("tess", "roman", "simulation", "priors", "impostors")
POSTERIOR_DATA_KEYS = ("n_sims", "n_test_sims", "train_weights", "pi_E_scale")
ENV_PREFIXES = ("HSA_", "HIP_", "ROCM_", "AMD_", "MIOPEN_", "PYTORCH_", "OMP_", "GPU_", "CUDA_VISIBLE")
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def sets_root(cfg) -> Path:
    return cfg.path("sets")


def runs_root(cfg) -> Path:
    return cfg.path("runs")


def _check_name(name: str, what: str) -> str:
    if not _NAME.match(name):
        raise ValueError(f"{what} name {name!r}: use letters, digits, '.', '_' or '-'")
    return name


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def write_json(path: Path, obj: dict) -> None:
    tmp = Path(path).with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=_json_default))
    tmp.replace(path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def _sha1(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_state() -> dict:
    def git(*args):
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True).stdout
    try:
        diff = git("diff", "HEAD", "--", "src", "configs")
        return {"commit": git("rev-parse", "--short", "HEAD").strip(), "uncommitted_changes": bool(diff),
                "diff_sha1": hashlib.sha1(diff.encode()).hexdigest()[:12] if diff else None}
    except OSError:
        return {}


def data_config(cfg) -> dict:
    d = cfg.to_dict()
    out = {k: d[k] for k in DATA_SECTIONS if k in d}
    out["posterior"] = {k: d["posterior"][k] for k in POSTERIOR_DATA_KEYS}
    return out


def _du(path: Path) -> int:
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())


# ---------------------------------------------------------------------------
# sets
# ---------------------------------------------------------------------------
def set_dir(cfg, set_id: str) -> Path:
    return sets_root(cfg) / set_id


def load_manifest(cfg, set_id: str) -> dict:
    p = set_dir(cfg, set_id) / "manifest.json"
    if not p.exists():
        have = ", ".join(s["set_id"] for s in list_sets(cfg)) or "none yet"
        raise FileNotFoundError(f"no data set {set_id!r} in {sets_root(cfg)} (sets: {have})")
    return read_json(p)


def _fill_set(cfg, d: Path, manifest: dict, workers: int) -> dict:
    """Simulate every split of the set that is not on disk yet; mark the set complete."""
    c = Config(copy.deepcopy(cfg.to_dict()))
    c["seed"] = int(manifest["seed"])
    for k, v in manifest["config"].items():          # always simulate with the set's own settings
        if k == "posterior":
            c["posterior"].update(copy.deepcopy(v))
        else:
            c[k] = copy.deepcopy(v)
    for split in ALL_SPLITS:
        if (d / split / "info.json").exists():
            continue
        if split in DETECTOR_SPLITS:
            detector_split(c, split, d / split, workers)
        else:
            seed_split, bank_split, n_key = next(s for s in SBI_SPLITS if s[0] == split)
            sbi_split(c, seed_split, bank_split, int(c["posterior"][n_key]), d / split, workers)
        info = read_json(d / split / "info.json")
        manifest["splits"][split] = {"n": info["n"], "seconds": round(info["seconds"], 1)}
        write_json(d / "manifest.json", manifest)
    manifest["status"] = "complete"
    manifest["bytes"] = _du(d)
    manifest["completed"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    write_json(d / "manifest.json", manifest)
    log.info("data set %s complete: %s, %.2f GB", manifest["set_id"],
             {k: v["n"] for k, v in manifest["splits"].items()}, manifest["bytes"] / 1e9)
    return manifest


def _new_manifest(cfg, set_id: str, seed: int, origin: str) -> dict:
    bank = cfg.path("backgrounds") / "stars.parquet"
    return {"set_id": set_id, "seed": int(seed), "origin": origin, "status": "incomplete",
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "splits": {},
            "backgrounds": {"path": str(cfg.path("backgrounds")),
                            "stars_parquet_sha1": _sha1(bank) if bank.exists() else None},
            "git": git_state(), "config": data_config(cfg)}


def create_set(cfg, seed: int | None = None, name: str | None = None, workers: int | None = None) -> Path:
    """Simulate a new set. No seed: a fresh random one. An unfinished set of that name resumes."""
    workers = workers or int(cfg["simulation"]["workers"]) or os.cpu_count() or 1
    if name and (set_dir(cfg, name) / "manifest.json").exists():
        m = read_json(set_dir(cfg, name) / "manifest.json")
        if m["status"] == "complete":
            raise FileExistsError(f"data set {name!r} already exists and is complete")
        if seed is not None and int(seed) != int(m["seed"]):
            raise ValueError(f"unfinished set {name!r} has seed {m['seed']}, not {seed}")
        log.info("resuming unfinished data set %s (seed %d)", name, m["seed"])
        _fill_set(cfg, set_dir(cfg, name), m, workers)
        return set_dir(cfg, name)
    seed = secrets.randbits(32) if seed is None else int(seed)
    set_id = _check_name(name or f"{time.strftime('%Y%m%d-%H%M')}-s{seed}", "set")
    d = set_dir(cfg, set_id)
    if d.exists():
        raise FileExistsError(f"{d} already exists")
    d.mkdir(parents=True)
    m = _new_manifest(cfg, set_id, seed, "generated")
    write_json(d / "manifest.json", m)
    log.info("new data set %s (seed %d) in %s", set_id, seed, d)
    _fill_set(cfg, d, m, workers)
    return d


def register_set(cfg, name: str, workers: int | None = None) -> Path:
    """Turn the default datasets folder (``paths.datasets``) into a named set.

    The split folders move into ``data/sets/<name>/`` and ``paths.datasets`` becomes a symlink
    to the set, so commands without ``--data`` keep reading the same files. The posterior
    simulations are then generated into the set with the same seed.
    """
    workers = workers or int(cfg["simulation"]["workers"]) or os.cpu_count() or 1
    _check_name(name, "set")
    src = cfg.path("datasets")
    d = set_dir(cfg, name)
    if (d / "manifest.json").exists():
        m = read_json(d / "manifest.json")
        if m["status"] == "complete":
            raise FileExistsError(f"data set {name!r} is already registered and complete")
        log.info("resuming registration of %s", name)
        _fill_set(cfg, d, m, workers)
        return d
    if src.is_symlink():
        raise ValueError(f"{src} is already a link to {os.readlink(src)}; it was registered before")
    missing = [s for s in DETECTOR_SPLITS if not (src / s / "info.json").exists()]
    if missing:
        raise FileNotFoundError(f"{src} has no complete {missing} split(s) to register")
    for s in DETECTOR_SPLITS:
        meta_seed = _split_seed(src / s)
        if meta_seed is not None and meta_seed != int(cfg["seed"]):
            raise ValueError(f"{src / s} was made with seed {meta_seed}, config has {cfg['seed']}")
    d.mkdir(parents=True)
    m = _new_manifest(cfg, name, int(cfg["seed"]), "registered")
    m["registered_from"] = str(src)
    for s in DETECTOR_SPLITS:
        shutil.move(str(src / s), str(d / s))
        info = read_json(d / s / "info.json")
        m["splits"][s] = {"n": info["n"], "seconds": round(info["seconds"], 1)}
    write_json(d / "manifest.json", m)
    if not any(src.iterdir()):
        src.rmdir()
        src.symlink_to(os.path.relpath(d, src.parent))
    else:   # something else lives there: link the splits one by one
        for s in DETECTOR_SPLITS:
            (src / s).symlink_to(os.path.relpath(d / s, src))
    log.info("registered %s as data set %s (seed %d); %s now links to it", src, name, m["seed"], src)
    _fill_set(cfg, d, m, workers)
    return d


def _split_seed(split_dir: Path) -> int | None:
    import pandas as pd
    try:
        s = pd.read_parquet(split_dir / "meta.parquet", columns=["seed"])["seed"]
        return int(s.iloc[0]) if len(s) else None
    except Exception:   # noqa: BLE001  (older files without a seed column)
        return None


def list_sets(cfg) -> list[dict]:
    root = sets_root(cfg)
    if not root.exists():
        return []
    out = []
    for p in sorted(root.glob("*/manifest.json")):
        m = read_json(p)
        m["runs"] = list_runs(cfg, m["set_id"])
        out.append(m)
    return out


def apply_set(cfg, set_id: str, run: str | None = None) -> Config:
    """Config for working on a set (and optionally a run): paths, data seed, data config."""
    m = load_manifest(cfg, set_id)
    if m["status"] != "complete":
        raise RuntimeError(f"data set {set_id!r} is unfinished; resume it with "
                           f"`romanlens dataset --new --name {set_id}`")
    c = Config(copy.deepcopy(cfg.to_dict()))
    want = m["config"]
    changed = [k for k in DATA_SECTIONS if k in want and c.to_dict().get(k) != want[k]]
    changed += [f"posterior.{k}" for k in POSTERIOR_DATA_KEYS if c["posterior"][k] != want["posterior"][k]]
    if changed:
        log.warning("data set %s was simulated with different %s settings than the current config; "
                    "using the set's settings", set_id, ", ".join(changed))
    for k in DATA_SECTIONS:
        if k in want:
            c[k] = copy.deepcopy(want[k])
    for k in POSTERIOR_DATA_KEYS:
        c["posterior"][k] = copy.deepcopy(want["posterior"][k])
    c["seed"] = int(m["seed"])
    c["paths"]["datasets"] = str(set_dir(cfg, set_id))
    if run is not None:
        rd = run_dir(cfg, set_id, _check_name(run, "run"))
        c["paths"]["models"] = str(rd / "models")
        c["paths"]["reports"] = str(rd / "reports")
        c["paths"]["sbi"] = str(rd / "sbi")
    return c


# ---------------------------------------------------------------------------
# runs
# ---------------------------------------------------------------------------
def run_dir(cfg, set_id: str, run: str) -> Path:
    return runs_root(cfg) / set_id / run


def list_runs(cfg, set_id: str) -> list[dict]:
    root = runs_root(cfg) / set_id
    if not root.exists():
        return []
    runs = [read_json(p) for p in root.glob("*/run.json")]
    return sorted(runs, key=lambda r: r.get("created", ""))


def environment(device) -> dict:
    import torch
    from .models.transformer import attention_path
    device = torch.device(device)
    env = {"device": str(device), "python": platform.python_version(), "torch": torch.__version__,
           "hip": torch.version.hip, "cuda": torch.version.cuda, "kernel": platform.release(),
           "torch_threads": torch.get_num_threads(), "attention": attention_path(device)}
    if device.type == "cuda" and torch.cuda.is_available():
        p = torch.cuda.get_device_properties(device)
        env.update(gpu=p.name, gpu_arch=getattr(p, "gcnArchName", None), warp_size=getattr(p, "warp_size", None),
                   gpu_memory_gb=round(p.total_memory / 1e9, 2))
    cwsr = Path("/sys/module/amdgpu/parameters/cwsr_enable")
    env["amdgpu_cwsr_enable"] = cwsr.read_text().strip() if cwsr.exists() else None
    env["env"] = {k: v for k, v in sorted(os.environ.items()) if k.startswith(ENV_PREFIXES)}
    return env


def start_run(cfg, set_id: str, run: str, device) -> Path:
    """Create the run folder and its manifest before training. Refuses to overwrite a detector."""
    rd = run_dir(cfg, set_id, run)
    if (rd / "models" / "detector.pt").exists():
        raise FileExistsError(f"run {set_id}/{run} already has a detector; pick another --run name "
                              f"or delete {rd}")
    rd.mkdir(parents=True, exist_ok=True)
    t = cfg["train"]
    rec = {"set_id": set_id, "run": run, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "status": "training",
           "data_seed": int(cfg["seed"]), "train_seed": int(cfg["seed"]) if t.get("seed") is None else int(t["seed"]),
           "environment": environment(device), "git": git_state(),
           "model": cfg.to_dict()["model"], "train": cfg.to_dict()["train"]}
    write_json(rd / "run.json", rec)
    return rd


def update_run(cfg, set_id: str, run: str, **fields) -> dict:
    p = run_dir(cfg, set_id, run) / "run.json"
    rec = read_json(p) if p.exists() else {"set_id": set_id, "run": run,
                                             "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    rec.update(fields)
    write_json(p, rec)
    return rec


def training_summary(ckpt: dict) -> dict:
    h = ckpt.get("history", [])
    secs = [r["seconds"] for r in h]
    return {"best_epoch": int(ckpt.get("epoch", -1)), "epochs_run": len(h),
            "seconds": round(float(ckpt.get("train_seconds", sum(secs))), 1),
            "mean_epoch_seconds": round(float(np.mean(secs)), 1) if secs else None,
            "skipped_steps": int(sum(r.get("skipped_steps", 0) for r in h)),
            "best_val": {k: float(v) for k, v in (ckpt.get("val") or {}).items()}}


def import_run(cfg, set_id: str, run: str, models_dir: Path, reports_dir: Path | None = None,
               log_file: Path | None = None, **fields) -> Path:
    """Attach a detector trained elsewhere on this set's data (e.g. an archived run) as a run."""
    import torch
    load_manifest(cfg, set_id)
    rd = run_dir(cfg, set_id, _check_name(run, "run"))
    if (rd / "models" / "detector.pt").exists():
        raise FileExistsError(f"run {set_id}/{run} already exists")
    (rd / "models").mkdir(parents=True, exist_ok=True)
    for f in Path(models_dir).iterdir():
        if f.is_file():
            shutil.copy2(f, rd / "models" / f.name)
    if reports_dir is not None and Path(reports_dir).exists():
        shutil.copytree(reports_dir, rd / "reports", dirs_exist_ok=True)
    if log_file is not None and Path(log_file).exists():
        shutil.copy2(log_file, rd / "train.log")
    ckpt = torch.load(rd / "models" / "detector.pt", map_location="cpu", weights_only=False)
    if "history" not in ckpt and (rd / "reports" / "train_history.json").exists():
        ckpt["history"] = read_json(rd / "reports" / "train_history.json")
    rec = {"set_id": set_id, "run": run, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "status": "trained",
           "imported_from": str(models_dir), "data_seed": int(load_manifest(cfg, set_id)["seed"]),
           "model": ckpt.get("config", {}).get("model"), "train": ckpt.get("config", {}).get("train"),
           "training": training_summary(ckpt)}
    rec.update(fields)
    write_json(rd / "run.json", rec)
    return rd


# ---------------------------------------------------------------------------
# comparison
# ---------------------------------------------------------------------------
def _run_predictions(model_path: Path, ds, cache: Path) -> np.ndarray:
    """P(class) on a split, computed on the CPU (a neutral judge for GPU-trained detectors)."""
    from .models.predict import predict_dataset
    from .models.transformer import load_detector
    sha = _sha1(model_path)
    if cache.exists():
        z = np.load(cache)
        if str(z["detector_sha1"]) == sha and len(z["probs"]) == len(ds):
            return z["probs"]
    model, _ = load_detector(model_path, "cpu")
    probs = predict_dataset(model, ds, batch_size=256, device="cpu")["probs"]
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, probs=probs, detector_sha1=np.array(sha))
    return probs


def compare_runs(cfg, set_id: str, ref: str | None = None) -> "pd.DataFrame":
    """Score every run of a set on its val / test windows (CPU) and compare with a reference run.

    Thresholds are set on validation non-lensing windows (FPR 1% and 0.1%) and applied to test,
    as in the evaluation stage. Agreement columns compare each run's test outputs with the
    reference run's: mean / max |delta P(lens)|, and the fraction of test windows whose
    detection decision at FPR 1% differs.
    """
    import pandas as pd
    import torch
    from .dataset import WindowDataset
    from .eval.metrics import roc_auc, threshold_at_fpr
    from .models.transformer import set_attention_mode
    set_attention_mode("stock")                       # CPU scoring: torch's own layer
    torch.set_num_threads(min(torch.get_num_threads(), 6))
    c = apply_set(cfg, set_id)
    d = set_dir(cfg, set_id)
    val = WindowDataset(d / "val", in_memory=False)
    test = WindowDataset(d / "test", in_memory=False)
    yv, yt = val.labels > 0, test.labels > 0
    runs = [r for r in list_runs(c, set_id)
            if (run_dir(c, set_id, r["run"]) / "models" / "detector.pt").exists()]
    if not runs:
        raise RuntimeError(f"no trained runs on data set {set_id}")
    names = [r["run"] for r in runs]
    ref = ref or ("cpu-archive" if "cpu-archive" in names else names[0])
    if ref not in names:
        raise ValueError(f"reference run {ref!r} not among {names}")
    scores, rows = {}, []
    for r in runs:
        rd = run_dir(c, set_id, r["run"])
        mp = rd / "models" / "detector.pt"
        log.info("scoring %s/%s on the CPU", set_id, r["run"])
        pv = _run_predictions(mp, val, rd / "reports" / "compare_val.npz")
        pt = _run_predictions(mp, test, rd / "reports" / "compare_test.npz")
        sv, st = 1 - pv[:, 0], 1 - pt[:, 0]
        env, tr = r.get("environment", {}), r.get("training", {})
        row = {"run": r["run"], "status": r.get("status"), "device": env.get("gpu") or env.get("device"),
               "attention": env.get("attention"), "cwsr": env.get("amdgpu_cwsr_enable"),
               "train_seed": r.get("train_seed"), "best_epoch": tr.get("best_epoch"),
               "epochs": tr.get("epochs_run"), "s_per_epoch": tr.get("mean_epoch_seconds"),
               "skipped": tr.get("skipped_steps"), "val_loss": tr.get("best_val", {}).get("loss"),
               "test_auc": roc_auc(yt, st), "test_acc": float((pt.argmax(1) == test.labels).mean())}
        for f, key in ((1e-2, "1%"), (1e-3, "0.1%")):
            thr = threshold_at_fpr(sv[~yv], f)
            det = st >= thr
            row[f"tpr@{key}"] = float(det[yt].mean())
            row[f"test_fpr@{key}"] = float(det[~yt].mean())
            if f == 1e-2:
                scores[r["run"]] = (st, det, pt.argmax(1))
        rows.append(row)
    st_ref, det_ref, cls_ref = scores[ref]
    for row in rows:
        st, det, cls = scores[row["run"]]
        dp = np.abs(st - st_ref)
        row.update({"mean_dP": float(dp.mean()), "max_dP": float(dp.max()),
                    "flips@1%": float((det != det_ref).mean()), "class_flips": float((cls != cls_ref).mean())})
    df = pd.DataFrame(rows)
    out = runs_root(cfg) / set_id
    df.to_csv(out / "comparison.csv", index=False)
    n_lens, n_non = int(yt.sum()), int((~yt).sum())
    tpr = df["tpr@1%"].to_numpy()
    note = (f"Data set {set_id} (seed {c['seed']}); test split: {n_lens} lensing / {n_non} non-lensing "
            f"windows. Reference run for the agreement columns: {ref}.\n"
            f"Sampling noise on tpr@1% is about +-{np.sqrt(np.mean(tpr) * (1 - np.mean(tpr)) / n_lens):.3f} "
            f"(1 sigma); differences between runs smaller than that are not meaningful.\n")
    (out / "comparison.md").write_text(note + "\n" + _markdown(df) + "\n")
    log.info("comparison written to %s", out / "comparison.md")
    print(note)
    print(_markdown(df))
    return df


def _markdown(df) -> str:
    def fmt(v):
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            return "-"
        if isinstance(v, float):
            return f"{v:.4f}" if abs(v) < 10 else f"{v:.0f}"
        return str(v)
    head = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.astype(object).itertuples(index=False)]
    return "\n".join([head, sep, *body])


def print_sets(cfg) -> None:
    sets = list_sets(cfg)
    if not sets:
        print(f"no data sets in {sets_root(cfg)}")
        return
    for m in sets:
        sizes = ", ".join(f"{k} {v['n']}" for k, v in m["splits"].items())
        gb = f"{m['bytes'] / 1e9:.1f} GB" if m.get("bytes") else "?"
        print(f"{m['set_id']}  seed {m['seed']}  {m['status']}  ({m['origin']}, {m['created']})  {sizes}  {gb}")
        for r in m["runs"]:
            tr, env = r.get("training", {}), r.get("environment", {})
            val = tr.get("best_val", {})
            print(f"    {r['run']:<24} {r.get('status', '?'):<9} {env.get('gpu') or env.get('device', '?'):<26} "
                  f"attention {env.get('attention', '?'):<10} val loss {val.get('loss', float('nan')):.4f}  "
                  f"auc {val.get('auc', float('nan')):.4f}  skipped {tr.get('skipped_steps', '-')}")

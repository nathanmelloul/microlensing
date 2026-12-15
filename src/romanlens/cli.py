"""Command-line entry point: ``romanlens <stage> [--config FILE] [--set key=value ...]``.

Stages, in pipeline order:
  backgrounds   download TESS light curves and build the real background bank
  check         injection sanity plots + injection-recovery fits with MulensModel
  dataset       simulate train/val/test windows (injected events, controls, impostors)
  train         train the 1D transformer detector (+ auxiliary parameter head)
  posterior     simulate (theta, embedding) pairs and train the sbi NPE posterior
  evaluate      detection metrics, baselines, posterior calibration, figures
  infer         classify light curves from a file and report posteriors, mass, radius
  all           backgrounds -> check -> dataset -> train -> posterior -> evaluate

Named data sets and runs (see sets.py):
  dataset --new [--seed N] [--name ID]   simulate a new frozen set, incl. posterior simulations
                                         (fresh random seed unless --seed; --name resumes one)
  register-set --name ID                 turn the current datasets folder into a named set
  sets                                   list data sets and the runs on each
  train --data ID [--run NAME]           train on a set; writes runs/<ID>/<NAME>/
  posterior|evaluate|infer --data ID --run NAME
  all --data ID --run NAME               train -> posterior -> evaluate on a set
  compare --data ID [--ref NAME]         score every run of a set on the CPU, side by side
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
import traceback
import warnings

from .config import load_config


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    # astropy/erfa warn about leap seconds for future (2027+) UTC dates; harmless here.
    warnings.filterwarnings("ignore", module="erfa")
    warnings.filterwarnings("ignore", message=".*dubious year.*")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="romanlens", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["backgrounds", "check", "dataset", "train", "posterior",
                                          "evaluate", "infer", "all", "register-set", "sets", "compare"])
    parser.add_argument("--config", default=None, help="YAML file layered over configs/default.yaml")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        help="override a config key, e.g. --set train.epochs=5")
    parser.add_argument("--data", help="named data set to work on (data/sets/<ID>)")
    parser.add_argument("--run", help="run name within the data set (runs/<ID>/<NAME>)")
    parser.add_argument("--new", action="store_true", help="dataset: simulate a new named data set")
    parser.add_argument("--seed", type=int, help="dataset --new: data seed (default: fresh random)")
    parser.add_argument("--name", help="dataset --new / register-set: data set ID")
    parser.add_argument("--ref", help="compare: reference run (default cpu-archive, else the oldest)")
    parser.add_argument("--input", help="infer: light-curve file (csv/parquet/OGLE phot.dat)")
    parser.add_argument("--output", help="infer: output table path (csv or parquet)")
    parser.add_argument("--format", default="auto", help="infer: auto|table|ogle")
    parser.add_argument("--season", type=int, default=0, help="infer: Roman season index for the grid")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    _setup_logging(args.verbose)
    cfg = load_config(args.config, args.overrides)
    log = logging.getLogger("romanlens")

    from .models.transformer import set_attention_mode
    set_attention_mode(str(cfg["model"].get("attention", "auto")))

    # ------------------------------------------------------------ set management
    if args.stage == "sets":
        from .sets import print_sets
        print_sets(cfg)
        return 0
    if args.stage == "register-set":
        if not args.name:
            parser.error("register-set needs --name")
        from .sets import register_set
        register_set(cfg, args.name)
        return 0
    if args.stage == "compare":
        if not args.data:
            parser.error("compare needs --data")
        from .sets import compare_runs
        compare_runs(cfg, args.data, args.ref)
        return 0
    if args.stage == "dataset" and args.new:
        from .sets import create_set
        d = create_set(cfg, seed=args.seed, name=args.name)
        print(f"data set ready: {d.name}  (train on it with: romanlens train --data {d.name})")
        return 0
    if args.new or args.seed is not None:
        parser.error("--new / --seed only go with the dataset stage")

    # ------------------------------------------------------------ stages
    run = None
    if args.data:
        if args.stage in ("backgrounds", "check", "dataset"):
            parser.error(f"{args.stage} does not take --data (sets are made with `dataset --new`)")
        from .models.predict import resolve_device
        from .sets import apply_set
        run = args.run
        if run is None:
            if args.stage not in ("train", "all"):
                parser.error(f"{args.stage} --data needs --run NAME (see `romanlens sets`)")
            dev = resolve_device(str(cfg["train"]["device"]))
            run = f"{time.strftime('%Y%m%d-%H%M')}-{'gpu' if dev.type == 'cuda' else dev.type}"
            log.info("run name: %s", run)
        cfg = apply_set(cfg, args.data, run)
    elif args.run:
        parser.error("--run needs --data")

    if args.stage == "all":
        stages = (["train", "posterior", "evaluate"] if args.data
                  else ["backgrounds", "check", "dataset", "train", "posterior", "evaluate"])
    else:
        stages = [args.stage]
    for stage in stages:
        log.info("=== stage: %s ===", stage)
        t0 = time.time()
        try:
            _run_stage(stage, cfg, args, parser, run)
        except BaseException as exc:
            # FileExistsError: refused to overwrite an existing run, which must stay as it is
            if args.data and stage in ("train", "posterior", "evaluate") and not isinstance(exc, FileExistsError):
                from .sets import run_dir, update_run
                if (run_dir(cfg, args.data, run) / "run.json").exists():
                    update_run(cfg, args.data, run, status=f"{stage} failed",
                               error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc(limit=8))
            raise
        log.info("=== stage %s done in %.0fs ===", stage, time.time() - t0)
    return 0


def _run_stage(stage: str, cfg, args, parser, run: str | None) -> None:
    if stage == "backgrounds":
        from .io.tess import build_backgrounds
        build_backgrounds(cfg)
    elif stage == "check":
        from .eval.recovery import run_injection_check
        run_injection_check(cfg)
    elif stage == "dataset":
        from .dataset import build_datasets
        build_datasets(cfg)
    elif stage == "train":
        from .train import train_detector
        if args.data:
            from .models.predict import resolve_device
            from .sets import start_run, training_summary, update_run
            start_run(cfg, args.data, run, resolve_device(str(cfg["train"]["device"])))
            ckpt = train_detector(cfg)
            update_run(cfg, args.data, run, status="trained", training=training_summary(ckpt))
        else:
            train_detector(cfg)
    elif stage == "posterior":
        from .posterior import train_posterior
        t0 = time.time()
        train_posterior(cfg)
        if args.data:
            from .sets import read_json, update_run
            cal = cfg.path("reports") / "calibration.json"
            update_run(cfg, args.data, run, status="posterior done",
                       posterior={"seconds": round(time.time() - t0, 1),
                                  "calibration": read_json(cal) if cal.exists() else None})
    elif stage == "evaluate":
        from .eval.report import run_evaluation
        res = run_evaluation(cfg)
        if args.data:
            from .sets import update_run
            det = res["detector"]
            update_run(cfg, args.data, run, status="evaluated",
                       evaluation={"seconds": round(res["eval_seconds"], 1), "test_auc": det["auc"],
                                   "tpr_at_fpr": {k: v["tpr"] for k, v in det["at_fpr"].items()}})
    elif stage == "infer":
        if not args.input:
            parser.error("infer needs --input")
        from .infer import run_inference
        run_inference(cfg, args.input, args.output, fmt=args.format, season=args.season)


if __name__ == "__main__":
    sys.exit(main())

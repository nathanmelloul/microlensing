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
"""
from __future__ import annotations

import argparse
import logging
import sys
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
                                          "evaluate", "infer", "all"])
    parser.add_argument("--config", default=None, help="YAML file layered over configs/default.yaml")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        help="override a config key, e.g. --set train.epochs=5")
    parser.add_argument("--input", help="infer: light-curve file (csv/parquet/OGLE phot.dat)")
    parser.add_argument("--output", help="infer: output table path (csv or parquet)")
    parser.add_argument("--format", default="auto", help="infer: auto|table|ogle")
    parser.add_argument("--season", type=int, default=0, help="infer: Roman season index for the grid")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    _setup_logging(args.verbose)
    cfg = load_config(args.config, args.overrides)

    stages = (["backgrounds", "check", "dataset", "train", "posterior", "evaluate"]
              if args.stage == "all" else [args.stage])
    for stage in stages:
        logging.getLogger("romanlens").info("=== stage: %s ===", stage)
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
            train_detector(cfg)
        elif stage == "posterior":
            from .posterior import train_posterior
            train_posterior(cfg)
        elif stage == "evaluate":
            from .eval.report import run_evaluation
            run_evaluation(cfg)
        elif stage == "infer":
            if not args.input:
                parser.error("infer needs --input")
            from .infer import run_inference
            run_inference(cfg, args.input, args.output, fmt=args.format, season=args.season)
    return 0


if __name__ == "__main__":
    sys.exit(main())

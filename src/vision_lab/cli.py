"""Command line: ``vision-lab run <config>`` and ``vision-lab report <results folder>``."""

from __future__ import annotations

import argparse
import os
from dataclasses import replace

from .analysis import report
from .config import load_config
from .loop import run_experiment


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vision-lab", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run an experiment config (resumes if interrupted)")
    run.add_argument("config", help="path to a TOML file under experiments/")
    run.add_argument("--out", default="results", help="results root (default: results)")
    run.add_argument("--data-dir", default=os.environ.get("VISION_LAB_DATA_DIR", "data"))
    run.add_argument(
        "--device",
        default=os.environ.get("VISION_LAB_DEVICE", "auto"),
        help="auto | mps | cuda | cpu",
    )
    run.add_argument("--strategies", nargs="+", help="run only these strategies")
    run.add_argument("--seeds", nargs="+", type=int, help="run only these seeds")

    rep = sub.add_parser("report", help="write summary.md and curves.png for an experiment")
    rep.add_argument("results_dir", help="e.g. results/balanced")
    rep.add_argument(
        "--metric", default="test_accuracy", choices=["test_accuracy", "test_macro_f1"]
    )
    rep.add_argument(
        "--target",
        type=float,
        help="metric value to reach (default: random's value at full budget)",
    )

    args = parser.parse_args(argv)
    if args.command == "run":
        cfg = load_config(args.config)
        if args.strategies:
            cfg = replace(cfg, strategies=tuple(args.strategies))
        if args.seeds:
            cfg = replace(cfg, seeds=tuple(args.seeds))
        cfg.validate()
        out = run_experiment(cfg, args.out, args.data_dir, args.device)
        print(f"done: {out}")
    else:
        print(f"wrote {report(args.results_dir, args.metric, args.target)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kde_exp.config import load_experiment_config
from kde_exp.runner import run_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Hierarchical learnable-bandwidth KDE experiments"
    )
    parser.add_argument("--config", type=str, required=True, help="Path to JSON config.")
    parser.add_argument(
        "--override-device",
        type=str,
        default=None,
        help="Optional device override. Example: cpu or cuda:0.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    cfg = load_experiment_config(args.config)
    if args.override_device:
        cfg.device = args.override_device
    run_experiment(cfg)


if __name__ == "__main__":
    main()


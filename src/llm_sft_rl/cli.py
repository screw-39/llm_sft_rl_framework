from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import load_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llm-sft-rl")
    subparsers = parser.add_subparsers(dest="command", required=True)

    for name in ("dry-run-data", "run-sft", "run-ppo", "run-probe"):
        command = subparsers.add_parser(name)
        command.add_argument("config", type=Path)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)

    if args.command == "dry-run-data":
        from .dry_run import dry_run_data

        dry_run_data(config)
        return 0

    if args.command == "run-sft":
        from .train_sft import run_sft

        run_sft(config, sys.argv)
        return 0

    if args.command == "run-ppo":
        from .train_ppo import run_ppo

        run_ppo(config, sys.argv)
        return 0

    if args.command == "run-probe":
        from .probe import run_probe

        run_probe(config, sys.argv)
        return 0

    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())

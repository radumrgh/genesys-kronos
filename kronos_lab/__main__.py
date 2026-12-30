"""python -m kronos_lab list | smoke KEY | freeze KEY | full KEY"""

from __future__ import annotations

import argparse
import importlib
import pkgutil
from pathlib import Path

from kronos_lab import experiments
from kronos_lab.core import Experiment, format_report, freeze, run_experiment


def available() -> list[str]:
    return sorted(m.name for m in pkgutil.iter_modules(experiments.__path__) if m.ispkg)


def load(key: str) -> tuple[Experiment, Path]:
    module = importlib.import_module(f"kronos_lab.experiments.{key}")
    return module.EXPERIMENT, Path(module.__file__).parent


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m kronos_lab")
    parser.add_argument("command", choices=("list", "smoke", "freeze", "full"))
    parser.add_argument("key", nargs="?", choices=available() or None)
    args = parser.parse_args(argv)
    if args.command == "list":
        for key in available():
            print(f"{key:<16} {load(key)[0].title}")
        return
    if args.key is None:
        parser.error(f"{args.command} needs an experiment key")
    experiment, folder = load(args.key)
    if args.command == "freeze":
        print(f"frozen: {freeze(experiment, folder)}")
    else:
        print(format_report(run_experiment(experiment, args.command, folder)))


if __name__ == "__main__":
    main()

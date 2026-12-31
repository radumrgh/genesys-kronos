"""python -m kronos_world list | run ARM | compare ARM ARM... | gates

An arm is a name from ``list`` or ``package.module:NAME``, where NAME is an ``Arm`` or a
mind class of your own.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

from kronos_world.gates import (
    CHEAP,
    CHEAP_REFERENCES,
    ENDS,
    HEAVY,
    format_scores,
    gates,
    run_many,
    scores,
    table,
)
from kronos_world.minds import Arm, Mind, PersonalMind
from kronos_world.run import ARMS, TICKS, WARMUP, Run, interval, scale_ends, score

STRONGEST_LEGAL = "watch"
STRONGEST_SHARED = "net2"


def arm(text: str) -> Arm:
    if text in ARMS:
        return ARMS[text]
    module, colon, name = text.partition(":")
    if not colon:
        raise argparse.ArgumentTypeError(f"unknown arm {text!r}; see the command list")
    try:
        found = getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError) as error:
        raise argparse.ArgumentTypeError(str(error)) from None
    if isinstance(found, type) and issubclass(found, (Mind, PersonalMind)):
        found = Arm(name, found)
    if not isinstance(found, Arm):
        raise argparse.ArgumentTypeError(f"{text} is neither an Arm nor a mind class")
    if found.name in ARMS:
        raise argparse.ArgumentTypeError(f"{text} has the name of a built-in arm: {found.name}")
    return found


def seeds(text: str) -> list[int]:
    """``6000-6011``, ``5,7,9`` or both mixed."""
    found: list[int] = []
    for part in text.split(","):
        first, _, last = part.partition("-")
        try:
            found += range(int(first), int(last or first) + 1)
        except ValueError:
            raise argparse.ArgumentTypeError(f"not a seed or a range of seeds: {part!r}") from None
    if not found or len(set(found)) != len(found):
        raise argparse.ArgumentTypeError(f"no seeds, or a seed twice, in {text!r}")
    return found


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m kronos_world")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="the arms, and which of them break the physics")

    length = argparse.ArgumentParser(add_help=False)
    length.add_argument("--ticks", type=int, default=TICKS)
    length.add_argument("--warmup", type=int, default=WARMUP, help="ticks before scoring starts")

    one = commands.add_parser("run", parents=[length], help="one arm in one valley")
    one.add_argument("arm", type=arm)
    one.add_argument("--seed", type=int, help="0 if not given; a saved state has its own")
    one.add_argument("--save", type=Path, help="write the state at the end, to go on later")
    one.add_argument("--resume", type=Path, help="go on from a saved state up to --ticks")
    one.add_argument("--no-score", action="store_true", help="skip the runs that set the scale")

    many = argparse.ArgumentParser(add_help=False, parents=[length])
    many.add_argument("--seeds", type=seeds, required=True, help="for example 11000-11011")
    many.add_argument("--workers", type=int, default=1)
    many.add_argument("--out", type=Path, help="keep finished runs in this file and reuse them")

    pair = commands.add_parser("compare", parents=[many], help="arms on the same seeds")
    pair.add_argument("arms", nargs="+", type=arm, metavar="arm")
    check = commands.add_parser("gates", parents=[many], help="the requirements of the design")
    check.add_argument("--heavy", action="store_true", help=f"also run {', '.join(HEAVY)}")
    return parser


def _tell(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


def _list() -> None:
    rows = [
        (known.name, known.note, known.breaks_physics or "no", "yes" if known.heavy else "")
        for known in ARMS.values()
    ]
    print(table(("arm", "what it does", "breaks the physics", "slow"), rows))


def _run(args: argparse.Namespace) -> None:
    if args.resume:
        going = Run.resume(args.resume, args.arm)
        if args.seed not in (None, going.seed):
            raise SystemExit(f"{args.resume} holds seed {going.seed}")
        args.warmup = going.record.warmup
        if args.ticks <= args.warmup:
            raise SystemExit(f"{args.resume} has a warm-up of {args.warmup} ticks")
    else:
        going = Run(args.arm, args.seed or 0, warmup=args.warmup)
    if going.valley.tick > args.ticks:
        raise SystemExit(f"{args.resume} is already at tick {going.valley.tick}")
    going.advance(args.ticks - going.valley.tick)
    if args.save:
        going.save(args.save)
    result = going.result()
    if not args.no_score:
        ends = scale_ends(going.seed, args.ticks, args.warmup)
        result = {"score": score(result["food"], ends), **result}
    print(json.dumps(result, indent=2))


def _many(args: argparse.Namespace, arms: list[str | Arm]) -> dict:
    return run_many(
        arms,
        args.seeds,
        ticks=args.ticks,
        warmup=args.warmup,
        workers=args.workers,
        store=args.out,
        tell=_tell,
    )


def _compare(args: argparse.Namespace) -> None:
    results = _many(args, [*ENDS, *args.arms, STRONGEST_LEGAL])
    print(format_scores(results))
    arms = list(dict.fromkeys([*(chosen.name for chosen in args.arms), STRONGEST_LEGAL]))
    rows = [
        (f"{a} - {b}", str(interval(scores(results, a) - scores(results, b))))
        for i, a in enumerate(arms)
        for b in arms[i + 1 :]
    ]
    print("\n" + table((f"difference, {len(args.seeds)} paired seeds", "95% interval"), rows))
    if STRONGEST_SHARED not in results:
        print(
            f"\n{STRONGEST_LEGAL} is the strongest legal rival. The strongest of all, "
            f"{STRONGEST_SHARED}, was not run; it takes minutes per seed."
        )


def _gates(args: argparse.Namespace) -> None:
    heavy = HEAVY if args.heavy else ()
    results = _many(args, [*ENDS, *CHEAP, *CHEAP_REFERENCES, *heavy])
    print(format_scores(results))
    rows = [(g.key, g.requirement, g.measured, g.verdict) for g in gates(results)]
    print("\n" + table(("", "requirement", "measured", "verdict"), rows))


def main(argv: list[str] | None = None) -> None:
    parser = _parser()
    args = parser.parse_args(argv)
    fresh = args.command != "list" and not getattr(args, "resume", None)
    if fresh and not 0 <= args.warmup < args.ticks:
        parser.error("--warmup must be shorter than --ticks")
    if args.command == "list":
        _list()
    elif args.command == "run":
        _run(args)
    elif args.command == "compare":
        _compare(args)
    else:
        _gates(args)


if __name__ == "__main__":
    main()

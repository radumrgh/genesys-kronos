"""Secondary checks: the same thresholds, fixed together with the claims.

    python -m kronos_lab.experiments.price_of_copying.checks freeze   # before the full run
    python -m kronos_lab.experiments.price_of_copying.checks judge    # after it

They answer what the claims leave out: the linear garden, the null valley, equal time, the
other instruments. The verdict of the experiment does not depend on them.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

import numpy as np

from kronos_lab.core import Claim, judge
from kronos_lab.experiments.price_of_copying import EXPERIMENT
from kronos_lab.experiments.price_of_copying.forecast import SIZES
from kronos_lab.experiments.price_of_copying.rule import SMALLEST

HERE = Path(__file__).parent
MOVED = {"food", "knowledge", "beyond_coverage"}  # metrics that exist in both worlds


def _in_the_garden(claim: Claim) -> Claim:
    # the forecast's tolerance stays that of Craft: a law gets no easier test elsewhere
    return Claim(f"garden: {claim.name}", claim.metric, f"garden_{claim.contender}",
                 f"garden_{claim.opponent}", claim.min_gain)


def _all() -> tuple[Claim, ...]:
    without, everybody, loose = "copiers_0", "copiers_100", "varied_good"
    null = ("null_copiers_0", "null_copiers_100", "null_random")
    return (
        *(_in_the_garden(claim) for claim in EXPERIMENT.claims if claim.metric in MOVED),
        *(Claim(f"no gain without principles: {prefix}{arm}", "gain", prefix + arm, None,
                SMALLEST, higher_is_better=False) for prefix in ("", "garden_") for arm in null),
        Claim("equal time: copying costs knowledge", "whole_knowledge", without, everybody, SMALLEST),
        Claim("garden, equal time: copying costs knowledge", "whole_knowledge",
              f"garden_{without}", f"garden_{everybody}", SMALLEST),
        Claim("copying anybody costs less than copying the best fed", "knowledge",
              "copy_anybody", everybody, SMALLEST),
        Claim("the pull to good food pays knowledge back", "knowledge", everybody,
              "narrow_random", SMALLEST),
        Claim("instrument 2: copying costs knowledge", "descent", without, everybody, SMALLEST),
        Claim("instrument 2: sameness costs knowledge", "descent", loose, everybody, SMALLEST),
        Claim("search helped by the truth: copying costs knowledge", "in_the_pots",
              without, everybody, SMALLEST),
        Claim("search helped by the truth: sameness costs knowledge", "in_the_pots",
              loose, everybody, SMALLEST),
    )


CHECKS = _all()


def explained(arms: Mapping[str, Mapping[str, Sequence[float]]], prefix: str, kind: str) -> float:
    """Share of the differences between sets of pots in one valley that a frozen forecast explains."""
    found, left = [], []
    for name, arm in arms.items():
        inside = name.startswith("garden_") == bool(prefix) and "null" not in name
        for size in SIZES:
            if inside and f"{size}beyond_{kind}" in arm:
                found.append(arm[f"{size}knowledge"])
                left.append(arm[f"{size}beyond_{kind}"])
    least = min(len(series) for series in found)  # valleys in which every arm was studied
    known, rest = (np.array([series[:least] for series in z]) for z in (found, left))
    return float(1 - ((rest - rest.mean(0)) ** 2).sum() / ((known - known.mean(0)) ** 2).sum())


def judge_all(arms: Mapping[str, Mapping[str, Sequence[float]]]) -> dict:
    verdicts = []
    for check in CHECKS:
        pair = {name: arms[name][check.metric] for name in (check.contender, check.opponent) if name}
        least = min(map(len, pair.values()))  # some arms were studied in the first valleys only
        verdicts.append(judge(check, {name: series[:least] for name, series in pair.items()}))
    return {
        "checks": [asdict(verdict) for verdict in verdicts],
        "explained": {world: {kind: round(explained(arms, prefix, kind), 3) for kind in kinds}
                      for world, prefix, kinds in (
                          ("craft", "", ("coverage", "distinct", "information")),
                          ("garden", "garden_", ("coverage", "distinct")))},
    }


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        with (HERE / "checks.json").open("x", encoding="utf-8") as handle:
            json.dump([asdict(check) for check in CHECKS], handle, indent=1)
            handle.write("\n")
    else:
        if json.loads((HERE / "checks.json").read_text("utf-8")) != [asdict(c) for c in CHECKS]:
            raise SystemExit("the checks changed after they were frozen")
        report = judge_all(json.loads((HERE / "result.json").read_text("utf-8"))["arms"])
        (HERE / "checked.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
        for one in report["checks"]:
            print(f"{one['status']:<12}{one['gain']:+.3f} [{one['ci_low']:+.3f}, {one['ci_high']:+.3f}] "
                  f"needed {one['min_gain']:+.3f}  {one['name']}")
        print(report["explained"])

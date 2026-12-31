"""Does the work of a full run in several processes. The verdict is still computed by the lab.

    PRINCIPLES_CACHE=FOLDER python -m kronos_lab.experiments.principles.spread KEY PART PARTS

Every process takes its share of the held-out seeds. Afterwards ``python -m kronos_lab full KEY``
with the same folder finds all runs done and only judges them. Refuses to start unless the claims
are frozen as they stand in the code.
"""

from __future__ import annotations

import os
import sys

from kronos_lab.__main__ import load
from kronos_lab.core import HELD_OUT_SEED, _check_frozen


def main(key: str, part: int, parts: int) -> None:
    if not os.environ.get("PRINCIPLES_CACHE"):
        raise SystemExit("PRINCIPLES_CACHE must name a folder")
    experiment, folder = load(key)
    _check_frozen(experiment, folder)
    for seed in range(HELD_OUT_SEED + part, HELD_OUT_SEED + experiment.full_seeds, parts):
        for arm in experiment.arms:
            out = experiment.run(arm, seed, "full")
            print(seed, arm, {name: round(value, 3) for name, value in out.items()}, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))

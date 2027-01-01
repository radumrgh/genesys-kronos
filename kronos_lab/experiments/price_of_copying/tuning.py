"""From the tuning pieces to the record, the tolerance and the number of valleys.

    python -m kronos_lab.experiments.price_of_copying.tuning gather FOLDER LAST_SEED
    python -m kronos_lab.experiments.price_of_copying.tuning power
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from kronos_lab.experiments.price_of_copying.forecast import TUNING, explains, fit, predict
from kronos_lab.experiments.price_of_copying.rule import SMALLEST, tolerance, valleys_needed

WITHOUT, EVERYBODY, LOOSE = "copiers_0", "copiers_100", "varied_good"


def gather(folder: str, last: int) -> None:
    record: dict = {"seeds": last}
    for world in ("craft", "garden"):
        found = [next(Path(folder).glob(f"{world}-{seed}-*.json")) for seed in range(last)]
        record[world] = [_rounded(json.loads(p.read_text("utf-8"))["arms"]) for p in found]
    TUNING.write_text(json.dumps(record) + "\n", encoding="utf-8")


def _rounded(value):
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_rounded(v) for v in value]
    return round(value, 5)


def differences(pieces: Sequence[Mapping], metric: str, more: str, less: str) -> np.ndarray:
    return np.array([piece[more][metric] - piece[less][metric] for piece in pieces])


def left_by_the_forecast(pieces: Sequence[Mapping]) -> np.ndarray:
    """What a forecast fitted on the other valleys leaves of the price of sameness."""
    out = []
    for i, piece in enumerate(pieces):
        rule = fit([p for j, p in enumerate(pieces) if j != i], "coverage")
        ahead = [piece[arm]["knowledge"] - predict(rule, explains("coverage", piece[arm]))
                 for arm in (LOOSE, EVERYBODY)]
        out.append(ahead[0] - ahead[1])
    return np.array(out)


def power(pieces: Sequence[Mapping]) -> dict[str, dict[str, float]]:
    sameness = differences(pieces, "knowledge", LOOSE, EVERYBODY)
    # rounded down, towards the harder test
    allowed = np.floor(1000 * tolerance(float(sameness.mean()))) / 1000
    questions = {
        "food": (differences(pieces, "food", EVERYBODY, WITHOUT), SMALLEST),
        "copying": (differences(pieces, "knowledge", WITHOUT, EVERYBODY), SMALLEST),
        "sameness": (sameness, SMALLEST),
        "forecast": (left_by_the_forecast(pieces), allowed),
    }
    return {name: {"mean": round(float(d.mean()), 4), "spread": round(float(d.std(ddof=1)), 4),
                   "threshold": float(line), "valleys": valleys_needed(float(d.std(ddof=1)), line)}
            for name, (d, line) in questions.items()}


if __name__ == "__main__":
    if sys.argv[1] == "gather":
        gather(sys.argv[2], int(sys.argv[3]))
    else:
        print(json.dumps(power(json.loads(TUNING.read_text("utf-8"))["craft"]), indent=1))

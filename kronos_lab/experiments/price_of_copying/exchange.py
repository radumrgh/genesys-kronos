"""The exchange rate: food bought today by copying against food lost by the heirs.

    python -m kronos_lab.experiments.price_of_copying.exchange   # reads result.json, writes exchange.json

A village of ``share`` copiers eats more than one without copiers for ``LENGTH`` ticks. Then
all pits close. The next generation holds only what all the pots of the run teach, and cooks
at pits nobody has seen. If the copiers' heirs know less, the lead melts away at a steady
rate. The horizon is the number of ticks until it is gone. All food is a share of the
oracle's, per person and tick.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from kronos_lab.experiments.price_of_copying.pieces import LENGTH, SHARES
from kronos_lab.experiments.price_of_copying.garden import Garden

HERE = Path(__file__).parent
DRAWS = 10_000


def horizon(bought: np.ndarray, lost: np.ndarray, length: int) -> dict:
    """Means over valleys, with intervals from drawing valleys again."""
    rng = np.random.default_rng(0)
    pick = rng.integers(0, len(bought), (DRAWS, len(bought)))
    b, l_ = bought[pick].mean(1), lost[pick].mean(1)
    when = np.where((b > 0) & (l_ > 0), length * b / np.where(l_ > 0, l_, 1), np.inf)
    when = np.where(b <= 0, 0.0, when)
    middle = length * bought.mean() / lost.mean() if lost.mean() > 0 else np.inf

    def show(value: float):
        return round(float(value)) if np.isfinite(value) else "never"

    return {
        "food bought": [round(float(z), 4) for z in (bought.mean(), *np.quantile(b, [0.025, 0.975]))],
        "knowledge lost": [round(float(z), 4) for z in (lost.mean(), *np.quantile(l_, [0.025, 0.975]))],
        "repaid after ticks": show(middle),
        "95% interval": [show(z) for z in np.quantile(when, [0.025, 0.975], method="lower")],
        "chance of never": round(float((l_ <= 0).mean()), 3),
    }


def table(arms: dict) -> dict:
    out = {}
    for world, prefix, length in (("craft", "", LENGTH), ("garden", "garden_", Garden().ticks)):
        for size in ("whole_", ""):
            for share in list(SHARES)[1:]:
                some, none = arms[prefix + share], arms[f"{prefix}copiers_0"]
                known = len(some[f"{size}knowledge"])  # valleys in which this share was studied
                some, none = ({k: v[:known] for k, v in arm.items()} for arm in (some, none))
                bought = np.subtract(some["food"], none["food"])
                lost = np.subtract(none[f"{size}knowledge"][:len(bought)], some[f"{size}knowledge"])
                name = f"{world}, {'all pots of the run' if size else 'equal pots and pits'}, {share}"
                out[name] = horizon(bought, lost, length)
    return out


if __name__ == "__main__":
    found = table(json.loads((HERE / "result.json").read_text("utf-8"))["arms"])
    (HERE / "exchange.json").write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8")
    for key, value in found.items():
        print(key, value)

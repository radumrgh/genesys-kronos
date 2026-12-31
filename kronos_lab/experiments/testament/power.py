"""Thresholds by a rule, from the room between arms on tuning seeds, and the test's power.

    python -m kronos_lab.experiments.testament.power [ARM ...]     # default: all arms

The room is what knowing everything would add to an opponent. The rule, fixed before any
arm was tuned:

- to beat an opponent, the testament must take a quarter of the opponent's room;
- to be no worse than the library, it may lose at most a fifth of the library's room;
- a false object may cost at most a twentieth of what a true one could give a solitary body;
- in generations 5 to 9 after a revolution, food must be back at 90% of its settled level.
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from scipy.stats import norm, t as student_t

BEAT, EQUAL, REFUSE, BACK = 0.25, 0.20, 0.05, 0.90
RECORD = Path(__file__).parent / "power.json"
SEEDS = range(100, 108)  # below 1000 and not used for tuning
FULL_SEEDS = 16

# claim: (metric, contender, opponent, share of the room between opponent and oracle)
EXPIRES = "facts expire in mid-life: beats the library"
EQUALS = "base world: not worse than the library, at a thirtieth of its memory"
SMALL = "base world: beats a library of the same memory"
COLOUR = "coloured cues: beats learning alone"
COLOUR_EQUALS = "coloured cues: not worse than the library"
LOCKED = "newborns at the moment of a revolution: a dead truth costs little"
FOREIGN = "an object from another world costs little"
RECOVERS = "food is back at 90% within ten generations of a revolution"
PAIRS = {
    EXPIRES: ("expiry_food", "testament", "library", BEAT),
    EQUALS: ("food", "testament", "library", -EQUAL),
    SMALL: ("food", "testament", "library_two", BEAT),
    COLOUR: ("colour_food", "testament", "bayes", BEAT),
    COLOUR_EQUALS: ("colour_food", "testament", "library", -EQUAL),
    LOCKED: ("at_revolution", "testament", "bayes", -REFUSE),
    FOREIGN: ("food", "testament_foreign", "bayes", -REFUSE),
}


def thresholds(record: Mapping) -> dict[str, float]:
    """Rounded to a thousandth of food, always towards the harder test."""
    out = {RECOVERS: BACK}
    for name, (metric, _, opponent, share) in PAIRS.items():
        mean = {arm: np.mean(record["arms"][arm][metric]) for arm in (opponent, "oracle")}
        out[name] = math.ceil(1000 * share * (mean["oracle"] - mean[opponent])) / 1000
    return out


def forecast(record: Mapping) -> dict[str, dict[str, float]]:
    """Expected interval of the full run, and the chance that it supports each claim."""
    out, needed = {}, thresholds(record)
    for name, least in needed.items():
        if name == RECOVERS:
            gains = np.array(record["arms"]["testament"]["back"])
        else:
            metric, contender, opponent, _ = PAIRS[name]
            gains = np.subtract(record["arms"][contender][metric],
                                record["arms"][opponent][metric])
        error = gains.std(ddof=1) / FULL_SEEDS**0.5
        half = student_t.ppf(0.975, FULL_SEEDS - 1) * error
        out[name] = {"needed": least, "gain": round(float(gains.mean()), 4),
                     "half_width": round(float(half), 4),
                     "chance_supported": round(float(
                         norm.cdf((gains.mean() - half - least) / error)), 3)}
    return out


def main(chosen_arms: list[str]) -> None:
    from kronos_lab.experiments.testament import arms

    record = {"seeds": list(SEEDS), "arms": {}}
    if chosen_arms:
        record = json.loads(RECORD.read_text("utf-8"))
    for arm in chosen_arms or arms.ARMS:
        series: dict[str, list[float]] = {}
        for seed in SEEDS:
            metrics = {}
            if arm == "testament_foreign":
                metrics = arms.play(arm, "base", seed, "full", arms.tuned()["base"]["testament"])
            for world, chosen in arms.tuned().items():
                if arm in chosen:
                    metrics |= arms.play(arm, world, seed, "full", chosen[arm])
            for name, value in metrics.items():
                series.setdefault(name, []).append(round(value, 5))
        record["arms"][arm] = series
        print(arm, {name: round(float(np.mean(v)), 4) for name, v in series.items()}, flush=True)
    record["forecast"] = forecast(record)
    RECORD.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(record["forecast"], indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])

"""How the claims, the contender and the number of seeds are chosen. Written before any
learner was tuned; ``power.json`` holds the measurements the rule is applied to.

**One amendment, made before the claims were frozen.** The first measurement
(``power_first.json``) put the contender level with the recipe control: 0.592 against 0.597. Eight
tuning valleys had been too few to choose by. The learners were then compared again on
32 tuning valleys, now also halfway between their own promise and the recipe book
(``tune.py second``), and the control was searched again there too. The claims, the shares and
the least gains below did not change.

**The contender** is the learner with the highest mean score at 15,000 village pots on the
tuning seeds, among those that are told nothing about the form of the hidden process and were
not prepared on other valleys. A learner that is given a small state with smooth moves is told
part of the form, so it is reported and cannot be the contender.

**The claims.** The first two are the kill rule of the design document, section 12.

1. With 15,000 pots of a watching village the contender scores at least 0.30.
2. It scores higher than the same learner given the pots of one lonely life (gain above 0).
3. It beats the recipe control: the best average recipes from the same pots, chosen by the
   look of the pit. It must take a quarter of the room between that control and the true
   principles, and at least 0.05. The room is measured on seeds 100 to 111 with the control
   as tuned, and the threshold is rounded up to a hundredth.

The control gets the same number of tuning trials as each learner.

**Seeds.** The smallest of 24, 36 and 48 with a forecast chance of at least 0.8 that every claim
is decided the way the forecast mean points. If none reaches that, 48.

    python -m kronos_lab.experiments.principles.power CONTENDER      # writes power.json
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from scipy.stats import norm, t as student_t

SCORE_AT_LEAST = 0.30
SHARE_OF_ROOM = 0.25
LEAST_GAIN = 0.05
RECORD = Path(__file__).parent / "power.json"
SEEDS = range(100, 112)  # below 1000 and not used for tuning
SEED_CHOICES = (24, 36, 48)


def gain_over_recipes(record: Mapping) -> float:
    """The threshold of the third claim, from the scores of two arms on the power seeds."""
    room = float(np.mean(record["truth"]) - np.mean(record["recipes"]))
    return max(LEAST_GAIN, math.ceil(round(100 * SHARE_OF_ROOM * room, 6)) / 100)


def chance_decided(gains: Sequence[float], needed: float, seeds: int) -> dict[str, float]:
    """What an interval over so many seeds would look like if the spread stays as measured."""
    gains = np.asarray(gains)
    error = gains.std(ddof=1) / seeds**0.5
    half = student_t.ppf(0.975, seeds - 1) * error
    room = abs(gains.mean() - needed)
    return {"needed": needed, "gain": round(float(gains.mean()), 4),
            "half_width": round(float(half), 4),
            "chance_decided": round(float(norm.cdf((room - half) / error)), 3)}


def forecast(record: Mapping, seeds: int) -> list[dict[str, float]]:
    score = {arm: np.array(values) for arm, values in record.items() if isinstance(values, list)}
    contender = score["contender"]
    return [chance_decided(contender, SCORE_AT_LEAST, seeds),
            chance_decided(contender - score["contender@life"], 0.0, seeds),
            chance_decided(contender - score["recipes"], gain_over_recipes(record), seeds)]


def full_seeds(record: Mapping) -> int:
    for seeds in SEED_CHOICES:
        if min(claim["chance_decided"] for claim in forecast(record, seeds)) >= 0.8:
            return seeds
    return SEED_CHOICES[-1]


def main(contender: str) -> None:
    from kronos_lab.experiments.principles import arms

    record: dict = {"contender_is": contender, "seeds": [int(s) for s in SEEDS]}
    for name, arm in (("truth", "truth"), ("recipes", "recipes"), ("contender", contender),
                      ("contender@life", f"{contender}@life")):
        record[name] = [round(arms.run(arm, seed, "full")["score"], 5) for seed in SEEDS]
        print(name, round(float(np.mean(record[name])), 4), record[name], flush=True)
    record["forecast"] = {str(seeds): forecast(record, seeds) for seeds in SEED_CHOICES}
    RECORD.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(record["forecast"], indent=1), "full seeds:", full_seeds(record))


if __name__ == "__main__":
    main(sys.argv[1])

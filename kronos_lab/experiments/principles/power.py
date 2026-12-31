"""How the claims, the contender and the number of seeds are chosen. Written before any
learner was tuned; ``power.json`` holds the measurements the rule is applied to.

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
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path

import numpy as np

SCORE_AT_LEAST = 0.30
SHARE_OF_ROOM = 0.25
LEAST_GAIN = 0.05
RECORD = Path(__file__).parent / "power.json"
SEEDS = range(100, 112)  # below 1000 and not used for tuning
SEED_CHOICES = (24, 36, 48)


def gain_over_recipes(record: Mapping) -> float:
    """The threshold of the third claim, from the scores of two arms on the power seeds."""
    room = np.mean(record["truth"]) - np.mean(record["recipes"])
    return max(LEAST_GAIN, math.ceil(round(100 * SHARE_OF_ROOM * room, 6)) / 100)

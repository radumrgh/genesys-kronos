"""How the claims of the inborn arm are chosen. Written before the inborn mind was scored once.

It is a separate experiment. Nothing here can rescue or replace the claims about learners that
were not prepared (experiment ``principles``).

With 15,000 pots of a watching village the inborn mind must

1. beat the recipe control by the threshold of ``principles`` (a quarter of the room between that
   control and the true principles, at least 0.05);
2. beat the same mind before it has seen a single pot of this valley, by the same rule: a
   quarter of the room between that mind and the true principles, at least 0.05. Otherwise it
   was born with a good rule and learned nothing;
3. score higher than the same mind given one lonely life (gain above 0);
4. beat the contender of ``principles`` by at least 0.05, or being prepared was not needed.

Rooms are measured on seeds 100 to 111, thresholds rounded up to a hundredth. The number of seeds
follows the rule of ``principles``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from kronos_lab.experiments.principles.power import LEAST_GAIN, SHARE_OF_ROOM

RECORD = Path(__file__).parent / "power.json"


def quarter_of_room(record: Mapping, opponent: str) -> float:
    room = np.mean(record["truth"]) - np.mean(record[opponent])
    return max(LEAST_GAIN, math.ceil(round(100 * SHARE_OF_ROOM * room, 6)) / 100)

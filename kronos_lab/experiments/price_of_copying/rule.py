"""How the thresholds and the number of valleys are set. Written before anything was tuned.

Seen before this file was written: the 12 exploratory valleys (6000-6011) reported in
``docs/world/DESIGN.md``. They are not used here.

Units. Food and knowledge are shares of what the oracle gets, so 0.05 of one can be
exchanged against 0.05 of the other. Knowledge is the food of somebody who has only what
the pots teach, at pits the village never saw, seeing nothing but the look of the pit.

1. The smallest effect worth claiming is 0.05. This is the refutation line of
   ``docs/research/novelty.md``. It holds for food bought, for knowledge lost and for any
   gain in the null valley.
2. "Coverage predicts the cost" means: what the frozen forecast leaves unexplained of the
   difference between two villages is smaller than the tolerance. The tolerance is 0.05 or
   half of the cost measured on tuning valleys, whichever is smaller. Both directions
   count: a forecast that is too low and one that is too high.
3. The forecast is fitted on tuning valleys only, written to a file and committed with
   the claims.
4. Valleys: the paired spread is measured on tuning valleys. The number of valleys is the
   smallest multiple of 8 for which every claim's 95% interval has a half-width of at most
   half of its threshold or tolerance. Never fewer than 24.
5. If that costs more than 6 CPU hours, arms and sizes that no claim needs are dropped
   first. If it is still too dear, the claim is dropped and reported as not decidable.
   A threshold is never loosened to fit the budget.
6. Main comparison: 1,500 pots per village, the same pits, the same pots at each pit.
   Other sizes are reported and carry no claim.
7. Tuning valleys are lab seeds below 1000, the full run starts at lab seed 1000.

Added after twelve tuning valleys of a first design, before the claims were frozen:

8. In those valleys copying cost 0.044 +- 0.086 of knowledge at equal pots. A tolerance of
   half of that cannot be decided (point 4 would ask for several hundred valleys). A set as
   successful as the copiers' and from the same pits, but without their repeats, did better
   by 0.109 +- 0.077. So the forecast is tested on that difference, the price of sameness.
   The forecast for the copiers against the village without copiers is reported without a
   claim. The claim that copying itself costs 0.05 stays, although it now looks doubtful.
9. The spread came mostly from the draw of pots and from the search. Arms that carry claims
   are therefore drawn four times in each valley and averaged.
10. The other questions of the brief are ``checks.py``. They use the same thresholds, are
    frozen in ``checks.json`` with the claims and cannot rescue or kill the experiment.
"""

from __future__ import annotations

import math

SMALLEST = 0.05
MAIN_POTS = 1500
FEWEST_VALLEYS = 24
BUDGET_CPU_HOURS = 6.0


def tolerance(cost_on_tuning: float) -> float:
    """How much of a difference the forecast may leave unexplained."""
    return min(SMALLEST, max(cost_on_tuning, 0.0) / 2)


def valleys_needed(spread: float, threshold: float) -> int:
    """Smallest multiple of 8 whose 95% interval is at most half a threshold wide each way."""
    if threshold <= 0:
        raise ValueError("a claim without a positive threshold cannot be powered")
    exact = (2 * 1.96 * spread / threshold) ** 2
    return max(FEWEST_VALLEYS, 8 * math.ceil(exact / 8))

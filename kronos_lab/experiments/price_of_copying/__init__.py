"""The price of copying: food bought today against understanding lost for tomorrow.

The thresholds follow from ``rule.py``, which was committed before anything was tuned.
"""

from kronos_lab.core import Claim, Experiment
from kronos_lab.experiments.price_of_copying.arms import ARMS, run
from kronos_lab.experiments.price_of_copying.rule import SMALLEST

# Set by the rule from the tuning valleys (tuning.json); a test checks both.
TOLERANCE = SMALLEST
VALLEYS = 56

EXPERIMENT = Experiment(
    key="price_of_copying",
    title="The price of copying",
    question="In a society that makes its own data, how much food does copying buy, how much "
             "understanding does it cost, and do simple measures of coverage predict the cost?",
    arms=ARMS,
    claims=(
        Claim("copying buys food", "food", "copiers_100", "copiers_0", SMALLEST),
        Claim("copying costs knowledge at equal pots, pits and pots per pit",
              "knowledge", "copiers_0", "copiers_100", SMALLEST),
        Claim("sameness costs knowledge at equal success", "knowledge",
              "varied_good", "copiers_100", SMALLEST),
        Claim("coverage predicts that cost: it is not larger than forecast", "beyond_coverage",
              "copiers_100", "varied_good", -TOLERANCE),
        Claim("coverage predicts that cost: it is not smaller than forecast", "beyond_coverage",
              "varied_good", "copiers_100", -TOLERANCE),
    ),
    run=run,
    full_seeds=VALLEYS,
)

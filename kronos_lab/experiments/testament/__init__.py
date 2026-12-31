"""The testament: can a small object made of the dead's beliefs carry how to learn?

Every threshold follows from the rule in ``power.py``, which was written and committed
before any arm was tuned. A test checks that the numbers below are what the rule gives.
"""

from kronos_lab.core import Claim, Experiment
from kronos_lab.experiments.testament import power
from kronos_lab.experiments.testament.arms import ARMS, run

LEAST = {
    power.EXPIRES: 0.008,
    power.EQUALS: -0.004,
    power.SMALL: 0.047,
    power.COLOUR: 0.037,
    power.COLOUR_EQUALS: -0.004,
    power.LOCKED: -0.01,
    power.FOREIGN: -0.01,
    power.RECOVERS: power.BACK,
}

EXPERIMENT = Experiment(
    key="testament",
    title="The testament",
    question="Can a small object made of the dead's beliefs carry how to learn, "
             "better than a library that carries what they knew?",
    arms=ARMS,
    claims=(
        *(Claim(name, metric, contender, opponent, LEAST[name])
          for name, (metric, contender, opponent, _) in power.PAIRS.items()),
        Claim(power.RECOVERS, "back", "testament", None, LEAST[power.RECOVERS]),
    ),
    run=run,
    full_seeds=power.FULL_SEEDS,
)

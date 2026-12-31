"""Principles: can they be learned from what a village eats, without being told their form?

Experiment 1 of ``docs/world/DESIGN.md``, section 12. The thresholds follow from the rule in
``power.py``, which was committed before any learner was tuned.
"""

from kronos_lab.core import Claim, Experiment
from kronos_lab.experiments.principles.arms import ARMS, CONTENDER, run

EXPERIMENT = Experiment(
    key="principles",
    title="Principles without their form",
    question="Can a learner that is not told the form of the hidden process pick up the "
             "principles of a valley from what its village eats?",
    arms=ARMS,
    claims=(
        Claim("15,000 village pots are enough to score 0.30", "score", CONTENDER, None, 0.30),
        Claim("a village teaches more than one lonely life", "score", CONTENDER,
              f"{CONTENDER}@life", 0.0),
        Claim("more than a book of the best average recipes", "score", CONTENDER, "recipes", 0.05),
    ),
    run=run,
    full_seeds=48,
)

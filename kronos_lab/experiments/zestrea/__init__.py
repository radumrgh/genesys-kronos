"""Zestrea (the dowry): the learning rule lives outside bodies and is written by the dead.

Thresholds come from the inventor's kill test. Where it only says "matches or
beats", the minimum gain is 0.02 food, 5% of what a body that knows everything
earns. Claims marked (ours) are not in the kill test: they close holes in it.
"""

import math

from kronos_lab.core import Claim, Experiment
from kronos_lab.experiments.zestrea.arms import ARMS, run

MARGIN = 0.02

EXPERIMENT = Experiment(
    key="zestrea",
    title="Zestrea, the dowry",
    question="Can culture transmit how to learn when what was learned is useless?",
    arms=ARMS,
    claims=(
        Claim("1.3x an exact solitary Bayesian", "log_food", "loom", "bayes", math.log(1.3)),
        Claim("beats starting from the elite's average facts", "food", "loom", "elite", MARGIN),
        Claim("beats a library of elders' facts", "food", "loom", "library", MARGIN),
        Claim("a loom from another world keeps at most 25% of the gain", "kept_gain",
              "loom_shuffled", None, 0.25, higher_is_better=False),
        Claim("beats a gradient-trained recurrent net", "food", "loom", "rl2", MARGIN),
        Claim("trust evolves from zero to one half", "trust", "genes", None, 0.5),
        Claim("trust rises above drift (ours)", "trust", "genes", "genes_drift", 0.2),
        Claim("2x the food of a village whose looms are wiped", "log_final_food",
              "genes", "genes_wiped", math.log(2)),
        Claim("nonlinear: 1.2x an exact solitary Bayesian", "log_nonlinear_food",
              "net_loom", "net_bayes", math.log(1.2)),
        Claim("nonlinear: 1.2x the same net without a loom", "log_nonlinear_food",
              "net_loom", "net_solo", math.log(1.2)),
        Claim("nonlinear: beats the linear loom (ours)", "nonlinear_food",
              "net_loom", "net_linear_loom", 0.01),
        Claim("knowing when is needed", "food", "loom", "loom_where_only", MARGIN),
        Claim("knowing where is needed", "food", "loom", "loom_when_only", MARGIN),
    ),
    run=run,
)

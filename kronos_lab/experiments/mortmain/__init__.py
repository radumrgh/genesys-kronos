"""Mortmain (dead hand): the society is the network, its dead are the training data."""

import math

from kronos_lab.core import Claim, Experiment
from kronos_lab.experiments.mortmain.arms import QUESTIONS, WORLDS, run

# Letters refer to the inventor's kill test; docs/lab/mortmain.md explains each bound.
CLAIMS = (
    Claim("a: at least 20% fewer deaths than tuned neural networks",
          "log_deaths", "mortmain", "networks", -math.log(0.8), higher_is_better=False),
    Claim("b: money that moves is worth at least 2% of welfare",
          "log_welfare", "mortmain", "frozen_wealth", math.log(1.02)),
    Claim("b: partial hearing is worth at least 2% of welfare",
          "log_welfare", "mortmain", "broadcast", math.log(1.02)),
    Claim("c: twelve generations of bounty answer the question (AUC 0.85)",
          "ask_auc", "ask_bounty", None, 0.85),
    Claim("c: under half the deaths of random volunteers",
          "ask_log_deaths", "ask_bounty", "ask_random_volunteers", math.log(2),
          higher_is_better=False),
    Claim("c: under half the deaths of volunteers sent into the same region",
          "ask_log_deaths", "ask_bounty", "ask_region_volunteers", math.log(2),
          higher_is_better=False),
    Claim("d: keeps a 1% welfare lead over the central model with tuned exploration",
          "log_welfare", "mortmain", "central", math.log(1.01)),
    Claim("e: more than 5% better than the plain controller",
          "log_welfare", "mortmain", "taboo", -math.log(0.95)),
    Claim("f: with councils, does not lose to networks when causes are mixed",
          "mixed_log_welfare", "council", "networks", 0.0),
)  # fmt: skip

EXPERIMENT = Experiment(
    key="mortmain",
    title="Mortmain (dead hand)",
    question="Can a civilisation learn what no individual can live to learn?",
    arms=(*WORLDS, *QUESTIONS),
    claims=CLAIMS,
    run=run,
)

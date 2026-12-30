"""Case Law: a program library whose source code is stored nowhere."""

from kronos_lab.core import Claim, Experiment

from .arms import ARMS, run

EXPERIMENT = Experiment(
    key="case_law",
    title="Case Law: a program library whose source code is stored nowhere",
    question=(
        "Can a mortal village of symbolic and neural brains keep its skills alive by "
        "inheriting only a few disputed cases per word, better than by inheriting code?"
    ),
    arms=tuple(ARMS),
    claims=(
        Claim("K0 networks can read the law", "neural_fidelity_still", "case_law", None, 0.90),
        Claim("K1 beats random cases kept forever", "harvest", "case_law", "fossil", 0.10),
        Claim("K1 beats a random case, same trigger", "harvest", "case_law", "random_case", 0.10),
        Claim("K1 beats random cases, 1.5x memory", "harvest", "case_law", "fossil_x1.5", 0.0),
        Claim("K1 beats asking the living as often", "harvest", "case_law", "apprentice", 0.10),
        Claim("K2 beats written code + translator", "harvest", "case_law", "archive", 0.05),
        Claim("K3 beats a law frozen at gen 10", "harvest", "case_law", "frozen", 0.05),
        Claim("K4 recovers after each season", "recovery", "case_law", None, 0.80),
        Claim("K6 eating at random starves", "harvest", "reactive", None, 0.10, False),
    ),
    run=run,
)

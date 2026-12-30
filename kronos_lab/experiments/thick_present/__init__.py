"""Thick Present: imagined time as a physical axis of the world's own tissue.

The claims are the inventor's kill test, K1 to K8, with his thresholds. Where he wrote
"abandon if flat" (K3) the margin is the 0.05 he used for the other hand-rule claims.
"""

from kronos_lab.core import Claim, Experiment

from .arms import ARMS, run

EXPERIMENT = Experiment(
    key="thick_present",
    title="Thick Present (Prezentul Gros)",
    question="Can bodies coordinate because their futures touch before they do?",
    arms=ARMS,
    claims=(
        Claim("K1 futures must touch: others frozen", "harvest", "full", "frozen_others", 0.05),
        Claim("K1 futures must touch: another world's", "harvest", "full", "otherworld", 0.05),
        Claim("K1 futures must touch: uncoupled", "harvest", "full", "uncoupled", 0.05),
        Claim("K2 selves matter: one self", "harvest", "full", "one_self", 0.05),
        Claim("K2 selves matter: reshuffled", "harvest", "full", "reshuffled", 0.05),
        Claim("K3 thickness pays at equal compute", "harvest", "full", "thin_6", 0.05),
        Claim("K4 selves find their own number", "gap_to_best_fixed", "budding", None, -0.05),
        Claim("K5 the time axis beats plain layers", "harvest_hidden", "learned", "flat", 0.03),
        Claim("K6 learning beats the hand rule", "harvest_hidden", "learned", "hand", 0.05),
        Claim("K7 local tissue reaches global script", "harvest_hidden", "learned",
              "script_hidden", 0.0),
        Claim("K8 an institution carries value", "harvest_after_turnover", "place",
              "place_wiped", 0.05),
    ),
    run=run,
)

"""Farkas Minds: can minds with different brains convict a set of lies?"""

from kronos_lab.core import Claim, Experiment
from kronos_lab.experiments.farkas.arms import ARMS, run


def _lower(name: str, metric: str, opponent: str | None, gain: float, arm: str = "farkas") -> Claim:
    return Claim(name, metric, arm, opponent, gain, higher_is_better=False)


EXPERIMENT = Experiment(
    key="farkas",
    title="Farkas Minds",
    question="Can minds with different brains convict a set of lies, and act better for it?",
    arms=tuple(ARMS),
    claims=(
        # K1 and K2: regret at least halved, so one unit of log2.
        _lower("speech_halves_solo_regret", "log2_regret_honest", "solo", 1.0),
        _lower("relations_halve_value_only_regret", "log2_regret_honest", "value_only", 1.0),
        _lower("speech_halves_prediction_regret", "log2_regret_honest", "predictions", 1.0),
        _lower("speech_halves_weight_averaging_regret", "log2_regret_honest", "weight_average", 1.0),
        # K3: at most one honest village in a hundred raises a proof.
        _lower("no_false_proofs", "false_proof", None, 0.01),
        # K4: four in five other brains derive the quoted proof again.
        Claim("proofs_travel", "quote_accepted", "farkas", None, 0.80),
        # K5: the proof layer must earn its place, also against ordinary statistics.
        _lower("proofs_beat_belief", "regret_lies", "no_proof", 0.02),
        _lower("proofs_beat_robust_regression", "regret_lies", "robust", 0.02),
        # K7: honest talk at least halves the lie a rehearsed ring can hide.
        _lower("honest_talk_shrinks_quiet_lies", "log2_quiet_lie", "quiet_lie_sparse", 1.0,
               arm="quiet_lie_dense"),
    ),
    run=run,
    full_seeds=20,
)

from kronos_lab.core import Experiment
from kronos_lab.experiments.testament.arms import ARMS, run
EXPERIMENT = Experiment(key="testament", title="", question="", arms=ARMS, claims=(), run=run)

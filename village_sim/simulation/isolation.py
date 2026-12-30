"""Keep one simulation run from leaking into the next in the same process."""

from __future__ import annotations

from village_sim.cognition.self_modification import SelfModifier
from village_sim.simulation.federation import FederationBus


def reset_process_state() -> None:
    """Forget what earlier runs left in process-wide singletons.

    ``SelfModifier`` keeps the self-modification history of all agents in a class
    attribute, keyed by ids that every run reuses (``agent_0``). Without this
    reset the second run of a process rolls its agents back to weights from the
    first run, so the same seed gives another trajectory.
    """
    if "_default" in SelfModifier.__dict__:
        del SelfModifier._default
    FederationBus.reset()

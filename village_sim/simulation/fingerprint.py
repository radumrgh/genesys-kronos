"""Hash of the simulated state, used to compare trajectories exactly."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from village_sim.simulation.engine import SimulationEngine

_VITALS = ("energy", "hunger", "fatigue", "health", "fear", "calm", "curiosity")


def state_fingerprint(engine: SimulationEngine) -> str:
    """Hash what every agent did, where it is, and how it feels."""
    digest = hashlib.blake2b(digest_size=8)
    digest.update(str(engine.world.tick).encode())
    for agent in sorted(engine.agents, key=lambda a: a.agent_id):
        pos = agent.position
        row = [agent.agent_id, agent.is_alive, agent.last_action, pos.x, pos.y, pos.z]
        row += [float(getattr(agent, name)).hex() for name in _VITALS]
        row.append(sorted(agent.inventory.items()))
        row.append(sorted(agent.trust.items()))
        digest.update(repr(row).encode())
    return digest.hexdigest()

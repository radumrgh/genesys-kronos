"""Statistics that must be collected while a run happens.

A metric read once at the end can look good after a bad run, and it forgets the
dead. These counters are updated every tick instead. They only observe: they
draw no random numbers and change nothing in the simulation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from village_sim.agents.models import AgentState
    from village_sim.simulation.engine import SimulationEngine

CHILD_PREFIX = "child_"
MIGRANT_PREFIX = "migrant_"


WELLBEING_PARTS = ("energy", "satiety", "restedness", "health")


def wellbeing_parts(agent: AgentState) -> tuple[float, float, float, float]:
    """The four things wellbeing averages, each 0 (worst) to 1. All 0 for the dead."""
    if not agent.is_alive:
        return (0.0, 0.0, 0.0, 0.0)
    return (agent.energy, 1.0 - agent.hunger, 1.0 - agent.fatigue, agent.health)


class RunStats:
    """Per-tick counters for one village, from its first tick to its last."""

    def __init__(self, agents: list[AgentState]) -> None:
        self.founder_ids = [
            agent.agent_id
            for agent in agents
            if not agent.agent_id.startswith((CHILD_PREFIX, MIGRANT_PREFIX))
        ]
        self.ticks = 0
        self.living_agent_ticks = 0
        self.strategy_switches = 0
        self._part_sums = [0.0] * len(WELLBEING_PARTS)
        self._controllers: dict[str, str] = {}

    def begin_tick(self, engine: SimulationEngine) -> None:
        self._controllers = {a.agent_id: a.controller_type for a in engine.agents}

    def end_tick(self, engine: SimulationEngine) -> None:
        by_id = {agent.agent_id: agent for agent in engine.agents}
        self.ticks += 1
        self.living_agent_ticks += sum(agent.is_alive for agent in engine.agents)
        # Only changes made during the tick count: those are the agent's own.
        self.strategy_switches += sum(
            by_id[agent_id].controller_type != before
            for agent_id, before in self._controllers.items()
            if agent_id in by_id
        )
        for agent_id in self.founder_ids:
            if agent_id in by_id:
                for i, value in enumerate(wellbeing_parts(by_id[agent_id])):
                    self._part_sums[i] += value

    def state_dict(self) -> dict[str, Any]:
        """For the village's row in the database, which any version of the code can read."""
        return {
            "founder_ids": list(self.founder_ids),
            "ticks": self.ticks,
            "living_agent_ticks": self.living_agent_ticks,
            "strategy_switches": self.strategy_switches,
            "part_sums": list(self._part_sums),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.founder_ids = list(state["founder_ids"])
        self.ticks = int(state["ticks"])
        self.living_agent_ticks = int(state["living_agent_ticks"])
        self.strategy_switches = int(state["strategy_switches"])
        self._part_sums = [float(value) for value in state["part_sums"]]

    @property
    def wellbeing_parts(self) -> dict[str, float]:
        """Founder mean of each part over all agent-ticks; empty before the first."""
        agent_ticks = self.ticks * len(self.founder_ids)
        if not agent_ticks:
            return {}
        return {
            name: total / agent_ticks
            for name, total in zip(WELLBEING_PARTS, self._part_sums, strict=True)
        }

    @property
    def wellbeing(self) -> float | None:
        """Mean of the four parts; None before the first tick.

        Resting restores energy, restedness and health, so an agent that only
        rests scores well while it goes hungry. Read the parts too.
        """
        parts = self.wellbeing_parts
        return sum(parts.values()) / len(parts) if parts else None

    @property
    def strategy_switch_rate(self) -> float:
        """Controller switches per living agent and tick."""
        return self.strategy_switches / max(1, self.living_agent_ticks)

    def survival_rate(self, agents: list[AgentState]) -> float:
        """Founders alive now, divided by all founders."""
        alive = {agent.agent_id for agent in agents if agent.is_alive}
        return sum(i in alive for i in self.founder_ids) / max(1, len(self.founder_ids))

"""Who lives in the village: the only code that adds agents or lets them die."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from village_sim.agents.models import AgentState
from village_sim.cognition.curriculum import AutonomousCurriculum
from village_sim.cognition.experiment_designer import ExperimentDesigner
from village_sim.cognition.grammar import EmergentGrammar
from village_sim.cognition.learned_tom import ToMManager
from village_sim.cognition.meta_reasoner import MetaReasoner
from village_sim.cognition.metacognition import MetacognitiveMonitor
from village_sim.cognition.narrative_identity import NarrativeSelf
from village_sim.memory import MemoryEvent, MemoryStore
from village_sim.rng import RngStreams
from village_sim.simulation.coefficients import COEFFICIENTS
from village_sim.world.grid import SpatialGrid
from village_sim.world.models import WorldState

# AgentState field -> how to make the module that belongs in it.
AGENT_MODULES: dict[str, Callable[[AgentState, RngStreams], Any]] = {
    "metacognitive_monitor": lambda agent, streams: MetacognitiveMonitor(),
    "tom_manager": lambda agent, streams: ToMManager(agent.agent_id),
    "narrative_self": lambda agent, streams: NarrativeSelf(),
    "experiment_designer": lambda agent, streams: ExperimentDesigner(),
    "meta_reasoner": lambda agent, streams: MetaReasoner(),
    "autonomous_curriculum": lambda agent, streams: AutonomousCurriculum(),
    "emergent_grammar": lambda agent, streams: EmergentGrammar(
        streams.get(f"grammar/{agent.agent_id}")
    ),
}


def equip_agent(agent: AgentState, streams: RngStreams) -> None:
    """Give an agent every module it does not have yet."""
    for field, make in AGENT_MODULES.items():
        if getattr(agent, field) is None:
            setattr(agent, field, make(agent, streams))


def cause_of_decline(agent: AgentState) -> str:
    """Why an agent whose health ran out without an attack died."""
    if agent.hunger > 0.95:
        return "starvation"
    if agent.fatigue > 0.95:
        return "exhaustion"
    if agent.age > agent.max_age * 0.8:
        return "old_age"
    return "poor_health"


class Population:
    """Founders, children, migrants and reloaded agents all join through ``add``.

    The dead stay in ``agents`` with ``is_alive`` False, because metrics and
    genealogy still need them.
    """

    MOURNING_ATTACHMENT = 0.7
    DESPAIR_ON_DEATH = 0.4

    def __init__(
        self,
        world: WorldState,
        memory_store: MemoryStore,
        streams: RngStreams,
        agent_grid: SpatialGrid[AgentState],
        setups: Sequence[Callable[[AgentState], None]] = (),
    ) -> None:
        self.world = world
        self.memory_store = memory_store
        self.streams = streams
        self.agent_grid = agent_grid
        self.setups = setups  # what an experiment does to everyone who joins
        self.agents: list[AgentState] = []

    def add(self, agent: AgentState, controller: str | None = None) -> None:
        """Let an agent join; ``controller`` replaces the one it came with."""
        if any(other.agent_id == agent.agent_id for other in self.agents):
            raise ValueError(f"an agent called {agent.agent_id!r} already lives here")
        if controller is not None:
            agent.controller_type = controller
        equip_agent(agent, self.streams)
        for setup in self.setups:
            setup(agent)
        self.agents.append(agent)
        # Norms count the population in the database, so newcomers must be there
        # at once and not only after the next save.
        self.memory_store.save_agents([agent])

    def kill(self, agent: AgentState, cause: str, killer: AgentState | None = None) -> None:
        """End a life: record it, let friends mourn, and take the body off the map."""
        if not agent.is_alive:
            return
        agent.is_alive = False
        agent.goal = "dead"
        agent.suicidal_ideation = False
        self.agent_grid.discard(agent)

        involved = [agent.agent_id] + ([killer.agent_id] if killer else [])
        self.memory_store.record_event(
            MemoryEvent(
                tick=self.world.tick,
                location=self.world.location_key_at(agent.position) or agent.home_key,
                agents_involved=involved,
                event_type="agent_death",
                emotional_intensity=1.0,
                summary=f"{agent.name} died ({cause.replace('_', ' ')}).",
                metadata={
                    "age": agent.age,
                    "cause": cause,
                    "killer": killer.agent_id if killer else None,
                },
            )
        )
        for other in self.agents:
            if not other.is_alive:
                continue
            other.tom_manager.forget(agent.agent_id)
            if other.attachment_of(agent.agent_id) > self.MOURNING_ATTACHMENT:
                other.update_emotions(
                    grief_delta=COEFFICIENTS["emotional"].GRIEF_ON_DEATH,
                    despair_delta=self.DESPAIR_ON_DEATH,
                )
                other.experiences.append(
                    {
                        "type": "death",
                        "name": agent.name,
                        "tick": self.world.tick,
                        "cause": cause,
                    }
                )

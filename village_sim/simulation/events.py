from __future__ import annotations

import random
from dataclasses import dataclass, field

from village_sim.agents.models import AgentState
from village_sim.config import SimulationConfig
from village_sim.memory.store import MemoryStore
from village_sim.world.models import GridPosition, WorldState, WorldStimulus


@dataclass
class GeneratedEvent:
    event_type: str
    location_key: str
    intensity: float
    summary: str
    involved_agents: list[str] = field(default_factory=list)
    metadata: dict[str, object] = field(default_factory=dict)


class WorldEventOrchestrator:
    def __init__(self, config: SimulationConfig, rng: random.Random) -> None:
        self.config = config
        self.rng = rng

    def generate(self, world: WorldState, agents: list[AgentState], memory_store: MemoryStore) -> list[GeneratedEvent]:
        generated: list[GeneratedEvent] = []

        if self.rng.random() < self.config.forest_noise_chance:
            generated.append(self._noise_in_forest(world))

        if self.rng.random() < self.config.shortage_chance:
            generated.append(self._resource_shortage(world))

        if self.rng.random() < self.config.conflict_chance:
            conflict_event = self._agent_conflict(world, agents, memory_store)
            if conflict_event is not None:
                generated.append(conflict_event)

        return generated

    def _noise_in_forest(self, world: WorldState) -> GeneratedEvent:
        forest = world.locations["forest"]
        position = self.rng.choice(forest.cells)
        intensity = self.rng.uniform(0.45, 0.85)
        stimulus = WorldStimulus(
            event_type="noise_in_forest",
            location_key="forest",
            position=position,
            intensity=intensity,
            summary="A sharp noise echoes between the trees.",
            expires_at=world.tick + 4,
        )
        world.add_stimulus(stimulus)
        return GeneratedEvent(
            event_type="noise_in_forest",
            location_key="forest",
            intensity=intensity,
            summary="A sharp noise echoes between the trees.",
            metadata={"source_type": "world_random"},
        )

    def _resource_shortage(self, world: WorldState) -> GeneratedEvent:
        location_key = self.rng.choice(["field", "tavern"])
        area = world.locations[location_key]
        world.resource_shortages[location_key] = world.tick + 8
        world.consume_resource(location_key, 0.25)
        stimulus = WorldStimulus(
            event_type="resource_shortage",
            location_key=location_key,
            position=area.center,
            intensity=0.65,
            summary=f"Supplies at the {area.label.lower()} suddenly tighten.",
            expires_at=world.tick + 8,
        )
        world.add_stimulus(stimulus)
        return GeneratedEvent(
            event_type="resource_shortage",
            location_key=location_key,
            intensity=0.65,
            summary=f"Supplies at the {area.label.lower()} suddenly tighten.",
            metadata={"source_type": "world_random"},
        )

    def _agent_conflict(
        self,
        world: WorldState,
        agents: list[AgentState],
        memory_store: MemoryStore,
    ) -> GeneratedEvent | None:
        agents = [agent for agent in agents if agent.is_alive]
        nearby_pairs: list[tuple[float, AgentState, AgentState]] = []
        for index, first in enumerate(agents):
            for second in agents[index + 1 :]:
                if first.position.distance_to(second.position) > 1:
                    continue
                mutual_trust = (first.trust_of(second.agent_id) + second.trust_of(first.agent_id)) / 2
                if mutual_trust >= 0.58:
                    continue
                nearby_pairs.append((1.0 - mutual_trust, first, second))

        if not nearby_pairs:
            return None

        _, first, second = max(nearby_pairs, key=lambda item: item[0])
        past_conflicts = [
            event
            for event in memory_store.recent_events_for_pair(first.agent_id, second.agent_id, limit=4)
            if event.event_type == "agent_conflict"
        ]
        intensity = min(0.95, 0.45 + (0.08 * len(past_conflicts)) + self.rng.uniform(0.05, 0.20))
        position = GridPosition(x=first.position.x, y=first.position.y)
        world.add_stimulus(
            WorldStimulus(
                event_type="agent_conflict",
                location_key=world.location_key_at(position) or first.home_key,
                position=position,
                intensity=intensity,
                summary=f"{first.name} and {second.name} slip into a heated argument.",
                expires_at=world.tick + 3,
                involved_agents=[first.agent_id, second.agent_id],
            )
        )

        first.update_emotions(fear_delta=0.14 + (0.03 * len(past_conflicts)), calm_delta=-0.10)
        second.update_emotions(fear_delta=0.14 + (0.03 * len(past_conflicts)), calm_delta=-0.10)
        first.update_trust(second.agent_id, -0.18)
        second.update_trust(first.agent_id, -0.18)
        first.update_familiarity(second.agent_id, 0.04)
        second.update_familiarity(first.agent_id, 0.04)
        first.update_resentment(second.agent_id, 0.22)
        second.update_resentment(first.agent_id, 0.22)
        first.update_attachment(second.agent_id, -0.06)
        second.update_attachment(first.agent_id, -0.06)

        return GeneratedEvent(
            event_type="agent_conflict",
            location_key=world.location_key_at(position) or first.home_key,
            intensity=intensity,
            summary=f"{first.name} and {second.name} slip into a heated argument.",
            involved_agents=[first.agent_id, second.agent_id],
            metadata={"source_type": "social_tension", "previous_conflicts": len(past_conflicts)},
        )

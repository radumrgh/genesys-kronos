from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from village_sim.world.models import GridPosition

if TYPE_CHECKING:
    from village_sim.agents.models import AgentState
    from village_sim.world.models import WorldState


# Integer codes for terrain types in the sensory grid
TERRAIN_CODES: dict[str, int] = {
    "unknown": 0,
    "house": 1,
    "well": 2,
    "tavern": 3,
    "field": 4,
    "forest": 5,
    "quarry": 6,
    "meadow": 7,
    "archive": 8,
    "shrine": 9,
}


@dataclass
class SensoryField:
    """A 5x5 local perception grid centered on the agent.

    Each cell contains:
    - terrain_code: integer encoding of LocationType (0 = unknown/empty)
    - agent_presence: 1.0 if another agent occupies this cell, else 0.0
    - stimulus_intensity: max intensity of any stimulus at this cell
    - resource_level: normalized resource level if this cell is part of a resource location
    """

    size: int = 5
    center_offset: int = 2
    terrain: list[list[int]] = field(default_factory=list)
    agent_presence: list[list[float]] = field(default_factory=list)
    stimulus_intensity: list[list[float]] = field(default_factory=list)
    resource_level: list[list[float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.terrain:
            self._init_grids()

    def _init_grids(self) -> None:
        s = self.size
        self.terrain = [[0] * s for _ in range(s)]
        self.agent_presence = [[0.0] * s for _ in range(s)]
        self.stimulus_intensity = [[0.0] * s for _ in range(s)]
        self.resource_level = [[0.0] * s for _ in range(s)]

    def flatten(self) -> list[float]:
        """Return a flat feature vector suitable for neural nets."""
        features: list[float] = []
        for y in range(self.size):
            for x in range(self.size):
                features.append(float(self.terrain[y][x]) / 9.0)
                features.append(self.agent_presence[y][x])
                features.append(self.stimulus_intensity[y][x])
                features.append(self.resource_level[y][x])
        return features


class SensoryFieldGenerator:
    """Builds SensoryField instances from world state and agent position."""

    @staticmethod
    def generate(
        agent: AgentState,
        world: WorldState,
        all_agents: list[AgentState],
        size: int = 5,
    ) -> SensoryField:
        field = SensoryField(size=size)
        offset = size // 2
        agent_positions = {
            (a.position.x, a.position.y)
            for a in all_agents
            if a.is_alive and a.agent_id != agent.agent_id
        }

        # Build a quick stimulus lookup by position
        stimulus_map: dict[tuple[int, int], float] = {}
        for stim in world.active_stimuli:
            key = (stim.position.x, stim.position.y)
            stimulus_map[key] = max(stimulus_map.get(key, 0.0), stim.intensity)

        for dy in range(-offset, offset + 1):
            for dx in range(-offset, offset + 1):
                gx = agent.position.x + dx
                gy = agent.position.y + dy
                fx = dx + offset
                fy = dy + offset

                if gx < 0 or gy < 0 or gx >= world.width or gy >= world.height:
                    # Out of bounds — mark as unknown / void
                    field.terrain[fy][fx] = 0
                    continue

                pos = GridPosition(gx, gy)
                loc_key = world.location_key_at(pos)
                if loc_key:
                    area = world.locations.get(loc_key)
                    if area:
                        code = TERRAIN_CODES.get(area.kind.value, 0)
                        field.terrain[fy][fx] = code
                        field.resource_level[fy][fx] = world.available_resource(loc_key)
                else:
                    field.terrain[fy][fx] = 0

                if (gx, gy) in agent_positions:
                    field.agent_presence[fy][fx] = 1.0

                field.stimulus_intensity[fy][fx] = stimulus_map.get((gx, gy), 0.0)

        return field

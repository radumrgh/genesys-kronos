from __future__ import annotations

from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from village_sim.world.grid import SpatialGrid

from dataclasses import dataclass, field
from enum import Enum


@dataclass(frozen=True)
class GridPosition:
    x: int
    y: int
    z: int = 0

    def clamp(self, width: int, height: int, depth: int = 1) -> "GridPosition":
        return GridPosition(
            max(0, min(width - 1, self.x)),
            max(0, min(height - 1, self.y)),
            max(0, min(depth - 1, self.z)),
        )

    def distance_to(self, other: "GridPosition") -> int:
        return abs(self.x - other.x) + abs(self.y - other.y) + abs(self.z - other.z)

    def step_toward(
        self, target: "GridPosition", width: int, height: int, depth: int = 1
    ) -> "GridPosition":
        if self == target:
            return self

        dx = 0 if target.x == self.x else (1 if target.x > self.x else -1)
        dy = 0 if target.y == self.y else (1 if target.y > self.y else -1)
        dz = 0 if target.z == self.z else (1 if target.z > self.z else -1)

        # Prioritize the largest delta
        deltas = [
            (abs(target.x - self.x), dx, dy, dz, "x"),
            (abs(target.y - self.y), dx, dy, dz, "y"),
            (abs(target.z - self.z), dx, dy, dz, "z"),
        ]
        deltas.sort(reverse=True)
        for _, sdx, sdy, sdz, axis in deltas:
            if axis == "x" and sdx != 0:
                return GridPosition(self.x + sdx, self.y, self.z).clamp(
                    width, height, depth
                )
            if axis == "y" and sdy != 0:
                return GridPosition(self.x, self.y + sdy, self.z).clamp(
                    width, height, depth
                )
            if axis == "z" and sdz != 0:
                return GridPosition(self.x, self.y, self.z + sdz).clamp(
                    width, height, depth
                )
        return GridPosition(self.x + dx, self.y + dy, self.z + dz).clamp(
            width, height, depth
        )

    def to_dict(self) -> dict[str, int]:
        d: dict[str, int] = {"x": self.x, "y": self.y}
        if self.z != 0:
            d["z"] = self.z
        return d

    @classmethod
    def from_dict(cls, payload: dict[str, int]) -> "GridPosition":
        return cls(x=payload["x"], y=payload["y"], z=payload.get("z", 0))


class LocationType(str, Enum):
    HOUSE = "house"
    WELL = "well"
    TAVERN = "tavern"
    FIELD = "field"
    FOREST = "forest"
    QUARRY = "quarry"
    MEADOW = "meadow"
    ARCHIVE = "archive"
    SHRINE = "shrine"


@dataclass
class LocationArea:
    key: str
    kind: LocationType
    label: str
    cells: list[GridPosition]
    _cell_set: set[GridPosition] = field(default_factory=set, init=False, repr=False)
    _center: GridPosition | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self._cell_set = set(self.cells)

    @property
    def center(self) -> GridPosition:
        if not self.cells:
            return GridPosition(0, 0, 0)
        if self._center is None:
            x = round(sum(cell.x for cell in self.cells) / len(self.cells))
            y = round(sum(cell.y for cell in self.cells) / len(self.cells))
            self._center = GridPosition(x=x, y=y)
        return self._center

    def contains(self, position: GridPosition) -> bool:
        return position in self._cell_set

    def to_dict(self) -> dict[str, object]:
        return {
            "key": self.key,
            "kind": self.kind.value,
            "label": self.label,
            "cells": [cell.to_dict() for cell in self.cells],
        }

    def to_persisted_dict(self) -> dict[str, object]:
        return {
            "key": self.key,
            "kind": self.kind.value,
            "label": self.label,
            "cells": [cell.to_dict() for cell in self.cells],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> "LocationArea":
        return cls(
            key=str(payload["key"]),
            kind=LocationType(str(payload["kind"])),
            label=str(payload["label"]),
            cells=[GridPosition.from_dict(cell) for cell in payload["cells"]],  # type: ignore[arg-type]
        )


@dataclass
class WorldStimulus:
    event_type: str
    location_key: str
    position: GridPosition
    intensity: float
    summary: str
    expires_at: int
    involved_agents: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "event_type": self.event_type,
            "location_key": self.location_key,
            "position": self.position.to_dict(),
            "intensity": self.intensity,
            "summary": self.summary,
            "expires_at": self.expires_at,
            "involved_agents": list(self.involved_agents),
        }

    def to_persisted_dict(self) -> dict[str, object]:
        return {
            "event_type": self.event_type,
            "location_key": self.location_key,
            "position": self.position.to_dict(),
            "intensity": self.intensity,
            "summary": self.summary,
            "expires_at": self.expires_at,
            "involved_agents": self.involved_agents,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> "WorldStimulus":
        return cls(
            event_type=str(payload["event_type"]),
            location_key=str(payload["location_key"]),
            position=GridPosition.from_dict(payload["position"]),  # type: ignore[arg-type]
            intensity=float(payload["intensity"]),
            summary=str(payload["summary"]),
            expires_at=int(payload["expires_at"]),
            involved_agents=list(payload.get("involved_agents", [])),
        )


@dataclass
class WorldState:
    width: int
    height: int
    tick: int
    day_length: int
    locations: dict[str, LocationArea]
    resource_levels: dict[str, float]
    resource_shortages: dict[str, int] = field(default_factory=dict)
    active_stimuli: list[WorldStimulus] = field(default_factory=list)
    public_funds: dict[str, int] = field(default_factory=lambda: {"food": 0, "wood": 0})
    shared_manuscripts: list[dict[str, Any]] = field(default_factory=list)
    depth: int = 16
    voxel_world: Any | None = None
    _stimuli_grid: SpatialGrid[WorldStimulus] | None = field(
        default=None, init=False, repr=False
    )
    _position_to_location_key: dict[GridPosition, str] = field(
        default_factory=dict, init=False, repr=False
    )
    _locations_by_kind_index: dict[LocationType, tuple[LocationArea, ...]] = field(
        default_factory=dict, init=False, repr=False
    )
    _target_cell_cache: dict[tuple[str, GridPosition], GridPosition] = field(
        default_factory=dict, init=False, repr=False
    )

    def __post_init__(self) -> None:
        self._rebuild_location_indexes()

    @property
    def stimuli_grid(self) -> SpatialGrid[WorldStimulus]:
        if self._stimuli_grid is None:
            from village_sim.world.grid import SpatialGrid

            self._stimuli_grid = SpatialGrid()
            for s in self.active_stimuli:
                self._stimuli_grid.add(s.position, s)
        return self._stimuli_grid

    @property
    def hour_of_day(self) -> int:
        return self.tick % self.day_length

    @property
    def is_night(self) -> bool:
        return self.hour_of_day < 6 or self.hour_of_day >= 18

    def _rebuild_location_indexes(self) -> None:
        position_to_location_key: dict[GridPosition, str] = {}
        locations_by_kind: dict[LocationType, list[LocationArea]] = {
            location_type: [] for location_type in LocationType
        }

        for key, area in self.locations.items():
            locations_by_kind.setdefault(area.kind, []).append(area)
            for cell in area.cells:
                position_to_location_key[cell] = key

        self._position_to_location_key = position_to_location_key
        self._locations_by_kind_index = {
            kind: tuple(areas) for kind, areas in locations_by_kind.items() if areas
        }

    def advance_tick(self) -> None:
        self.tick += 1
        self.active_stimuli = [
            stimulus
            for stimulus in self.active_stimuli
            if stimulus.expires_at > self.tick
        ]
        self._stimuli_grid = None  # Force rebuild
        self.resource_shortages = {
            location_key: expires_at
            for location_key, expires_at in self.resource_shortages.items()
            if expires_at > self.tick
        }

        # Level 5: Continuous regeneration
        # Field: +0.08/tick (~2.0 per day)
        self.resource_levels["field"] = min(
            2.0, self.resource_levels.get("field", 0.0) + 0.08
        )
        # Tavern: +0.04/tick (~1.0 per day)
        self.resource_levels["tavern"] = min(
            1.5, self.resource_levels.get("tavern", 0.0) + 0.04
        )
        # Forest: +0.06/tick (~1.5 per day)
        self.resource_levels["forest"] = min(
            2.5, self.resource_levels.get("forest", 0.0) + 0.06
        )
        # Quarry: slow replenishment
        self.resource_levels["quarry"] = min(
            1.4, self.resource_levels.get("quarry", 0.0) + 0.03
        )
        # Meadow: faster herb regrowth
        self.resource_levels["meadow"] = min(
            1.6, self.resource_levels.get("meadow", 0.0) + 0.05
        )
        self.resource_levels["well"] = 1.0

    def location_key_at(self, position: GridPosition) -> str | None:
        return self._position_to_location_key.get(position)

    def locations_by_kind(self, kind: LocationType) -> list[LocationArea]:
        return list(self._locations_by_kind_index.get(kind, ()))

    def nearest_location(
        self, kind: LocationType, origin: GridPosition
    ) -> LocationArea | None:
        candidates = self._locations_by_kind_index.get(kind, ())
        if not candidates:
            return None
        return min(candidates, key=lambda area: origin.distance_to(area.center))

    def target_cell(self, location_key: str, origin: GridPosition) -> GridPosition:
        cache_key = (location_key, origin)
        cached = self._target_cell_cache.get(cache_key)
        if cached is not None:
            return cached

        area = self.locations[location_key]
        target = min(area.cells, key=lambda cell: origin.distance_to(cell))
        self._target_cell_cache[cache_key] = target
        return target

    def resource_multiplier(self, location_key: str) -> float:
        return 0.35 if location_key in self.resource_shortages else 1.0

    def available_resource(self, location_key: str) -> float:
        return self.resource_levels.get(location_key, 0.0) * self.resource_multiplier(
            location_key
        )

    def consume_resource(self, location_key: str, amount: float) -> None:
        self.resource_levels[location_key] = max(
            0.0, self.resource_levels.get(location_key, 0.0) - amount
        )

    def add_stimulus(self, stimulus: WorldStimulus) -> None:
        self.active_stimuli.append(stimulus)
        if self._stimuli_grid:
            self._stimuli_grid.add(stimulus.position, stimulus)

    def nearby_stimuli(
        self, position: GridPosition, radius: int = 5
    ) -> list[WorldStimulus]:
        return self.stimuli_grid.query_radius(position, radius)

    # --- Voxel World helpers ---

    def block_at(self, position: GridPosition) -> Any:
        """Return the block type at the given position if voxel_world is set."""
        if self.voxel_world is None:
            return None
        from village_sim.voxel import BlockType

        return self.voxel_world.get_block(position.x, position.y, position.z)

    def is_solid(self, position: GridPosition) -> bool:
        """Check if the block at position is solid."""
        if self.voxel_world is None:
            return False
        return self.voxel_world.is_solid(position.x, position.y, position.z)

    def set_block(self, position: GridPosition, block: Any) -> None:
        """Set a block at the given position."""
        if self.voxel_world is not None:
            self.voxel_world.set_block(position.x, position.y, position.z, block)

    def harvest_block(self, position: GridPosition) -> str | None:
        """Harvest the block at position, returning the item name or None."""
        if self.voxel_world is None:
            return None
        from village_sim.voxel import BLOCK_PROPERTIES, BlockType

        block = self.voxel_world.get_block(position.x, position.y, position.z)
        if block is None or block == BlockType.AIR:
            return None
        props = BLOCK_PROPERTIES.get(block, {})
        if not props.get("harvestable", False):
            return None
        # Map block types to inventory items
        block_to_item = {
            BlockType.DIRT: "dirt",
            BlockType.STONE: "stone",
            BlockType.GRASS: "dirt",
            BlockType.WOOD: "wood",
            BlockType.LEAVES: "leaves",
            BlockType.SAND: "sand",
            BlockType.ORE_COAL: "coal",
            BlockType.ORE_IRON: "iron_ore",
        }
        item = block_to_item.get(block)
        if item is not None:
            # Replace with AIR
            self.voxel_world.set_block(
                position.x, position.y, position.z, BlockType.AIR
            )
        return item

    def to_dict(self) -> dict[str, object]:
        d: dict[str, object] = {
            "width": self.width,
            "height": self.height,
            "tick": self.tick,
            "day_length": self.day_length,
            "locations": {key: area.to_dict() for key, area in self.locations.items()},
            "resource_levels": dict(self.resource_levels),
            "resource_shortages": dict(self.resource_shortages),
            "active_stimuli": [stimulus.to_dict() for stimulus in self.active_stimuli],
            "public_funds": dict(self.public_funds),
            "shared_manuscripts": [dict(m) for m in self.shared_manuscripts],
        }
        if self.depth != 16:
            d["depth"] = self.depth
        return d

    def to_persisted_dict(self) -> dict[str, object]:
        return {
            "width": self.width,
            "height": self.height,
            "tick": self.tick,
            "day_length": self.day_length,
            "locations": {
                key: area.to_persisted_dict() for key, area in self.locations.items()
            },
            "resource_levels": self.resource_levels,
            "resource_shortages": self.resource_shortages,
            "active_stimuli": [
                stimulus.to_persisted_dict() for stimulus in self.active_stimuli
            ],
            "public_funds": self.public_funds,
            "shared_manuscripts": self.shared_manuscripts,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> "WorldState":
        return cls(
            width=int(payload["width"]),
            height=int(payload["height"]),
            tick=int(payload["tick"]),
            day_length=int(payload["day_length"]),
            locations={
                key: LocationArea.from_dict(value)
                for key, value in payload["locations"].items()  # type: ignore[union-attr]
            },
            resource_levels={
                key: float(value) for key, value in payload["resource_levels"].items()
            },  # type: ignore[union-attr]
            resource_shortages={
                key: int(value)
                for key, value in payload.get("resource_shortages", {}).items()  # type: ignore[union-attr]
            },
            active_stimuli=[
                WorldStimulus.from_dict(item)
                for item in payload.get("active_stimuli", [])  # type: ignore[arg-type]
            ],
            public_funds=payload.get("public_funds", {"food": 0, "wood": 0}),  # type: ignore[arg-type]
            shared_manuscripts=payload.get("shared_manuscripts", []),  # type: ignore[arg-type]
            depth=int(payload.get("depth", 16)),  # type: ignore[arg-type]
        )

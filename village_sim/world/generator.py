from __future__ import annotations

import random
from village_sim.config import SimulationConfig
from village_sim.world.models import (
    GridPosition,
    LocationArea,
    LocationType,
    WorldState,
)


def _rectangle(x1: int, y1: int, x2: int, y2: int) -> list[GridPosition]:
    return [
        GridPosition(x=x, y=y) for x in range(x1, x2 + 1) for y in range(y1, y2 + 1)
    ]


def build_default_world(config: SimulationConfig) -> WorldState:
    """Builds a hardcoded village for testing/scenarios."""
    locations = {
        "house_0": LocationArea(
            "house_0", LocationType.HOUSE, "North House", _rectangle(13, 14, 14, 15)
        ),
        "house_1": LocationArea(
            "house_1", LocationType.HOUSE, "East House", _rectangle(17, 14, 18, 15)
        ),
        "house_2": LocationArea(
            "house_2", LocationType.HOUSE, "South House", _rectangle(13, 18, 14, 19)
        ),
        "house_3": LocationArea(
            "house_3", LocationType.HOUSE, "West House", _rectangle(17, 18, 18, 19)
        ),
        "well": LocationArea(
            "well", LocationType.WELL, "Village Well", _rectangle(20, 17, 21, 18)
        ),
        "tavern": LocationArea(
            "tavern",
            LocationType.TAVERN,
            "Copper Cup Tavern",
            _rectangle(23, 16, 26, 20),
        ),
        "field": LocationArea(
            "field", LocationType.FIELD, "South Field", _rectangle(10, 26, 18, 34)
        ),
        "forest": LocationArea(
            "forest",
            LocationType.FOREST,
            "Whispering Forest",
            _rectangle(24, 6, 34, 16),
        ),
    }
    return _finalize_world(config, locations)


def build_procedural_world(config: SimulationConfig, rng: random.Random) -> WorldState:
    """Generates a village layout procedurally."""
    width, height = config.width, config.height
    busy_cells: set[tuple[int, int]] = set()

    def is_area_clear(cells: list[GridPosition]) -> bool:
        return not any((c.x, c.y) in busy_cells for c in cells)

    def mark_busy(cells: list[GridPosition]):
        for c in cells:
            busy_cells.add((c.x, c.y))

    def find_clear_area(w: int, h: int, random_tries: int = 50) -> list[GridPosition] | None:
        max_x = width - w - 2
        max_y = height - h - 2
        if max_x < 2 or max_y < 2:
            return None

        for _ in range(random_tries):
            px = rng.randint(2, max_x)
            py = rng.randint(2, max_y)
            cells = _rectangle(px, py, px + w - 1, py + h - 1)
            if is_area_clear(cells):
                return cells

        # Fall back to a deterministic scan so core locations still exist on
        # smaller maps where random packing can strand larger regions.
        for py in range(2, max_y + 1):
            for px in range(2, max_x + 1):
                cells = _rectangle(px, py, px + w - 1, py + h - 1)
                if is_area_clear(cells):
                    return cells

        return None

    locations: dict[str, LocationArea] = {}

    # 1. Place Well (The heart of the village, roughly central)
    well_x, well_y = width // 2, height // 2
    well_cells = _rectangle(well_x, well_y, well_x + 1, well_y + 1)
    locations["well"] = LocationArea(
        "well", LocationType.WELL, "Village Well", well_cells
    )
    mark_busy(well_cells)

    # 2. Place Large Interest Points before houses so core resource areas are
    # not squeezed out on compact maps.
    poi_configs = [
        ("forest", LocationType.FOREST, "Dark Woods", 8, 8),
        ("field", LocationType.FIELD, "Open Field", 6, 6),
        ("quarry", LocationType.QUARRY, "Stone Quarry", 4, 4),
        ("meadow", LocationType.MEADOW, "Herbs Meadow", 4, 4),
        ("tavern", LocationType.TAVERN, "Village Tavern", 3, 3),
        ("archive", LocationType.ARCHIVE, "The Great Archive", 3, 3),
        ("shrine", LocationType.SHRINE, "Ancient Shrine", 2, 2),
    ]

    for key, kind, label, w, h in poi_configs:
        p_cells = find_clear_area(w, h)
        if p_cells is None:
            raise ValueError(
                f"Unable to place required location '{key}' on a {width}x{height} map."
            )
        locations[key] = LocationArea(key, kind, label, p_cells)
        mark_busy(p_cells)

    # 3. Place Houses around the well
    house_count = config.starting_agents
    tries = 0
    placed_houses = 0
    while placed_houses < house_count and tries < 100:
        tries += 1
        # Random radius and angle logic proxy
        radius = rng.randint(4, 10)
        hx = int(
            well_x + radius * 1.5 * (1.0 if rng.random() > 0.5 else -1.0) * rng.random()
        )
        hy = int(
            well_y + radius * 1.5 * (1.0 if rng.random() > 0.5 else -1.0) * rng.random()
        )

        # Clamp to bounds
        hx, hy = max(2, min(width - 4, hx)), max(2, min(height - 4, hy))
        h_cells = _rectangle(hx, hy, hx + 1, hy + 1)

        if is_area_clear(h_cells):
            key = f"house_{placed_houses}"
            locations[key] = LocationArea(
                key, LocationType.HOUSE, f"House {placed_houses}", h_cells
            )
            mark_busy(h_cells)
            placed_houses += 1

    if placed_houses < house_count:
        house_candidates: list[tuple[float, int, int]] = []
        for hy in range(2, height - 3):
            for hx in range(2, width - 3):
                h_cells = _rectangle(hx, hy, hx + 1, hy + 1)
                if not is_area_clear(h_cells):
                    continue
                distance_to_well = abs(hx - well_x) + abs(hy - well_y)
                house_candidates.append((distance_to_well, hx, hy))

        for _, hx, hy in sorted(house_candidates):
            if placed_houses >= house_count:
                break
            h_cells = _rectangle(hx, hy, hx + 1, hy + 1)
            if not is_area_clear(h_cells):
                continue
            key = f"house_{placed_houses}"
            locations[key] = LocationArea(
                key, LocationType.HOUSE, f"House {placed_houses}", h_cells
            )
            mark_busy(h_cells)
            placed_houses += 1

    if placed_houses < house_count:
        raise ValueError(
            f"Unable to place {house_count} houses on a {width}x{height} map."
        )

    return _finalize_world(config, locations)


def _finalize_world(
    config: SimulationConfig, locations: dict[str, LocationArea]
) -> WorldState:
    resource_levels = {
        "well": 1.0,
        "tavern": 0.85,
        "field": 1.0,
        "forest": 0.30,
        "quarry": 0.9,
        "meadow": 0.8,
        "archive": 1.0,
        "shrine": 1.0,
    }
    # Ensure any resource-bearing location has resource levels
    for key, loc in locations.items():
        if (
            loc.kind
            in {
                LocationType.TAVERN,
                LocationType.FIELD,
                LocationType.WELL,
                LocationType.FOREST,
                LocationType.QUARRY,
                LocationType.MEADOW,
            }
            and key not in resource_levels
        ):
            resource_levels[key] = 1.0

    return WorldState(
        width=config.width,
        height=config.height,
        tick=0,
        day_length=config.day_length,
        locations=locations,
        resource_levels=resource_levels,
    )

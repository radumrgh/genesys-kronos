from __future__ import annotations

from collections import defaultdict
from typing import Generic, TypeVar, Iterable

from village_sim.world.models import GridPosition

T = TypeVar("T")

class SpatialGrid(Generic[T]):
    """
    A simple spatial grid for O(1) bucketing of entities by position.
    Since we have a fixed grid, each bucket can represent a single tile or a 2x2 area.
    For Genesys World, a 1:1 tile mapping is efficient enough for N < 1000.
    """
    def __init__(self) -> None:
        self.cells: dict[tuple[int, int], list[T]] = defaultdict(list)

    def clear(self) -> None:
        self.cells.clear()

    def add(self, position: GridPosition, item: T) -> None:
        self.cells[(position.x, position.y)].append(item)

    def remove(self, position: GridPosition, item: T) -> None:
        bucket = self.cells.get((position.x, position.y))
        if bucket and item in bucket:
            bucket.remove(item)

    def query_radius(self, origin: GridPosition, radius: int) -> list[T]:
        """Returns items within Manhattan distance 'radius' from origin."""
        results = []
        # We only iterate over the bounding box of the radius
        for dx in range(-radius, radius + 1):
            for dy in range(-(radius - abs(dx)), (radius - abs(dx)) + 1):
                x = origin.x + dx
                y = origin.y + dy
                bucket = self.cells.get((x, y))
                if bucket:
                    results.extend(bucket)
        return results

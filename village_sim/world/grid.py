from __future__ import annotations

from collections import defaultdict
from typing import Generic, TypeVar

from village_sim.world.models import GridPosition

T = TypeVar("T")


class SpatialGrid(Generic[T]):
    """
    A simple spatial grid for O(1) bucketing of entities by position.
    3D-aware: buckets are keyed by (x, y, z).
    For Genesys Kronos, a 1:1 tile mapping is efficient enough for N < 1000.
    """

    def __init__(self) -> None:
        self.cells: dict[tuple[int, int, int], list[T]] = defaultdict(list)

    def clear(self) -> None:
        self.cells.clear()

    def add(self, position: GridPosition, item: T) -> None:
        self.cells[(position.x, position.y, position.z)].append(item)

    def remove(self, position: GridPosition, item: T) -> None:
        bucket = self.cells.get((position.x, position.y, position.z))
        if bucket and item in bucket:
            bucket.remove(item)

    def discard(self, item: T) -> None:
        """Remove an item wherever it is; it may have moved since it was added."""
        for bucket in self.cells.values():
            if item in bucket:
                bucket.remove(item)

    def query_radius(self, origin: GridPosition, radius: int) -> list[T]:
        """Returns items within Manhattan distance 'radius' from origin."""
        results = []
        # 3D Manhattan ball iteration
        for dx in range(-radius, radius + 1):
            for dy in range(-(radius - abs(dx)), (radius - abs(dx)) + 1):
                for dz in range(
                    -(radius - abs(dx) - abs(dy)),
                    (radius - abs(dx) - abs(dy)) + 1,
                ):
                    x = origin.x + dx
                    y = origin.y + dy
                    z = origin.z + dz
                    bucket = self.cells.get((x, y, z))
                    if bucket:
                        results.extend(bucket)
        return results

from __future__ import annotations

import heapq
from typing import TYPE_CHECKING

from village_sim.world.models import GridPosition

if TYPE_CHECKING:
    from village_sim.agents.models import AgentState
    from village_sim.world.models import WorldState


class AStarPathfinder:
    """A* pathfinding with optional danger-cost weighting from agent beliefs."""

    DIRECTIONS = [(0, 1, 0), (0, -1, 0), (1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1)]

    def __init__(self, world: WorldState) -> None:
        self.world = world
        self._obstacle_cache: set[tuple[int, int, int]] | None = None

    def clear_cache(self) -> None:
        self._obstacle_cache = None

    def _build_obstacles(self) -> set[tuple[int, int, int]]:
        if self._obstacle_cache is not None:
            return self._obstacle_cache
        obstacles: set[tuple[int, int, int]] = set()
        for loc in self.world.locations.values():
            if loc.kind.value == "quarry":
                xs = {c.x for c in loc.cells}
                ys = {c.y for c in loc.cells}
                zs = {c.z for c in loc.cells}
                min_x, max_x = min(xs), max(xs)
                min_y, max_y = min(ys), max(ys)
                min_z, max_z = min(zs), max(zs)
                for cell in loc.cells:
                    is_border = cell.x in (min_x, max_x) or cell.y in (min_y, max_y)
                    if max_z > min_z:
                        is_border = is_border or cell.z in (min_z, max_z)
                    if is_border:
                        obstacles.add((cell.x, cell.y, cell.z))
        self._obstacle_cache = obstacles
        return obstacles

    def _cell_cost(
        self,
        pos: tuple[int, int, int],
        danger_beliefs: dict[tuple[int, int, int], float],
    ) -> float:
        base = 1.0
        danger = danger_beliefs.get(pos, 0.0)
        return base + danger * 3.0

    def find_path(
        self,
        start: GridPosition,
        goal: GridPosition,
        danger_beliefs: dict[tuple[int, int, int], float] | None = None,
        max_iterations: int = 1500,
    ) -> list[GridPosition] | None:
        """Return a list of positions from start to goal, or None if no path."""
        if start == goal:
            return [start]

        danger_beliefs = danger_beliefs or {}
        obstacles = self._build_obstacles()
        width, height, depth = (
            self.world.width,
            self.world.height,
            getattr(self.world, "depth", 16),
        )

        start_t = (start.x, start.y, start.z)
        goal_t = (goal.x, goal.y, goal.z)

        open_set: list[tuple[float, int, tuple[int, int, int]]] = []
        counter = 0
        heapq.heappush(open_set, (0.0, counter, start_t))

        came_from: dict[tuple[int, int, int], tuple[int, int, int]] = {}
        g_score: dict[tuple[int, int, int], float] = {start_t: 0.0}
        f_score: dict[tuple[int, int, int], float] = {
            start_t: abs(start.x - goal.x)
            + abs(start.y - goal.y)
            + abs(start.z - goal.z)
        }

        closed: set[tuple[int, int, int]] = set()

        while open_set:
            _, _, current = heapq.heappop(open_set)

            if current == goal_t:
                path: list[tuple[int, int, int]] = []
                while current in came_from:
                    path.append(current)
                    current = came_from[current]
                path.append(start_t)
                path.reverse()
                return [GridPosition(x, y, z) for x, y, z in path]

            if current in closed:
                continue
            closed.add(current)

            if len(closed) > max_iterations:
                return None

            cx, cy, cz = current
            for dx, dy, dz in self.DIRECTIONS:
                nx, ny, nz = cx + dx, cy + dy, cz + dz
                neighbor = (nx, ny, nz)

                if (
                    nx < 0
                    or ny < 0
                    or nz < 0
                    or nx >= width
                    or ny >= height
                    or nz >= depth
                ):
                    continue
                if neighbor in obstacles and neighbor != goal_t:
                    continue

                tentative_g = g_score[current] + self._cell_cost(
                    neighbor, danger_beliefs
                )

                if tentative_g < g_score.get(neighbor, float("inf")):
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score[neighbor] = (
                        tentative_g
                        + abs(nx - goal.x)
                        + abs(ny - goal.y)
                        + abs(nz - goal.z)
                    )
                    counter += 1
                    heapq.heappush(open_set, (f_score[neighbor], counter, neighbor))

        return None

    def next_step(
        self,
        start: GridPosition,
        goal: GridPosition,
        danger_beliefs: dict[tuple[int, int, int], float] | None = None,
    ) -> GridPosition:
        """Return the first step toward goal, or the start if already there / blocked."""
        path = self.find_path(start, goal, danger_beliefs)
        if path and len(path) > 1:
            return path[1]
        return start

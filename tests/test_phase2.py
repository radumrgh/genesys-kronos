from __future__ import annotations

import pytest

from village_sim.cognition.action_invention import (
    ActionInventionTracker,
    AgentActionInvention,
    MacroAction,
)
from village_sim.cognition.perception import SensoryField, SensoryFieldGenerator
from village_sim.world.models import (
    GridPosition,
    LocationArea,
    LocationType,
    WorldState,
)
from village_sim.world.pathfinding import AStarPathfinder


# ---------------------------------------------------------------------------
# Sensory Field
# ---------------------------------------------------------------------------


class TestSensoryFieldGenerator:
    def _make_world(self) -> WorldState:
        locations = {
            "well": LocationArea(
                "well",
                LocationType.WELL,
                "Well",
                [GridPosition(2, 2), GridPosition(3, 2)],
            ),
            "field": LocationArea(
                "field", LocationType.FIELD, "Field", [GridPosition(1, 1)]
            ),
            "forest": LocationArea(
                "forest",
                LocationType.FOREST,
                "Forest",
                [GridPosition(4, 4), GridPosition(4, 5)],
            ),
        }
        return WorldState(
            width=6,
            height=6,
            tick=0,
            day_length=24,
            locations=locations,
            resource_levels={"field": 0.5, "well": 1.0},
        )

    def test_generates_5x5_grid(self):
        world = self._make_world()
        agent = type(
            "A",
            (),
            {
                "agent_id": "a1",
                "position": GridPosition(2, 2),
                "is_alive": True,
            },
        )()
        field = SensoryFieldGenerator.generate(agent, world, [agent], size=5)
        assert field.size == 5
        assert len(field.terrain) == 5
        assert len(field.terrain[0]) == 5

    def test_center_cell_matches_agent_position(self):
        world = self._make_world()
        agent = type(
            "A",
            (),
            {
                "agent_id": "a1",
                "position": GridPosition(2, 2),
                "is_alive": True,
            },
        )()
        field = SensoryFieldGenerator.generate(agent, world, [agent], size=5)
        center = field.center_offset
        # Terrain code for well = 2
        assert field.terrain[center][center] == 2

    def test_agent_presence_detected(self):
        world = self._make_world()
        agent1 = type(
            "A",
            (),
            {
                "agent_id": "a1",
                "position": GridPosition(2, 2),
                "is_alive": True,
            },
        )()
        agent2 = type(
            "A",
            (),
            {
                "agent_id": "a2",
                "position": GridPosition(3, 2),
                "is_alive": True,
            },
        )()
        field = SensoryFieldGenerator.generate(agent1, world, [agent1, agent2], size=5)
        center = field.center_offset
        # agent2 is at (3,2) which is offset (+1, 0) from agent1 at (2,2)
        assert field.agent_presence[center][center + 1] == 1.0

    def test_flatten_returns_correct_length(self):
        world = self._make_world()
        agent = type(
            "A",
            (),
            {
                "agent_id": "a1",
                "position": GridPosition(2, 2),
                "is_alive": True,
            },
        )()
        field = SensoryFieldGenerator.generate(agent, world, [agent], size=5)
        flat = field.flatten()
        # 5x5 grid, 4 features per cell = 100
        assert len(flat) == 100


# ---------------------------------------------------------------------------
# Action Invention
# ---------------------------------------------------------------------------


class TestActionInventionTracker:
    def test_no_macro_without_repetition(self):
        tracker = ActionInventionTracker()
        for _ in range(5):
            tracker.record_primitive("move", 0.2)
            tracker.record_primitive("gather", 0.3)
        macro = tracker.try_promote(10)
        assert macro is None

    def test_macro_promoted_after_repetition(self):
        tracker = ActionInventionTracker()
        seq = ["move", "gather", "eat"]
        for _ in range(4):
            for action in seq:
                tracker.record_primitive(action, 0.3)
        macro = tracker.try_promote(20)
        assert macro is not None
        assert macro.sequence == seq
        assert macro.name == "macro_move_gather_eat"

    def test_macro_not_duplicated(self):
        tracker = ActionInventionTracker()
        seq = ["move", "gather", "eat"]
        for _ in range(4):
            for action in seq:
                tracker.record_primitive(action, 0.3)
        macro1 = tracker.try_promote(10)
        assert macro1 is not None
        macro2 = tracker.try_promote(11)
        assert macro2 is None

    def test_state_dict_roundtrip(self):
        tracker = ActionInventionTracker()
        for _ in range(4):
            for action in ["move", "gather", "eat"]:
                tracker.record_primitive(action, 0.3)
        tracker.try_promote(10)

        state = tracker.state_dict()
        tracker2 = ActionInventionTracker()
        tracker2.load_state_dict(state)
        assert len(tracker2.macros) == 1


class TestAgentActionInvention:
    def test_get_or_create(self):
        registry = AgentActionInvention()
        t1 = registry.get_or_create("a1")
        t2 = registry.get_or_create("a1")
        assert t1 is t2


# ---------------------------------------------------------------------------
# A* Pathfinding
# ---------------------------------------------------------------------------


class TestAStarPathfinder:
    def _make_world(self) -> WorldState:
        locations = {
            "well": LocationArea(
                "well", LocationType.WELL, "Well", [GridPosition(2, 2)]
            ),
            "quarry": LocationArea(
                "quarry",
                LocationType.QUARRY,
                "Quarry",
                [
                    GridPosition(3, 0),
                    GridPosition(4, 0),
                    GridPosition(3, 1),
                    GridPosition(4, 1),
                ],
            ),
        }
        return WorldState(
            width=6,
            height=6,
            tick=0,
            day_length=24,
            locations=locations,
            resource_levels={"well": 1.0},
        )

    def test_direct_path_no_obstacles(self):
        world = self._make_world()
        pf = AStarPathfinder(world)
        path = pf.find_path(GridPosition(0, 0), GridPosition(2, 2))
        assert path is not None
        assert path[0] == GridPosition(0, 0)
        assert path[-1] == GridPosition(2, 2)
        # Manhattan distance = 4, path should be 5 nodes long
        assert len(path) == 5

    def test_avoids_obstacles(self):
        world = self._make_world()
        pf = AStarPathfinder(world)
        # Start below quarry, goal at (3,0) which is inside quarry
        start = GridPosition(3, 3)
        goal = GridPosition(3, 0)
        path = pf.find_path(start, goal)
        assert path is not None
        # Quarry cells are (3,0), (4,0), (3,1), (4,1) — border includes all of them
        # Since all quarry cells are obstacles, path must go around except the goal
        quarry_cells = {(3, 0), (4, 0), (3, 1), (4, 1)}
        for pos in path[:-1]:  # all but the goal
            assert (pos.x, pos.y) not in quarry_cells

    def test_next_step_returns_first_move(self):
        world = self._make_world()
        pf = AStarPathfinder(world)
        step = pf.next_step(GridPosition(0, 0), GridPosition(2, 2))
        assert step == GridPosition(1, 0) or step == GridPosition(0, 1)

    def test_danger_beliefs_increase_cost(self):
        world = self._make_world()
        pf = AStarPathfinder(world)
        # Two possible paths from (0,0) to (2,2): via (1,0) or via (0,1)
        # Make (1,0) dangerous
        danger = {(1, 0): 1.0}
        path = pf.find_path(
            GridPosition(0, 0), GridPosition(2, 2), danger_beliefs=danger
        )
        assert path is not None
        # Should avoid (1,0) because it's expensive
        assert GridPosition(1, 0) not in path

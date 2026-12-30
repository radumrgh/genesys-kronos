from __future__ import annotations


from village_sim.world.models import GridPosition
from village_sim.world.grid import SpatialGrid


class TestGridPosition3D:
    def test_default_z_is_zero(self):
        pos = GridPosition(1, 2)
        assert pos.z == 0

    def test_distance_3d(self):
        a = GridPosition(0, 0, 0)
        b = GridPosition(1, 2, 3)
        assert a.distance_to(b) == 6

    def test_clamp_3d(self):
        pos = GridPosition(10, 10, 10)
        clamped = pos.clamp(5, 5, 5)
        assert clamped == GridPosition(4, 4, 4)

    def test_step_toward_3d(self):
        pos = GridPosition(0, 0, 0)
        target = GridPosition(2, 1, 3)
        step = pos.step_toward(target, 10, 10, 10)
        assert step.distance_to(target) < pos.distance_to(target)

    def test_serialization_omits_zero_z(self):
        pos = GridPosition(1, 2)
        d = pos.to_dict()
        assert "z" not in d

    def test_deserialization_missing_z(self):
        pos = GridPosition.from_dict({"x": 1, "y": 2})
        assert pos.z == 0


class TestSpatialGrid3D:
    def test_add_and_query_2d_backward_compat(self):
        grid = SpatialGrid[str]()
        grid.add(GridPosition(1, 2), "a")
        results = grid.query_radius(GridPosition(1, 2), 1)
        assert "a" in results

    def test_query_radius_3d(self):
        grid = SpatialGrid[str]()
        grid.add(GridPosition(0, 0, 0), "origin")
        grid.add(GridPosition(0, 0, 2), "above")
        grid.add(GridPosition(0, 0, 5), "far")
        results = grid.query_radius(GridPosition(0, 0, 0), 3)
        assert "origin" in results
        assert "above" in results
        assert "far" not in results

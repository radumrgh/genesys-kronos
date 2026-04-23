from __future__ import annotations

import pytest
import torch

from village_sim.cognition.visual_perception import VisualRenderer, VisualPerception
from village_sim.world.physics import PhysicsBody, ContinuousMovement
from village_sim.world.models import (
    GridPosition,
    LocationArea,
    LocationType,
    WorldState,
)
from village_sim.cognition.continuous_actions import ContinuousActionSpace


class TestPhysicsBody:
    def test_initial_position(self):
        body = PhysicsBody(x=2.5, y=3.5)
        assert body.position == GridPosition(3, 4)

    def test_apply_force_and_move(self):
        body = PhysicsBody(x=2.0, y=2.0)
        body.apply_force(1.0, 0.0)
        body.step(dt=1.0, world_width=10, world_height=10)
        assert body.x > 2.0
        assert body.y == 2.0

    def test_friction_slows_down(self):
        body = PhysicsBody(x=5.0, y=5.0)
        body.vx = 1.0
        body.step(dt=1.0, world_width=10, world_height=10)
        assert body.vx < 1.0

    def test_boundary_collision(self):
        body = PhysicsBody(x=0.5, y=5.0)
        body.vx = -1.0
        body.step(dt=1.0, world_width=10, world_height=10)
        assert body.x >= 0.0
        assert body.vx >= 0.0


class TestContinuousActionSpace:
    def test_choose_action_shape(self):
        cas = ContinuousActionSpace("a1")
        state = torch.randn(128)
        action = cas.choose_action(state)
        assert "force_x" in action
        assert "force_y" in action
        assert abs(action["force_x"]) <= 1.0

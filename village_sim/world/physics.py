from __future__ import annotations

import math
from typing import Any

from village_sim.world.models import GridPosition


class PhysicsBody:
    """Continuous-position physics body with velocity, inertia, and friction.

    Replaces the discrete GridPosition model for agents that opt into
    continuous movement. Position is stored as float (x, y); rendering
    and grid lookups round to nearest integer cell.
    """

    FRICTION = 0.85
    MAX_SPEED = 3.0
    MIN_SPEED = 0.05
    MASS = 1.0

    def __init__(self, x: float = 0.0, y: float = 0.0) -> None:
        self.x = float(x)
        self.y = float(y)
        self.vx = 0.0
        self.vy = 0.0
        self.ax = 0.0
        self.ay = 0.0

    @property
    def position(self) -> GridPosition:
        """Return the integer grid cell currently occupied."""
        return GridPosition(int(self.x + 0.5), int(self.y + 0.5))

    def apply_force(self, fx: float, fy: float) -> None:
        """Apply an instantaneous force (acceleration)."""
        self.ax += fx / self.MASS
        self.ay += fy / self.MASS

    def step(
        self, dt: float = 1.0, world_width: int = 40, world_height: int = 40
    ) -> None:
        """Integrate one physics step with Euler integration."""
        # Update velocity from acceleration
        self.vx += self.ax * dt
        self.vy += self.ay * dt

        # Apply friction
        self.vx *= self.FRICTION
        self.vy *= self.FRICTION

        # Clamp speed
        speed = math.hypot(self.vx, self.vy)
        if speed > self.MAX_SPEED:
            scale = self.MAX_SPEED / speed
            self.vx *= scale
            self.vy *= scale

        # Stop if too slow
        if speed < self.MIN_SPEED:
            self.vx = 0.0
            self.vy = 0.0

        # Update position
        self.x += self.vx * dt
        self.y += self.vy * dt

        # World boundary collision (bounce)
        if self.x < 0:
            self.x = 0
            self.vx = abs(self.vx) * 0.3
        elif self.x >= world_width:
            self.x = world_width - 1
            self.vx = -abs(self.vx) * 0.3

        if self.y < 0:
            self.y = 0
            self.vy = abs(self.vy) * 0.3
        elif self.y >= world_height:
            self.y = world_height - 1
            self.vy = -abs(self.vy) * 0.3

        # Reset acceleration for next step
        self.ax = 0.0
        self.ay = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "x": self.x,
            "y": self.y,
            "vx": self.vx,
            "vy": self.vy,
        }

    @classmethod
    def from_dict(cls, data: dict[str, float]) -> "PhysicsBody":
        body = cls(x=data.get("x", 0.0), y=data.get("y", 0.0))
        body.vx = data.get("vx", 0.0)
        body.vy = data.get("vy", 0.0)
        return body


class ContinuousMovement:
    """Action handler for continuous movement using physics integration.

    Agents apply force vectors instead of discrete 'move' actions.
    The force is integrated through PhysicsBody to produce smooth,
    inertia-based locomotion.
    """

    FORCE_SCALE = 0.5
    ENERGY_COST_PER_FORCE = 0.02
    FATIGUE_COST_PER_SPEED = 0.005

    @classmethod
    def apply_action(
        cls,
        agent,
        force_x: float,
        force_y: float,
        world_width: int,
        world_height: int,
    ) -> str:
        """Apply a continuous force to the agent and integrate physics.

        Returns a log line describing the movement.
        """
        if not hasattr(agent, "physics_body") or agent.physics_body is None:
            # Fallback: create physics body on first use
            from village_sim.world.physics import PhysicsBody

            pos = getattr(agent, "position", GridPosition(0, 0))
            agent.physics_body = PhysicsBody(x=float(pos.x), y=float(pos.y))

        body = agent.physics_body
        old_pos = body.position

        # Clamp force magnitude
        mag = math.hypot(force_x, force_y)
        if mag > 1.0:
            force_x /= mag
            force_y /= mag

        body.apply_force(force_x * cls.FORCE_SCALE, force_y * cls.FORCE_SCALE)
        body.step(dt=1.0, world_width=world_width, world_height=world_height)

        # Sync integer position for backward compatibility
        agent.position = body.position

        # Biological costs scale with speed
        speed = math.hypot(body.vx, body.vy)
        agent.update_needs(
            energy_delta=-cls.ENERGY_COST_PER_FORCE * mag,
            fatigue_delta=cls.FATIGUE_COST_PER_SPEED * speed,
        )

        new_pos = body.position
        if new_pos != old_pos:
            agent.last_action = "move"
            return (
                f"{agent.name:<5} move_cont   -> "
                f"({body.x:.1f},{body.y:.1f}) v=({body.vx:.2f},{body.vy:.2f}) | "
                f"force=({force_x:.2f},{force_y:.2f})"
            )
        else:
            agent.last_action = "rest"
            return (
                f"{agent.name:<5} rest_cont   -> "
                f"stationary at ({body.x:.1f},{body.y:.1f})"
            )

    @classmethod
    def stop(cls, agent) -> None:
        """Bring the agent to a halt."""
        if hasattr(agent, "physics_body") and agent.physics_body is not None:
            agent.physics_body.vx = 0.0
            agent.physics_body.vy = 0.0

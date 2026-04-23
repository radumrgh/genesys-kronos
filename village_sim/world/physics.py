from __future__ import annotations

import math
from typing import Any

from village_sim.world.models import GridPosition


class PhysicsBody:
    """Continuous-position physics body with velocity, inertia, friction, and gravity.

    3D-aware: supports (x, y, z) position with gravity on the z-axis.
    For backward compatibility, z defaults to 0 and gravity can be disabled
    by setting gravity to 0.
    """

    FRICTION = 0.85
    MAX_SPEED = 3.0
    MIN_SPEED = 0.05
    MASS = 1.0
    GRAVITY = -0.5  # per-tick gravity acceleration
    GROUND_LEVEL = 0.0

    def __init__(self, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> None:
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)
        self.vx = 0.0
        self.vy = 0.0
        self.vz = 0.0
        self.ax = 0.0
        self.ay = 0.0
        self.az = 0.0

    @property
    def position(self) -> GridPosition:
        """Return the integer grid cell currently occupied."""
        return GridPosition(int(self.x + 0.5), int(self.y + 0.5), int(self.z + 0.5))

    def apply_force(self, fx: float, fy: float, fz: float = 0.0) -> None:
        """Apply an instantaneous force (acceleration)."""
        self.ax += fx / self.MASS
        self.ay += fy / self.MASS
        self.az += fz / self.MASS

    def step(
        self,
        dt: float = 1.0,
        world_width: int = 40,
        world_height: int = 40,
        world_depth: int = 16,
        gravity_enabled: bool = True,
    ) -> None:
        """Integrate one physics step with Euler integration."""
        # Apply gravity
        if gravity_enabled:
            self.az += self.GRAVITY

        # Update velocity from acceleration
        self.vx += self.ax * dt
        self.vy += self.ay * dt
        self.vz += self.az * dt

        # Apply friction (horizontal only; air resistance on z is lighter)
        self.vx *= self.FRICTION
        self.vy *= self.FRICTION
        self.vz *= 0.95  # lighter air resistance

        # Clamp horizontal speed
        h_speed = math.hypot(self.vx, self.vy)
        if h_speed > self.MAX_SPEED:
            scale = self.MAX_SPEED / h_speed
            self.vx *= scale
            self.vy *= scale

        # Clamp total speed (including vertical)
        total_speed = math.sqrt(self.vx**2 + self.vy**2 + self.vz**2)
        if total_speed > self.MAX_SPEED * 1.5:
            scale = (self.MAX_SPEED * 1.5) / total_speed
            self.vx *= scale
            self.vy *= scale
            self.vz *= scale

        # Stop if too slow
        if total_speed < self.MIN_SPEED:
            self.vx = 0.0
            self.vy = 0.0
            self.vz = 0.0

        # Update position
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.z += self.vz * dt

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

        if self.z < self.GROUND_LEVEL:
            self.z = self.GROUND_LEVEL
            self.vz = abs(self.vz) * 0.1  # damped ground bounce
        elif self.z >= world_depth:
            self.z = world_depth - 1
            self.vz = -abs(self.vz) * 0.3

        # Reset acceleration for next step
        self.ax = 0.0
        self.ay = 0.0
        self.az = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "x": self.x,
            "y": self.y,
            "z": self.z,
            "vx": self.vx,
            "vy": self.vy,
            "vz": self.vz,
        }

    @classmethod
    def from_dict(cls, data: dict[str, float]) -> "PhysicsBody":
        body = cls(
            x=data.get("x", 0.0),
            y=data.get("y", 0.0),
            z=data.get("z", 0.0),
        )
        body.vx = data.get("vx", 0.0)
        body.vy = data.get("vy", 0.0)
        body.vz = data.get("vz", 0.0)
        return body


class ContinuousMovement:
    """Action handler for continuous movement using physics integration.

    3D-aware: agents apply force vectors (fx, fy, fz) instead of discrete
    'move' actions. Gravity is applied automatically on the z-axis.
    """

    FORCE_SCALE = 0.5
    ENERGY_COST_PER_FORCE = 0.02
    FATIGUE_COST_PER_SPEED = 0.005
    JUMP_IMPULSE = 3.0

    @classmethod
    def apply_action(
        cls,
        agent,
        force_x: float,
        force_y: float,
        force_z: float = 0.0,
        world_width: int = 40,
        world_height: int = 40,
        world_depth: int = 16,
    ) -> str:
        """Apply a continuous force to the agent and integrate physics.

        Returns a log line describing the movement.
        """
        if not hasattr(agent, "physics_body") or agent.physics_body is None:
            # Fallback: create physics body on first use
            from village_sim.world.physics import PhysicsBody

            pos = getattr(agent, "position", GridPosition(0, 0))
            agent.physics_body = PhysicsBody(
                x=float(pos.x), y=float(pos.y), z=float(pos.z)
            )

        body = agent.physics_body
        old_pos = body.position

        # Clamp horizontal force magnitude
        h_mag = math.hypot(force_x, force_y)
        if h_mag > 1.0:
            force_x /= h_mag
            force_y /= h_mag

        # Jump impulse: only if grounded
        if force_z > 0.5 and body.z <= PhysicsBody.GROUND_LEVEL + 0.1:
            body.vz = cls.JUMP_IMPULSE
            force_z = 0.0

        body.apply_force(
            force_x * cls.FORCE_SCALE,
            force_y * cls.FORCE_SCALE,
            force_z * cls.FORCE_SCALE,
        )
        body.step(
            dt=1.0,
            world_width=world_width,
            world_height=world_height,
            world_depth=world_depth,
        )

        # Sync integer position for backward compatibility
        agent.position = body.position

        # Biological costs scale with total speed
        speed = math.sqrt(body.vx**2 + body.vy**2 + body.vz**2)
        agent.update_needs(
            energy_delta=-cls.ENERGY_COST_PER_FORCE * h_mag,
            fatigue_delta=cls.FATIGUE_COST_PER_SPEED * speed,
        )

        new_pos = body.position
        if new_pos != old_pos:
            agent.last_action = "move"
            return (
                f"{agent.name:<5} move_cont   -> "
                f"({body.x:.1f},{body.y:.1f},{body.z:.1f}) "
                f"v=({body.vx:.2f},{body.vy:.2f},{body.vz:.2f}) | "
                f"force=({force_x:.2f},{force_y:.2f},{force_z:.2f})"
            )
        else:
            agent.last_action = "rest"
            return (
                f"{agent.name:<5} rest_cont   -> "
                f"stationary at ({body.x:.1f},{body.y:.1f},{body.z:.1f})"
            )

    @classmethod
    def stop(cls, agent) -> None:
        """Bring the agent to a halt."""
        if hasattr(agent, "physics_body") and agent.physics_body is not None:
            agent.physics_body.vx = 0.0
            agent.physics_body.vy = 0.0
            agent.physics_body.vz = 0.0

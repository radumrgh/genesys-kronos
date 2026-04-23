from __future__ import annotations

import math
from typing import Optional

from village_sim.world.models import GridPosition
from village_sim.world.physics import PhysicsBody
from village_sim.voxel import VoxelWorld, BlockType, BLOCK_PROPERTIES


class MobilityEngine:
    """Advanced mobility: swimming, climbing, elytra gliding.

    Modifies PhysicsBody behavior based on the voxel block the agent is in
    or adjacent to.
    """

    SWIM_BUOYANCY = 0.4
    SWIM_FRICTION = 0.6
    SWIM_MAX_SPEED = 1.5
    CLIMB_SPEED = 0.8
    ELYTRA_GLIDE_GRAVITY = -0.08
    ELYTRA_GLIDE_FRICTION = 0.98
    ELYTRA_FORWARD_BOOST = 0.3

    def __init__(self, voxel_world: Optional[VoxelWorld]):
        self.voxel_world = voxel_world

    def update_physics(
        self,
        body: PhysicsBody,
        force_x: float,
        force_y: float,
        force_z: float,
        world_width: int,
        world_height: int,
        world_depth: int,
        has_elytra: bool = False,
        elytra_deployed: bool = False,
    ) -> None:
        """Apply mobility-specific physics modifications before standard integration."""
        if self.voxel_world is None:
            return

        pos = body.position

        # Check what block the agent is standing in / on
        block_at = self.voxel_world.get_block(pos.x, pos.y, pos.z)
        block_below = self.voxel_world.get_block(pos.x, pos.y - 1, pos.z)

        # --- Swimming ---
        if block_at == BlockType.WATER:
            self._apply_swimming(body, force_x, force_y, force_z)
            return  # Skip normal physics

        # --- Elytra Gliding ---
        if has_elytra and elytra_deployed and body.vz < 0:
            self._apply_gliding(body, force_x, force_y)
            body.step(
                dt=1.0,
                world_width=world_width,
                world_height=world_height,
                world_depth=world_depth,
                gravity_enabled=False,  # We handle gravity manually for glide
            )
            # Apply glide gravity manually
            body.vz += self.ELYTRA_GLIDE_GRAVITY
            return

        # --- Climbing ---
        if self._is_adjacent_to_climbable(pos):
            self._apply_climbing(body, force_z)

    def _apply_swimming(
        self, body: PhysicsBody, force_x: float, force_y: float, force_z: float
    ) -> None:
        """Swimming physics: buoyancy counters gravity, slower movement."""
        # Override gravity with buoyancy
        body.az = self.SWIM_BUOYANCY

        # Apply forces with water friction
        body.apply_force(force_x * 0.5, force_y * 0.5, force_z * 0.5)

        # Integrate with swimming parameters
        body.vx += body.ax
        body.vy += body.ay
        body.vz += body.az

        body.vx *= self.SWIM_FRICTION
        body.vy *= self.SWIM_FRICTION
        body.vz *= self.SWIM_FRICTION

        # Clamp swim speed
        h_speed = math.hypot(body.vx, body.vy)
        if h_speed > self.SWIM_MAX_SPEED:
            scale = self.SWIM_MAX_SPEED / h_speed
            body.vx *= scale
            body.vy *= scale

        body.vz = max(-0.5, min(0.5, body.vz))

        body.x += body.vx
        body.y += body.vy
        body.z += body.vz

        # Reset acceleration
        body.ax = 0.0
        body.ay = 0.0
        body.az = 0.0

    def _is_adjacent_to_climbable(self, pos: GridPosition) -> bool:
        """Check if any adjacent block is climbable (ladder/vine)."""
        if self.voxel_world is None:
            return False

        for dx, dy, dz in [
            (1, 0, 0),
            (-1, 0, 0),
            (0, 1, 0),
            (0, -1, 0),
            (0, 0, 1),
            (0, 0, -1),
        ]:
            block = self.voxel_world.get_block(pos.x + dx, pos.y + dy, pos.z + dz)
            if block is not None and BLOCK_PROPERTIES.get(block, {}).get(
                "climbable", False
            ):
                return True
        return False

    def _apply_climbing(self, body: PhysicsBody, force_z: float) -> None:
        """Climbing physics: vertical movement is direct, no gravity."""
        if abs(force_z) > 0.1:
            body.vz = math.copysign(self.CLIMB_SPEED, force_z)
        else:
            body.vz = 0.0
        # Counteract gravity while climbing
        body.az = 0.0

    def _apply_gliding(self, body: PhysicsBody, force_x: float, force_y: float) -> None:
        """Elytra gliding: reduced gravity, forward momentum preservation."""
        # Preserve and slightly boost horizontal momentum
        h_speed = math.hypot(body.vx, body.vy)
        if h_speed > 0.1:
            body.vx *= self.ELYTRA_GLIDE_FRICTION
            body.vy *= self.ELYTRA_GLIDE_FRICTION
            body.vx += force_x * self.ELYTRA_FORWARD_BOOST
            body.vy += force_y * self.ELYTRA_FORWARD_BOOST

    def can_deploy_elytra(self, body: PhysicsBody) -> bool:
        """Elytra can only deploy when falling (vz < 0) and not on ground."""
        return body.vz < -0.1 and body.z > PhysicsBody.GROUND_LEVEL + 0.5


class ElytraEquipment:
    """Simple elytra tracker for an agent."""

    def __init__(self):
        self.has_elytra = False
        self.deployed = False
        self.durability = 0
        self.max_durability = 432

    def equip(self) -> None:
        self.has_elytra = True
        self.durability = self.max_durability

    def tick(self) -> bool:
        """Return True if elytra broke this tick."""
        if not self.has_elytra or not self.deployed:
            return False
        self.durability -= 1
        if self.durability <= 0:
            self.has_elytra = False
            self.deployed = False
            return True
        return False

    def state_dict(self) -> dict:
        return {
            "has_elytra": self.has_elytra,
            "deployed": self.deployed,
            "durability": self.durability,
        }

    def load_state_dict(self, state: dict) -> None:
        self.has_elytra = state.get("has_elytra", False)
        self.deployed = state.get("deployed", False)
        self.durability = state.get("durability", 0)


__all__ = ["MobilityEngine", "ElytraEquipment"]

from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Set, Tuple

from village_sim.world.models import GridPosition
from village_sim.voxel import VoxelWorld, BlockType, BLOCK_PROPERTIES


class RedstoneEngine:
    """Simple redstone circuit simulation engine.

    Tracks power levels across redstone components and handles
    propagation, inversion, delay, and actuation.
    """

    MAX_POWER = 15
    PROPAGATION_DISTANCE = 15

    def __init__(self, voxel_world: VoxelWorld):
        self.voxel_world = voxel_world
        self._power: Dict[GridPosition, int] = {}
        self._prev_power: Dict[GridPosition, int] = {}
        self._tick_count = 0

    def tick(self) -> List[str]:
        """Advance redstone simulation by one tick. Returns log lines."""
        self._tick_count += 1
        self._prev_power = dict(self._power)
        new_power: Dict[GridPosition, int] = {}
        observers: List[GridPosition] = []
        logs: List[str] = []

        # First pass: compute all powers
        for chunk in list(self.voxel_world.chunks.values()):
            for idx, block in enumerate(chunk.blocks):
                if block == BlockType.AIR:
                    continue
                props = BLOCK_PROPERTIES.get(block, {})
                if any(
                    k in props
                    for k in (
                        "redstone_source",
                        "redstone_inverted",
                        "conducts_redstone",
                        "redstone_delay",
                        "redstone_compare",
                        "redstone_observer",
                        "redstone_actuator",
                        "redstone_hopper",
                        "redstone_pulse",
                    )
                ):
                    lx = idx % chunk.SIZE
                    lz = (idx // chunk.SIZE) % chunk.SIZE
                    ly = idx // (chunk.SIZE * chunk.SIZE)
                    pos = GridPosition(
                        chunk.cx * chunk.SIZE + lx,
                        chunk.cy * chunk.SIZE + ly,
                        chunk.cz * chunk.SIZE + lz,
                    )
                    power = self._compute_power_at(pos, block)
                    new_power[pos] = power

                    if props.get("redstone_observer", False):
                        observers.append(pos)

        # Second pass: detect observers by comparing prev_power with new_power
        observers_fired = []
        for pos in observers:
            if self._detected_change(pos, new_power):
                new_power[pos] = self.MAX_POWER
                observers_fired.append(pos)

        self._power = new_power

        # Actuate components
        for pos, power in self._power.items():
            block = self.voxel_world.get_block(pos.x, pos.y, pos.z)
            props = BLOCK_PROPERTIES.get(block, {})

            if props.get("redstone_actuator", False) and power > 0:
                if block == BlockType.PISTON:
                    logs.append(f"piston at ({pos.x},{pos.y},{pos.z}) extends")
                elif block == BlockType.DISPENSER:
                    logs.append(f"dispenser at ({pos.x},{pos.y},{pos.z}) fires")

            if props.get("redstone_hopper", False):
                if power > 0:
                    logs.append(f"hopper at ({pos.x},{pos.y},{pos.z}) locked")
                else:
                    logs.append(f"hopper at ({pos.x},{pos.y},{pos.z}) transfers")

        if observers_fired:
            logs.append(f"{len(observers_fired)} observer(s) fired")

        return logs

    def _compute_power_at(self, pos: GridPosition, block: BlockType) -> int:
        """Compute the power level at a position based on neighbors."""
        props = BLOCK_PROPERTIES.get(block, {})

        # Sources always output max power
        if props.get("redstone_source", False):
            if props.get("redstone_pulse", False):
                # Buttons/pressure plates pulse for a few ticks
                return self.MAX_POWER if self._tick_count % 20 < 5 else 0
            if props.get("redstone_inverted", False):
                # Torch is on when no input
                input_power = self._max_neighbor_input(pos, exclude_sources=True)
                return 0 if input_power > 0 else self.MAX_POWER
            return self.MAX_POWER

        # Conductors (redstone dust) propagate with decay
        if props.get("conducts_redstone", False):
            source_power = self._max_neighbor_power(pos)
            return max(0, source_power - 1)

        # Repeaters amplify and delay
        if props.get("redstone_delay", False):
            input_power = self._max_neighbor_input(pos)
            return self.MAX_POWER if input_power > 0 else 0

        # Comparators preserve input power (simplified)
        if props.get("redstone_compare", False):
            return self._max_neighbor_input(pos)

        # Observers are handled in second pass; first pass gives 0
        if props.get("redstone_observer", False):
            return 0

        return 0

    def _neighbors(self, pos: GridPosition) -> list[GridPosition]:
        return [
            GridPosition(pos.x + 1, pos.y, pos.z),
            GridPosition(pos.x - 1, pos.y, pos.z),
            GridPosition(pos.x, pos.y + 1, pos.z),
            GridPosition(pos.x, pos.y - 1, pos.z),
            GridPosition(pos.x, pos.y, pos.z + 1),
            GridPosition(pos.x, pos.y, pos.z - 1),
        ]

    def _max_neighbor_power(self, pos: GridPosition) -> int:
        """Max redstone power from any neighbor."""
        max_p = 0
        for n_pos in self._neighbors(pos):
            max_p = max(max_p, self._prev_power.get(n_pos, 0))
        return max_p

    def _max_neighbor_input(
        self, pos: GridPosition, exclude_sources: bool = False
    ) -> int:
        """Max power from neighbors that are providing input (not just conducting)."""
        max_p = 0
        for n_pos in self._neighbors(pos):
            block = self.voxel_world.get_block(n_pos.x, n_pos.y, n_pos.z)
            props = BLOCK_PROPERTIES.get(block, {})
            if exclude_sources and props.get("redstone_source", False):
                continue
            max_p = max(max_p, self._prev_power.get(n_pos, 0))
        return max_p

    def _detected_change(
        self, pos: GridPosition, new_power: Dict[GridPosition, int]
    ) -> bool:
        """Observer: check if any neighbor power changed since last tick."""
        for n_pos in self._neighbors(pos):
            prev = self._prev_power.get(n_pos, 0)
            curr = new_power.get(n_pos, 0)
            if prev != curr:
                return True
        return False

    def get_power(self, pos: GridPosition) -> int:
        return self._power.get(pos, 0)

    def set_power(self, pos: GridPosition, power: int) -> None:
        self._power[pos] = max(0, min(self.MAX_POWER, power))

    def clear(self) -> None:
        self._power.clear()
        self._prev_power.clear()


class AutomationSystem:
    """Higher-level automation using redstone components."""

    def __init__(self, voxel_world: VoxelWorld, redstone_engine: RedstoneEngine):
        self.voxel_world = voxel_world
        self.redstone = redstone_engine
        self._inventories: Dict[GridPosition, Dict[str, int]] = {}

    def register_inventory(self, pos: GridPosition, items: Dict[str, int]) -> None:
        """Register an inventory at a position (e.g., chest, hopper)."""
        self._inventories[pos] = dict(items)

    def tick_hoppers(self) -> List[str]:
        """Process hopper item transfers."""
        logs = []
        for pos, items in list(self._inventories.items()):
            block = self.voxel_world.get_block(pos.x, pos.y, pos.z)
            if block != BlockType.HOPPER:
                continue

            # Check if hopper is locked (powered)
            if self.redstone.get_power(pos) > 0:
                continue

            # Try to transfer items downward
            below = GridPosition(pos.x, pos.y - 1, pos.z)
            if below in self._inventories:
                for item, count in list(items.items()):
                    if count > 0:
                        transfer = min(1, count)
                        items[item] -= transfer
                        self._inventories[below][item] = (
                            self._inventories[below].get(item, 0) + transfer
                        )
                        logs.append(
                            f"hopper at ({pos.x},{pos.y},{pos.z}) moved {transfer} {item} down"
                        )
                        break  # One item type per tick
        return logs

    def tick_dispensers(self) -> List[str]:
        """Process dispenser activation."""
        logs = []
        for pos, items in list(self._inventories.items()):
            block = self.voxel_world.get_block(pos.x, pos.y, pos.z)
            if block != BlockType.DISPENSER:
                continue

            if self.redstone.get_power(pos) > 0:
                # Eject one item
                for item, count in list(items.items()):
                    if count > 0:
                        items[item] -= 1
                        if items[item] <= 0:
                            del items[item]
                        logs.append(
                            f"dispenser at ({pos.x},{pos.y},{pos.z}) ejected {item}"
                        )
                        break
        return logs

    def get_inventory(self, pos: GridPosition) -> Dict[str, int]:
        return dict(self._inventories.get(pos, {}))


__all__ = ["RedstoneEngine", "AutomationSystem"]

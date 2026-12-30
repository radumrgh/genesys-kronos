from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from village_sim.world.models import GridPosition
from village_sim.voxel import BlockType


@dataclass
class RedstonePattern:
    """A learned causal pattern in redstone circuits."""

    pattern_id: str
    input_desc: str  # e.g., "lever ON"
    output_desc: str  # e.g., "piston extends"
    components: List[str]  # ["lever", "redstone_dust", "piston"]
    delay_ticks: int = 0
    confidence: float = 0.0  # 0-1, increases with repeated observations
    observed_count: int = 0


class RedstoneLearner:
    """Agent learns redstone circuit patterns by observing the RedstoneEngine.

    Over time, it builds a library of causal patterns:
    - "lever ON → redstone dust powers → piston extends (delay 0)"
    - "observer detects change → outputs pulse (delay 0)"
    - "repeater delays signal by 1-4 ticks"
    - "torch inverts: ON input → OFF output"

    These patterns can then be queried to design new circuits.
    """

    def __init__(self):
        self.patterns: Dict[str, RedstonePattern] = {}
        self._observation_buffer: List[Dict] = []  # recent observations
        self._buffer_size = 100
        self._pattern_counter = 0

    def observe_tick(
        self,
        prev_power: Dict[GridPosition, int],
        curr_power: Dict[GridPosition, int],
        block_types: Dict[GridPosition, BlockType],
    ) -> List[str]:
        """Observe one tick of redstone activity and learn patterns.

        Returns list of newly discovered pattern descriptions.
        """
        discoveries: List[str] = []

        # Detect all power transitions
        transitions = self._detect_transitions(prev_power, curr_power)

        for pos, old_p, new_p in transitions:
            block = block_types.get(pos)
            if block is None:
                continue

            # Pattern 1: Source activation → power output
            if new_p > 0 and old_p == 0:
                # Check if this source caused other components to activate
                caused = self._find_caused_activations(
                    pos, new_p, prev_power, curr_power, block_types
                )
                for caused_pos, caused_block in caused:
                    pattern_key = f"{block.name}_ON→{caused_block.name}_ON"
                    if pattern_key not in self.patterns:
                        self._pattern_counter += 1
                        self.patterns[pattern_key] = RedstonePattern(
                            pattern_id=f"pat_{self._pattern_counter}",
                            input_desc=f"{block.name} ON",
                            output_desc=f"{caused_block.name} activates",
                            components=[block.name, caused_block.name],
                            delay_ticks=0,
                            confidence=0.3,
                            observed_count=1,
                        )
                        discoveries.append(
                            f"Learned: {block.name} ON → {caused_block.name} activates"
                        )
                    else:
                        pat = self.patterns[pattern_key]
                        pat.observed_count += 1
                        pat.confidence = min(1.0, pat.confidence + 0.05)

            # Pattern 2: Inversion (torch)
            if block.name == "REDSTONE_TORCH" and new_p == 0 and old_p > 0:
                # Torch turned OFF — find what input caused it
                inputs = self._find_inputs(pos, prev_power, block_types)
                for inp_pos, inp_block in inputs:
                    pattern_key = f"{inp_block.name}_ON→torch_OFF"
                    if pattern_key not in self.patterns:
                        self._pattern_counter += 1
                        self.patterns[pattern_key] = RedstonePattern(
                            pattern_id=f"pat_{self._pattern_counter}",
                            input_desc=f"{inp_block.name} ON",
                            output_desc="redstone_torch turns OFF",
                            components=[inp_block.name, "redstone_torch"],
                            delay_ticks=0,
                            confidence=0.3,
                            observed_count=1,
                        )
                        discoveries.append(
                            f"Learned: {inp_block.name} ON → torch OFF (inversion)"
                        )
                    else:
                        pat = self.patterns[pattern_key]
                        pat.observed_count += 1
                        pat.confidence = min(1.0, pat.confidence + 0.05)

        # Buffer recent observations for temporal pattern detection
        self._observation_buffer.append(
            {
                "transitions": transitions,
                "power": dict(curr_power),
            }
        )
        if len(self._observation_buffer) > self._buffer_size:
            self._observation_buffer.pop(0)

        # Detect delay patterns (repeater)
        delay_discoveries = self._detect_delay_patterns()
        discoveries.extend(delay_discoveries)

        return discoveries

    def _detect_transitions(
        self,
        prev: Dict[GridPosition, int],
        curr: Dict[GridPosition, int],
    ) -> List[Tuple[GridPosition, int, int]]:
        """Find all positions where power changed."""
        all_pos = sorted(set(prev) | set(curr), key=lambda p: (p.x, p.y, p.z))
        result = []
        for pos in all_pos:
            old_p = prev.get(pos, 0)
            new_p = curr.get(pos, 0)
            if old_p != new_p:
                result.append((pos, old_p, new_p))
        return result

    def _find_caused_activations(
        self,
        source_pos: GridPosition,
        source_power: int,
        prev_power: Dict[GridPosition, int],
        curr_power: Dict[GridPosition, int],
        block_types: Dict[GridPosition, BlockType],
    ) -> List[Tuple[GridPosition, BlockType]]:
        """Find components that activated shortly after source_pos activated."""
        caused = []
        for pos, old_p, new_p in self._detect_transitions(prev_power, curr_power):
            if pos == source_pos:
                continue
            if new_p > 0 and old_p == 0:
                # Check proximity (Manhattan distance ≤ 2)
                if pos.distance_to(source_pos) <= 2:
                    block = block_types.get(pos)
                    if block:
                        caused.append((pos, block))
        return caused

    def _find_inputs(
        self,
        target_pos: GridPosition,
        prev_power: Dict[GridPosition, int],
        block_types: Dict[GridPosition, BlockType],
    ) -> List[Tuple[GridPosition, BlockType]]:
        """Find powered components adjacent to target that could be inputs."""
        inputs = []
        for pos, power in prev_power.items():
            if power > 0 and pos.distance_to(target_pos) <= 2:
                block = block_types.get(pos)
                if block:
                    inputs.append((pos, block))
        return inputs

    def _detect_delay_patterns(self) -> List[str]:
        """Detect repeater delay patterns from observation buffer."""
        discoveries = []
        if len(self._observation_buffer) < 3:
            return discoveries

        # Simple heuristic: look for activations that happen 1-4 ticks after input
        # This is a simplified version; a full version would track causal chains
        return discoveries

    def query(
        self, desired_output: str, min_confidence: float = 0.3
    ) -> List[RedstonePattern]:
        """Find patterns that produce the desired output.

        desired_output: e.g., "piston extends", "torch turns OFF"
        """
        results = []
        for pat in self.patterns.values():
            if desired_output.lower() in pat.output_desc.lower():
                if pat.confidence >= min_confidence:
                    results.append(pat)
        return sorted(results, key=lambda p: p.confidence, reverse=True)

    def query_by_input(
        self, input_desc: str, min_confidence: float = 0.3
    ) -> List[RedstonePattern]:
        """Find patterns that start with the given input."""
        results = []
        for pat in self.patterns.values():
            if input_desc.lower() in pat.input_desc.lower():
                if pat.confidence >= min_confidence:
                    results.append(pat)
        return sorted(results, key=lambda p: p.confidence, reverse=True)

    def get_recipe_for(self, output: str) -> Optional[List[str]]:
        """Return component list for building a circuit that produces output."""
        patterns = self.query(output)
        if not patterns:
            return None
        best = patterns[0]
        return best.components

    def state_dict(self) -> dict:
        return {
            "patterns": [
                {
                    "pattern_id": p.pattern_id,
                    "input_desc": p.input_desc,
                    "output_desc": p.output_desc,
                    "components": p.components,
                    "delay_ticks": p.delay_ticks,
                    "confidence": p.confidence,
                    "observed_count": p.observed_count,
                }
                for p in self.patterns.values()
            ]
        }

    def load_state_dict(self, state: dict) -> None:
        self.patterns = {}
        for p in state.get("patterns", []):
            key = f"{p['input_desc']}→{p['output_desc']}"
            self.patterns[key] = RedstonePattern(
                pattern_id=p["pattern_id"],
                input_desc=p["input_desc"],
                output_desc=p["output_desc"],
                components=p["components"],
                delay_ticks=p["delay_ticks"],
                confidence=p["confidence"],
                observed_count=p["observed_count"],
            )


__all__ = ["RedstoneLearner", "RedstonePattern"]

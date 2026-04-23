from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional

from village_sim.agents.models import Goal, GoalStatus
from village_sim.voxel import BlockType

if TYPE_CHECKING:
    from village_sim.agents import AgentState
    from village_sim.cognition.redstone_learner import RedstoneLearner, RedstonePattern


class RedstonePlanner:
    """Converts learned RedstonePatterns into HTN Goal trees."""

    BLOCK_MAP = {
        "lever": BlockType.LEVER,
        "redstone_dust": BlockType.REDSTONE_DUST,
        "redstone_torch": BlockType.REDSTONE_TORCH,
        "repeater": BlockType.REPEATER,
        "comparator": BlockType.COMPARATOR,
        "observer": BlockType.OBSERVER,
        "piston": BlockType.PISTON,
        "dispenser": BlockType.DISPENSER,
        "hopper": BlockType.HOPPER,
        "button": BlockType.BUTTON,
        "pressure_plate": BlockType.PRESSURE_PLATE,
    }

    @classmethod
    def plan_circuit(
        cls,
        pattern: RedstonePattern,
        agent: AgentState,
    ) -> Optional[Goal]:
        """Convert a RedstonePattern into an HTN Goal tree.

        Returns a root Goal with subgoals for gathering and placing components.
        """
        if not pattern.components:
            return None

        root = Goal(
            name="build_redstone_circuit",
            priority=1.2,
            metadata={
                "pattern_id": pattern.pattern_id,
                "circuit_description": pattern.output_desc,
                "planner_type": "redstone",
            },
        )

        # Phase 1: Gather materials
        gather_goal = Goal(
            name="gather_redstone_materials",
            priority=1.0,
            metadata={"planner_type": "redstone", "phase": "gather"},
        )
        for comp in pattern.components:
            if comp in cls.BLOCK_MAP:
                mat_name = (
                    comp if comp in agent.inventory else cls._map_to_material(comp)
                )
                gather_goal.add_subgoal(
                    Goal(
                        name=f"gather_{mat_name}",
                        priority=1.0,
                        metadata={
                            "material": mat_name,
                            "planner_type": "redstone",
                            "redstone_step": 0,
                        },
                    )
                )
        root.add_subgoal(gather_goal)

        # Phase 2: Place components
        place_goal = Goal(
            name="place_circuit_components",
            priority=1.1,
            metadata={"planner_type": "redstone", "phase": "place"},
        )
        for idx, comp in enumerate(pattern.components):
            block = cls.BLOCK_MAP.get(comp)
            if block is not None:
                place_goal.add_subgoal(
                    Goal(
                        name=f"op_place",
                        priority=1.0,
                        metadata={
                            "block": comp,
                            "redstone_step": idx + 1,
                            "circuit_pattern_id": pattern.pattern_id,
                            "planner_type": "redstone",
                        },
                    )
                )
        root.add_subgoal(place_goal)

        # Phase 3: Test circuit
        test_goal = Goal(
            name="test_redstone_circuit",
            priority=0.9,
            metadata={
                "planner_type": "redstone",
                "phase": "test",
                "pattern_id": pattern.pattern_id,
            },
        )
        root.add_subgoal(test_goal)

        return root

    @classmethod
    def _map_to_material(cls, component: str) -> str:
        """Map a block component to its raw material name."""
        mapping = {
            "lever": "stick",
            "redstone_dust": "redstone",
            "redstone_torch": "redstone",
            "repeater": "redstone",
            "comparator": "redstone",
            "observer": "stone",
            "piston": "wood",
            "dispenser": "stone",
            "hopper": "iron_ingot",
            "button": "stone",
            "pressure_plate": "stone",
        }
        return mapping.get(component, component)

    @classmethod
    def should_plan_redstone(
        cls,
        agent: AgentState,
        learner: Optional[Any] = None,
    ) -> bool:
        """Check if agent should pursue a redstone construction goal."""
        if learner is None or not hasattr(learner, "patterns"):
            return False
        if not learner.patterns:
            return False
        # Agent needs curiosity or knowledge ambition
        if getattr(agent, "curiosity", 0.0) < 0.5:
            if getattr(agent, "ambition", "survive") != "knowledge":
                return False
        # Agent should have some materials
        has_materials = (
            agent.inventory.get("redstone", 0) > 0
            or agent.inventory.get("stone", 0) > 3
            or agent.inventory.get("wood", 0) > 3
        )
        return has_materials

    @classmethod
    def select_best_pattern(
        cls,
        agent: AgentState,
        learner: Any,
    ) -> Optional[Any]:
        """Select the best pattern the agent can currently build."""
        if not hasattr(learner, "patterns"):
            return None

        candidates = []
        for pattern in learner.patterns.values():
            # Check if agent has enough materials
            can_build = True
            for comp in pattern.components:
                mat = cls._map_to_material(comp)
                if agent.inventory.get(mat, 0) < 1 and agent.inventory.get(comp, 0) < 1:
                    can_build = False
                    break
            if can_build and pattern.confidence >= 0.3:
                candidates.append(
                    (pattern, pattern.confidence * pattern.observed_count)
                )

        if not candidates:
            return None

        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[0][0]


__all__ = ["RedstonePlanner"]

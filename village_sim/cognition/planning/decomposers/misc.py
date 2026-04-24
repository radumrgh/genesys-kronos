from __future__ import annotations
from typing import TYPE_CHECKING, Optional, Any
import random
from village_sim.agents.models import Goal, GoalStatus
from village_sim.cognition.utility import ActionProposal, DecisionContext
from village_sim.simulation.coefficients import COEFFICIENTS
from village_sim.world.models import LocationType

CO_HTN = COEFFICIENTS["htn"]

if TYPE_CHECKING:
    from village_sim.cognition.planning.planner import HTNPlanner
    from village_sim.agents.models import AgentState


def decompose_mischief(planner: "HTNPlanner", _agent: AgentState, goal: Goal) -> Optional[dict]:
    target_id = goal.metadata.get("target_agent_id")
    move = planner._goal_step(
        "op_move",
        goal.depth + 1,
        "Hop 1: Approach target",
        metadata={"target_agent_id": target_id, "reason": "spreading rumors"},
    )
    talk = planner._goal_step(
        "op_talk",
        goal.depth + 2,
        "Hop 2: Deceive",
        metadata={"target_agent_id": target_id, "reason": "casual conversation"},
    )
    goal.add_subgoal(move)
    move.add_subgoal(talk)
    return None


def decompose_welfare(
    planner: "HTNPlanner",
    agent: AgentState,
    goal: Goal,
    _context: DecisionContext | None = None,
) -> Optional[dict]:
    """Elder distributes resources to the needy."""
    # Note: In a more complex version, this could involve moving to where the needy are.
    # For Level 9, we'll just execute it (ActionHandler handles the radius check).
    goal.add_subgoal(
        planner._goal_step(
            "op_welfare",
            goal.depth + 1,
            "Distributing public resources to the needy",
            metadata={"reason": "stabilizing the community"},
        )
    )
    return None


def decompose_craft(
    planner: "HTNPlanner",
    agent: AgentState,
    goal: Goal,
    _context: DecisionContext | None = None,
) -> Optional[dict]:
    """Artisan crafts a tool."""
    goal.add_subgoal(
        planner._goal_step(
            "op_craft",
            goal.depth + 1,
            "Crafting a specialized tool",
            metadata={"reason": "improving efficiency"},
        )
    )
    return None


def decompose_build(
    planner: "HTNPlanner",
    agent: AgentState,
    goal: Goal,
    _context: DecisionContext | None = None,
) -> Optional[dict]:
    """Elder orders a new building."""
    goal.add_subgoal(
        planner._goal_step(
            "op_build",
            goal.depth + 1,
            "Ordering construction project",
            metadata={"reason": "village expansion"},
        )
    )
    return None
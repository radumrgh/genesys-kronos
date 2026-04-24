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


def decompose_form_family(
    planner: "HTNPlanner",
    agent: AgentState,
    goal: Goal,
    _context: DecisionContext | None = None,
) -> Optional[dict]:
    planner._add_sibling_goals(
        goal,
        planner._goal_step(
            "op_move",
            goal.depth + 1,
            "Hop 1: Go home",
            metadata={"target": agent.home_key},
        ),
        planner._goal_step(
            "op_reproduce",
            goal.depth + 1,
            "Hop 2: Reproduce",
            metadata={"reason": "conscious decision to start family"},
        ),
    )
    return None
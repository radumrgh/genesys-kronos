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


def decompose_experiment(
    planner: "HTNPlanner",
    agent: AgentState,
    goal: Goal,
    _context: DecisionContext | None = None,
) -> Optional[dict]:
    exp_engine = getattr(planner, "_experiment_engine", None)
    suggestion = (
        exp_engine.suggest_combination(agent)
        if exp_engine is not None and hasattr(exp_engine, "suggest_combination")
        else None
    )
    if suggestion:
        goal.add_subgoal(
            planner._goal_step(
                "op_experiment",
                goal.depth + 1,
                f"Hop 1: Experiment with {suggestion[0]}+{suggestion[1]}",
                metadata={
                    "item1": suggestion[0],
                    "item2": suggestion[1],
                    "reason": "testing hypothesis",
                },
            )
        )
        return None

    goal.add_subgoal(
        planner._goal_step(
            "op_gather",
            goal.depth + 1,
            "Hop 1: Gather materials first",
            metadata={
                "type": "materials",
                "reason": "collecting experiment materials",
            },
        )
    )
    return None


def decompose_pray(
    planner: "HTNPlanner",
    _agent: AgentState,
    goal: Goal,
    _context: DecisionContext | None = None,
) -> Optional[dict]:
    goal.add_subgoal(
        planner._goal_step(
            "op_pray",
            goal.depth + 1,
            "Praying to the unknown force",
            metadata={"reason": "communicating with Creator"},
        )
    )
    return None
from __future__ import annotations
from typing import TYPE_CHECKING, Optional
from village_sim.agents.models import Goal
from village_sim.cognition.utility import DecisionContext
from village_sim.simulation.coefficients import COEFFICIENTS

CO_HTN = COEFFICIENTS["htn"]

if TYPE_CHECKING:
    from village_sim.cognition.planning.planner import HTNPlanner
    from village_sim.agents.models import AgentState


def decompose_seek_knowledge(
    planner: "HTNPlanner",
    agent: AgentState,
    goal: Goal,
    context: DecisionContext | None = None,
) -> Optional[dict]:
    # Level 10: Centralized Knowledge
    # 1. If at Archive and it has books, read them
    is_at_archive = planner.world.location_key_at(agent.position) == "archive"
    if is_at_archive and planner.world.shared_manuscripts:
        goal.add_subgoal(
            planner._goal_step(
                "op_read", goal.depth + 1, "Reading from Public Archive"
            )
        )
        return None

    # 2. If at Archive and we have our own books, DONATE them
    if is_at_archive and agent.artifacts:
        goal.add_subgoal(
            planner._goal_step("op_write", goal.depth + 1, "Donating work to Archive")
        )
        return None

    # 3. If we have own books, read them anywhere
    if agent.artifacts:
        goal.add_subgoal(
            planner._goal_step(
                "op_read", goal.depth + 1, "Studying personal collection"
            )
        )
        return None

    # 4. If we are smart but have no books, move to Archive
    if not is_at_archive:
        goal.add_subgoal(
            planner._goal_step(
                "op_move",
                goal.depth + 1,
                "Heading to the Great Archive",
                metadata={"target": "archive"},
            )
        )
        return None

    # Fallback: Talk
    goal.add_subgoal(
        planner._goal_step("op_talk", goal.depth + 1, "Seeking wisdom from others")
    )
    return None

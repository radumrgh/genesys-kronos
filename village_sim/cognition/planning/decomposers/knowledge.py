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


def choose_knowledge_route(
    planner: "HTNPlanner",
    agent: AgentState,
    context: DecisionContext,
) -> dict[str, Any]:
    options: list[dict[str, Any]] = []
    current_location = context.current_location

    if agent.artifacts:
        read_here = planner._evaluate_support(
            agent,
            context,
            ActionProposal(
                action_type="read",
                reason="studies artifacts at hand",
                predicted_outcome="should learn directly from existing knowledge",
                target_location=current_location,
            ),
            "artifacts already support a reading step",
            situational_bonus=0.10,
        )
        options.append({"branch": "read_here", **read_here})

    if agent.inventory.get("wood", 0) >= 5 and agent.calm > 0.6:
        write_here = planner._evaluate_support(
            agent,
            context,
            ActionProposal(
                action_type="write",
                reason="writes while calm and supplied",
                predicted_outcome="should crystallize knowledge into text",
                target_location=current_location,
            ),
            "current conditions support writing",
            situational_bonus=0.08,
        )
        options.append({"branch": "write_here", **write_here})

    move_tavern = planner._evaluate_support(
        agent,
        context,
        ActionProposal(
            action_type="move",
            reason="moves where rumors and stories circulate",
            predicted_outcome="should hear new information",
            target_location="tavern",
        ),
        "tavern looks like the best information market",
        situational_bonus=0.04,
    )
    options.append(
        {"branch": "move_then_talk", "target_location": "tavern", **move_tavern}
    )

    return max(options, key=lambda option: option["score"])
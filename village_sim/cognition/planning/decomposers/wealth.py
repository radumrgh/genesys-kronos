from __future__ import annotations
from typing import TYPE_CHECKING, Optional, Any
from village_sim.agents import get_role_profile
from village_sim.agents.models import Goal
from village_sim.cognition.utility import ActionProposal, DecisionContext
from village_sim.simulation.coefficients import COEFFICIENTS
from village_sim.world.models import LocationType

CO_HTN = COEFFICIENTS["htn"]

if TYPE_CHECKING:
    from village_sim.cognition.planning.planner import HTNPlanner
    from village_sim.agents.models import AgentState


def decompose_accumulate_wealth(
    planner: "HTNPlanner",
    agent: AgentState,
    goal: Goal,
    context: DecisionContext | None = None,
) -> Optional[dict]:
    if context is not None:
        route = planner._choose_wealth_route(agent, context)
        route_trace = planner._route_trace(goal, route.get("trace"))
        goal.metadata = route_trace
        move = planner._goal_step(
            "op_move",
            goal.depth + 1,
            "Hop 1: Move to resource",
            metadata=planner._step_metadata(
                Goal(name=goal.name, metadata=route_trace),
                {"target": route["target_location"]},
                carry_goal_trace=True,
            ),
        )
        gather_type = "food" if route["target_location"] == "field" else "wood"
        gather = planner._goal_step(
            "op_gather",
            goal.depth + 1,
            "Hop 2: Gather",
            metadata={"type": gather_type},
        )
        goal.add_subgoal(move)
        goal.add_subgoal(gather)
        return None

    role = get_role_profile(agent.role)
    pref_res = (
        "food"
        if role.productivity_multipliers.get("food", 1.0)
        > role.productivity_multipliers.get("wood", 1.0)
        else "wood"
    )
    target_kind = LocationType.FIELD if pref_res == "food" else LocationType.FOREST
    loc = planner.world.nearest_location(target_kind, agent.position)
    move = planner._goal_step(
        "op_move",
        goal.depth + 1,
        "Hop 1: Move to resource",
        metadata={"target": loc.key},
    )
    gather = planner._goal_step(
        "op_gather",
        goal.depth + 1,
        "Hop 2: Gather",
        metadata={"type": pref_res},
    )
    goal.add_subgoal(move)
    goal.add_subgoal(gather)


def choose_wealth_route(
    planner: "HTNPlanner",
    agent: AgentState,
    context: DecisionContext,
) -> dict[str, Any]:
    options = [
        {
            "branch": "resource_route",
            "target_location": "field",
            **planner._evaluate_support(
                agent,
                context,
                ActionProposal(
                    action_type="move",
                    reason="heads toward crop production",
                    predicted_outcome="should gather sellable food",
                    target_location="field",
                ),
                "field looks productive",
                resource_sensitive=True,
                situational_bonus=0.03,
            ),
        },
        {
            "branch": "resource_route",
            "target_location": "forest",
            **planner._evaluate_support(
                agent,
                context,
                ActionProposal(
                    action_type="move",
                    reason="heads toward timber production",
                    predicted_outcome="should gather sellable wood",
                    target_location="forest",
                ),
                "forest looks productive",
                resource_sensitive=True,
                situational_bonus=0.03,
            ),
        },
    ]
    return max(options, key=lambda option: option["score"])

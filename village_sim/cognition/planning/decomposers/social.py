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


def decompose_socialize(
    planner: "HTNPlanner",
    agent: AgentState,
    goal: Goal,
    context: DecisionContext | None = None,
) -> Optional[dict]:
    if context is not None:
        route = planner._choose_social_route(agent, goal, context)
        route_trace = planner._route_trace(goal, route.get("trace"))
        goal.metadata = route_trace
        if route["branch"] == "talk_here":
            goal.add_subgoal(
                planner._goal_step(
                    "op_talk",
                    goal.depth + 1,
                    "Talk with the best nearby target",
                    metadata=planner._step_metadata(
                        Goal(name=goal.name, metadata=route_trace),
                        {
                            "target_agent_id": route.get("target_agent_id"),
                            "reason": "socializing",
                        },
                        carry_goal_trace=True,
                    ),
                )
            )
            return None

        planner._add_sibling_goals(
            goal,
            planner._goal_step(
                "op_move",
                goal.depth + 1,
                f"Hop 1: Move to {route['target_location']}",
                metadata=planner._step_metadata(
                    Goal(name=goal.name, metadata=route_trace),
                    {"target": route["target_location"]},
                    carry_goal_trace=True,
                ),
            ),
            planner._goal_step(
                "op_talk",
                goal.depth + 1,
                "Hop 2: Talk with others",
                metadata={
                    "reason": "socializing",
                    "target_agent_id": route.get("target_agent_id"),
                },
            ),
        )
        return None

    planner._add_sibling_goals(
        goal,
        planner._goal_step(
            "op_move",
            goal.depth + 1,
            "Hop 1: Move to well",
            metadata={"target": "well"},
        ),
        planner._goal_step(
            "op_talk",
            goal.depth + 1,
            "Hop 2: Talk with others",
            metadata={"reason": "socializing"},
        ),
    )
    return None


def choose_social_route(
    planner: "HTNPlanner",
    agent: AgentState,
    goal: Goal,
    context: DecisionContext,
) -> dict[str, Any]:
    options: list[dict[str, Any]] = []
    target_agent_id = goal.metadata.get(
        "target_agent_id"
    ) or planner._best_nearby_social_target(agent, context)

    if target_agent_id is not None and any(
        other.agent_id == target_agent_id for other in context.nearby_agents
    ):
        talk_here = planner._evaluate_support(
            agent,
            context,
            ActionProposal(
                action_type="talk",
                reason="engages the best nearby social target",
                predicted_outcome="should improve rapport or share information",
                target_agent_id=target_agent_id,
            ),
            "a nearby agent looks worth talking to now",
            social_target=True,
            situational_bonus=0.06,
            extra_metadata={"target_agent_id": target_agent_id},
        )
        options.append(
            {"branch": "talk_here", "target_agent_id": target_agent_id, **talk_here}
        )

    move_tavern = planner._evaluate_support(
        agent,
        context,
        ActionProposal(
            action_type="move",
            reason="heads toward a social hub",
            predicted_outcome="should find people to talk to",
            target_location="tavern",
        ),
        "tavern looks like the richest social hub",
        situational_bonus=0.03,
        extra_metadata={"target_agent_id": target_agent_id},
    )
    options.append(
        {
            "branch": "move_then_talk",
            "target_location": "tavern",
            "target_agent_id": target_agent_id,
            **move_tavern,
        }
    )

    move_well = planner._evaluate_support(
        agent,
        context,
        ActionProposal(
            action_type="move",
            reason="heads toward the village center",
            predicted_outcome="should keep social options open",
            target_location="well",
        ),
        "the well keeps social options open without overcommitting",
        situational_bonus=0.02,
        extra_metadata={"target_agent_id": target_agent_id},
    )
    options.append(
        {
            "branch": "move_then_talk",
            "target_location": "well",
            "target_agent_id": target_agent_id,
            **move_well,
        }
    )

    best = max(options, key=lambda option: option["score"])
    if (
        best["branch"] != "talk_here"
        and target_agent_id is not None
        and any(
            other.agent_id == target_agent_id for other in context.nearby_agents
        )
    ):
        direct = next(
            option for option in options if option["branch"] == "talk_here"
        )
        if direct["score"] >= best["score"] - planner.SOCIAL_TALK_MARGIN:
            return direct
    return best
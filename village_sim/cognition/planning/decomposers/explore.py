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


def decompose_explore(
    planner: "HTNPlanner",
    agent: AgentState,
    goal: Goal,
    context: DecisionContext | None = None,
) -> Optional[dict]:
    if context is None:
        goal.add_subgoal(
            planner._goal_step(
                "op_move",
                goal.depth + 1,
                "Move toward the forest",
                metadata={"target": "forest"},
            )
        )
        return None

    route = planner._choose_explore_route(agent, context)
    route_trace = planner._route_trace(goal, route.get("trace"))
    goal.metadata = route_trace
    if route["branch"] == "investigate_here":
        goal.add_subgoal(
            planner._goal_step(
                "op_investigate",
                goal.depth + 1,
                "Investigate the strongest local signal",
                metadata=planner._step_metadata(
                    Goal(name=goal.name, metadata=route_trace),
                    {"reason": "following a local anomaly"},
                    carry_goal_trace=True,
                ),
            )
        )
        return None

    move_step = planner._goal_step(
        "op_move",
        goal.depth + 1,
        f"Move toward {route['target_location']}",
        metadata=planner._step_metadata(
            Goal(name=goal.name, metadata=route_trace),
            {"target": route["target_location"]},
            carry_goal_trace=True,
        ),
    )
    goal.add_subgoal(move_step)
    if route["branch"] == "move_then_investigate":
        goal.add_subgoal(
            planner._goal_step(
                "op_investigate",
                goal.depth + 1,
                "Investigate after reaching the signal",
                metadata={"reason": "verifying the signal"},
            )
        )
    return None


def choose_explore_route(
    planner: "HTNPlanner",
    agent: AgentState,
    context: DecisionContext,
) -> dict[str, Any]:
    current_location = context.current_location
    strongest_signal = planner._strongest_signal(context)
    options: list[dict[str, Any]] = []

    if strongest_signal is not None:
        if strongest_signal.location_key == current_location:
            investigate_here = planner._evaluate_support(
                agent,
                context,
                ActionProposal(
                    action_type="investigate",
                    reason="checks the strongest local anomaly",
                    predicted_outcome="should clarify the local signal",
                    target_location=current_location,
                ),
                "the current signal is worth investigating",
                situational_bonus=strongest_signal.intensity * 0.10,
            )
            options.append({"branch": "investigate_here", **investigate_here})
        else:
            move_signal = planner._evaluate_support(
                agent,
                context,
                ActionProposal(
                    action_type="move",
                    reason="moves toward the strongest signal",
                    predicted_outcome="should get closer to something salient",
                    target_location=strongest_signal.location_key,
                ),
                "a distant signal is pulling exploration",
                situational_bonus=strongest_signal.intensity * 0.08,
            )
            options.append(
                {
                    "branch": "move_then_investigate",
                    "target_location": strongest_signal.location_key,
                    **move_signal,
                }
            )

    forest_route = planner._evaluate_support(
        agent,
        context,
        ActionProposal(
            action_type="move",
            reason="moves into the forest to explore",
            predicted_outcome="should discover something new",
            target_location="forest",
        ),
        "forest still offers exploratory value",
        situational_bonus=0.04 if not context.world.is_night else -0.08,
    )
    options.append(
        {"branch": "move_only", "target_location": "forest", **forest_route}
    )

    return max(options, key=lambda option: option["score"])
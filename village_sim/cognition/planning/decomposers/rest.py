from __future__ import annotations
from typing import TYPE_CHECKING, Optional, Any
from village_sim.agents.models import Goal
from village_sim.cognition.utility import ActionProposal, DecisionContext
from village_sim.simulation.coefficients import COEFFICIENTS

CO_HTN = COEFFICIENTS["htn"]
CO_AGENT = COEFFICIENTS["agent"]

if TYPE_CHECKING:
    from village_sim.cognition.planning.planner import HTNPlanner
    from village_sim.agents.models import AgentState


def decompose_rest(
    planner: "HTNPlanner",
    agent: AgentState,
    goal: Goal,
    context: DecisionContext | None = None,
) -> Optional[dict]:
    route = planner._choose_rest_route(agent, context) if context is not None else None
    shelter = route["target_location"] if route is not None else agent.home_key
    if _too_tired_to_reach(planner, agent, shelter):
        goal.add_subgoal(
            planner._goal_step(
                "op_rest",
                goal.depth + 1,
                "Too tired to reach shelter: rest here",
                metadata={"reason": f"{shelter} is too far to walk this tired"},
            )
        )
        return None

    if route is not None:
        route_trace = planner._route_trace(goal, route.get("trace"))
        goal.metadata = route_trace
        if route["branch"] == "rest_here":
            goal.add_subgoal(
                planner._goal_step(
                    "op_rest",
                    goal.depth + 1,
                    "Rest in the current shelter",
                    metadata=planner._step_metadata(
                        Goal(name=goal.name, metadata=route_trace),
                        {"reason": "current shelter is suitable"},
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
            planner._goal_step("op_rest", goal.depth + 1, "Hop 2: Rest"),
        )
        return None

    planner._add_sibling_goals(
        goal,
        planner._goal_step(
            "op_move",
            goal.depth + 1,
            "Hop 1: Move home",
            metadata={"target": agent.home_key},
        ),
        planner._goal_step("op_rest", goal.depth + 1, "Hop 2: Rest"),
    )
    return None


def _too_tired_to_reach(
    planner: "HTNPlanner", agent: AgentState, shelter: str
) -> bool:
    """True if the walk there would leave the agent critically tired on arrival."""
    door = planner.world.target_cell(shelter, agent.position)
    steps = agent.position.distance_to(door)
    growth = (
        CO_AGENT.FATIGUE_GROWTH_NIGHT
        if planner.world.is_night
        else CO_AGENT.FATIGUE_GROWTH_DAY
    )
    on_arrival = agent.fatigue + steps * (growth + CO_AGENT.MOVE_FATIGUE)
    return steps > 0 and on_arrival > CO_HTN.CRITICAL_FATIGUE_THRESHOLD


def choose_rest_route(
    planner: "HTNPlanner",
    agent: AgentState,
    context: DecisionContext,
) -> dict[str, Any]:
    current_location = context.current_location
    options: list[dict[str, Any]] = []

    if current_location is not None:
        current_kind = planner.world.locations[current_location].kind.value
        if current_kind in {"house", "tavern"}:
            rest_here = planner._evaluate_support(
                agent,
                context,
                ActionProposal(
                    action_type="rest",
                    reason="rests where shelter already exists",
                    predicted_outcome="should recover now",
                    target_location=current_location,
                ),
                "current shelter is good enough for rest",
                situational_bonus=0.10,
            )
            options.append(
                {
                    "branch": "rest_here",
                    "target_location": current_location,
                    **rest_here,
                }
            )

    go_home = planner._evaluate_support(
        agent,
        context,
        ActionProposal(
            action_type="move",
            reason="returns to shelter",
            predicted_outcome="should reach a familiar resting place",
            target_location=agent.home_key,
        ),
        "home currently looks like the best resting place",
        situational_bonus=0.06 + (0.06 if context.world.is_night else 0.0),
    )
    options.append(
        {"branch": "move_then_rest", "target_location": agent.home_key, **go_home}
    )

    tavern_fallback = planner._evaluate_support(
        agent,
        context,
        ActionProposal(
            action_type="move",
            reason="uses a public shelter fallback",
            predicted_outcome="should find a safer public resting place",
            target_location="tavern",
        ),
        "tavern is the best fallback shelter",
        situational_bonus=0.03 + (0.04 if context.world.is_night else 0.0),
    )
    options.append(
        {"branch": "move_then_rest", "target_location": "tavern", **tavern_fallback}
    )

    return max(options, key=lambda option: option["score"])
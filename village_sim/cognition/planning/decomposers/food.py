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


def decompose_get_food(
    planner: "HTNPlanner",
    agent: AgentState,
    goal: Goal,
    context: DecisionContext | None = None,
) -> Optional[dict]:
    route: dict[str, Any] | None = None
    if context is not None:
        route = planner._choose_food_route(agent, context)

    if agent.inventory.get("food", 0) > 0 and (
        route is None or not planner._should_replenish_before_eating(agent, route)
    ):
        goal.add_subgoal(
            planner._goal_step(
                "op_eat",
                goal.depth + 1,
                f"Have food -> eat directly (depth {goal.depth})",
                metadata=planner._step_metadata(
                    goal,
                    {"reason": "inventory exists"},
                    carry_goal_trace=True,
                ),
            )
        )
        return None

    if context is not None and route is not None:
        route_trace = planner._route_trace(goal, route.get("trace"))
        goal.metadata = route_trace
        first_step_metadata = planner._step_metadata(
            Goal(name=goal.name, metadata=route_trace),
            {"target": route.get("target_location")},
            carry_goal_trace=True,
        )
        if route["branch"] == "eat_now":
            goal.add_subgoal(
                planner._goal_step(
                    "op_eat",
                    goal.depth + 1,
                    "Food is available here -> eat now",
                    metadata=planner._step_metadata(
                        Goal(name=goal.name, metadata=route_trace),
                        {"reason": "food already available"},
                        carry_goal_trace=True,
                    ),
                )
            )
            return None
        if route["branch"] == "gather_here":
            planner._add_sibling_goals(
                goal,
                planner._goal_step(
                    "op_gather",
                    goal.depth + 1,
                    "Hop 1: Gather food in place",
                    metadata=planner._step_metadata(
                        Goal(name=goal.name, metadata=route_trace),
                        {"type": "food", "reason": "food source is already here"},
                        carry_goal_trace=True,
                    ),
                ),
                planner._goal_step(
                    "op_eat",
                    goal.depth + 1,
                    "Hop 2: Eat gathered food",
                    metadata=planner._step_metadata(
                        Goal(name=goal.name, metadata=route_trace),
                        {"reason": "gathered food"},
                        carry_goal_trace=True,
                    ),
                ),
            )
            return None
        if route["branch"] == "trade_route":
            # Level 6-8 Survival Balance: Skip trade if starving
            is_starving = agent.hunger > CO_HTN.CRITICAL_HUNGER_THRESHOLD
            if is_starving:
                field_loc = planner.world.nearest_location(
                    LocationType.FIELD, agent.position
                )
                planner._add_sibling_goals(
                    goal,
                    planner._goal_step(
                        "op_move",
                        goal.depth + 1,
                        "Starving! Move to field",
                        metadata={"target": field_loc.key},
                    ),
                    planner._goal_step(
                        "op_gather",
                        goal.depth + 1,
                        "Gather food directly",
                        metadata={"type": "food"},
                    ),
                )
                return None

            planner._add_sibling_goals(
                goal,
                planner._goal_step(
                    "op_move",
                    goal.depth + 1,
                    "Hop 1: Move to tavern",
                    metadata=planner._merge_metadata(
                        first_step_metadata,
                        {"target": "tavern", "reason": "seeking trade partner"},
                    ),
                ),
                planner._goal_step(
                    "op_trade",
                    goal.depth + 1,
                    "Hop 2: Trade wood -> food",
                    metadata=planner._step_metadata(
                        Goal(name=goal.name, metadata=route_trace),
                        {"reason": "barter for food"},
                        carry_goal_trace=True,
                    ),
                ),
                planner._goal_step(
                    "op_eat",
                    goal.depth + 1,
                    "Hop 3: Eat food",
                    metadata=planner._step_metadata(
                        Goal(name=goal.name, metadata=route_trace),
                        {"reason": "traded for food"},
                        carry_goal_trace=True,
                    ),
                ),
            )
            return None
        planner._add_sibling_goals(
            goal,
            planner._goal_step(
                "op_move",
                goal.depth + 1,
                "Hop 1: Move to field",
                metadata=planner._merge_metadata(
                    first_step_metadata,
                    {"target": "field"},
                ),
            ),
            planner._goal_step(
                "op_gather",
                goal.depth + 1,
                "Hop 2: Gather food",
                metadata=planner._step_metadata(
                    Goal(name=goal.name, metadata=route_trace),
                    {"type": "food"},
                    carry_goal_trace=True,
                ),
            ),
            planner._goal_step(
                "op_eat",
                goal.depth + 1,
                "Hop 3: Eat food",
                metadata=planner._step_metadata(
                    Goal(name=goal.name, metadata=route_trace),
                    {"reason": "gathered food"},
                    carry_goal_trace=True,
                ),
            ),
        )
        return None

    is_starving = agent.hunger > CO_HTN.CRITICAL_HUNGER_THRESHOLD
    if (
        agent.role != "farmer"
        and agent.inventory.get("wood", 0) > 0
        and not is_starving
    ):
        planner._add_sibling_goals(
            goal,
            planner._goal_step(
                "op_move",
                goal.depth + 1,
                "Hop 1: Move to tavern",
                metadata={"target": "tavern", "reason": "seeking trade partner"},
            ),
            planner._goal_step(
                "op_trade",
                goal.depth + 1,
                "Hop 2: Trade wood -> food",
                metadata={"reason": "barter for food"},
            ),
            planner._goal_step(
                "op_eat",
                goal.depth + 1,
                "Hop 3: Eat food",
                metadata={"reason": "traded for food"},
            ),
        )
        return None

    field_loc = planner.world.nearest_location(LocationType.FIELD, agent.position)
    planner._add_sibling_goals(
        goal,
        planner._goal_step(
            "op_move",
            goal.depth + 1,
            f"Hop 1: Move to {field_loc.key}",
            metadata={"target": field_loc.key},
        ),
        planner._goal_step(
            "op_gather",
            goal.depth + 1,
            "Hop 2: Gather food",
            metadata={"type": "food"},
        ),
        planner._goal_step(
            "op_eat",
            goal.depth + 1,
            "Hop 3: Eat food",
            metadata={"reason": "gathered food"},
        ),
    )
    return None


def choose_food_route(
    planner: "HTNPlanner",
    agent: AgentState,
    context: DecisionContext,
) -> dict[str, Any]:
    current_location = context.current_location
    options: list[dict[str, Any]] = []

    if current_location == "field":
        gather_here = planner._evaluate_support(
            agent,
            context,
            ActionProposal(
                action_type="gather",
                reason="harvests food where it is already available",
                predicted_outcome="should stock food before eating",
                target_location="field",
            ),
            "field is already underfoot, so harvesting now is efficient",
            resource_sensitive=True,
            situational_bonus=0.12,
        )
        options.append(
            {
                "branch": "gather_here",
                "target_location": "field",
                **gather_here,
            }
        )

    if (
        current_location in {"field", "tavern"}
        and context.world.available_resource(current_location) > 0.08
    ):
        eat_here = planner._evaluate_support(
            agent,
            context,
            ActionProposal(
                action_type="eat",
                reason="food is already available",
                predicted_outcome="should reduce hunger immediately",
                target_location=current_location,
            ),
            "food is available on the current tile",
            resource_sensitive=True,
            situational_bonus=0.10,
        )
        options.append({"branch": "eat_now", **eat_here})

    if current_location != "field":
        gather_route = planner._evaluate_support(
            agent,
            context,
            ActionProposal(
                action_type="move",
                reason="moves toward a reliable food source",
                predicted_outcome="should gather food in the field",
                target_location="field",
            ),
            "field looks like the stronger food route",
            resource_sensitive=True,
            situational_bonus=0.04,
        )
        options.append(
            {"branch": "gather_route", "target_location": "field", **gather_route}
        )
    # Method 2: Trade (Proactive) - Skip if starving
    is_starving = agent.hunger > CO_HTN.CRITICAL_HUNGER_THRESHOLD
    if (
        agent.role != "farmer"
        and agent.inventory.get("wood", 0) > 0
        and not is_starving
    ):
        trade_route = planner._evaluate_support(
            agent,
            context,
            ActionProposal(
                action_type="move",
                reason="moves toward a place where trade is possible",
                predicted_outcome="should barter wood for food",
                target_location="tavern",
            ),
            "tavern still looks viable for a food trade",
            resource_sensitive=True,
            situational_bonus=0.03,
        )
        options.append(
            {"branch": "trade_route", "target_location": "tavern", **trade_route}
        )

    return max(options, key=lambda option: option["score"])
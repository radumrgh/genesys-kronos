from __future__ import annotations
import math
from typing import TYPE_CHECKING, Any, Optional
from village_sim.agents.models import Goal, GoalStatus
from village_sim.agents.roles import get_role_profile
from village_sim.simulation.coefficients import COEFFICIENTS
from village_sim.cognition.strategy import StrategyManager
from village_sim.cognition.narrative_identity import IdentityInfluence
from village_sim.memory.models import (
    BELIEF_SOURCE_INFERENCE,
    BELIEF_SOURCE_OBSERVATION,
    BELIEF_SOURCE_RUMOR,
)

CO_HTN = COEFFICIENTS["htn"]

if TYPE_CHECKING:
    from village_sim.cognition.planning.planner import HTNPlanner
    from village_sim.agents.models import AgentState
    from village_sim.cognition.utility import DecisionContext


def generate_high_level_goals(
    planner: "HTNPlanner",
    agent: AgentState,
    agents: list[AgentState],
    context: DecisionContext | None = None,
    *,
    forced_goal_name: str | None = None,
    forced_goal_metadata: dict[str, Any] | None = None,
):
    """Creates the initial Goal Hierarchy based on agent needs."""
    root = Goal(name="survive", priority=1.0, status=GoalStatus.ACTIVE)
    weights = StrategyManager.apply_strategy_modifiers(
        agent, planner._build_goal_weights(agent)
    )
    goal_metadata = (
        planner._apply_contextual_goal_biases(agent, context, weights)
        if context is not None
        else {}
    )
    if forced_goal_name is not None:
        max_priority = max(weights.values(), default=0.0)
        weights[forced_goal_name] = max(
            weights.get(forced_goal_name, 0.0),
            max_priority + 0.05,
        )
        if forced_goal_metadata is not None:
            goal_metadata[forced_goal_name] = planner._merge_metadata(
                goal_metadata.get(forced_goal_name),
                forced_goal_metadata,
            )

    planner._add_role_goals(root, agent)
    planner._add_weighted_survival_goals(root, weights, goal_metadata)
    planner._add_experiment_goal(root, agent, goal_metadata.get("experiment"))
    planner._add_prayer_goal(root, agent, goal_metadata.get("pray"))
    planner._add_reproduction_goal(root, agent, agents)
    planner._add_social_and_explore_goals(root, agent, weights, goal_metadata)
    planner._add_redstone_goal(root, agent)
    planner._add_attack_goal(root, agent)
    planner._add_intrinsic_goals(root, agent)

    agent.goal_stack = [root]


def build_goal_weights(planner: "HTNPlanner", agent: AgentState) -> dict[str, float]:
    energy_depletion = 1.0 - agent.energy
    weights = {
        "get_food": planner._survival_weight(
            agent.hunger,
            agent.genetic_weights["hunger"],
            CO_HTN.HUNGER_TRIGGER_THRESHOLD,
        ),
        "rest": max(
            planner._survival_weight(
                agent.fatigue,
                agent.genetic_weights["fatigue"],
                CO_HTN.FATIGUE_TRIGGER_THRESHOLD,
            ),
            planner._survival_weight(
                energy_depletion,
                max(agent.genetic_weights["fatigue"], 0.8)
                * planner.LOW_ENERGY_REST_MULTIPLIER,
                1.0 - planner.LOW_ENERGY_TRIGGER_THRESHOLD,
            ),
        ),
        "socialize": CO_HTN.SOCIALIZE_BASE_WEIGHT * agent.genetic_weights["social"],
        "explore": CO_HTN.EXPLORE_BASE_OFFSET
        + (
            agent.curiosity
            * agent.genetic_weights["curiosity"]
            * CO_HTN.EXPLORE_CURIOSITY_WEIGHT
        ),
        "accumulate_wealth": 0.0,
        "seek_knowledge": 0.0,
        "raise_family": 0.0,
    }
    planner._apply_ambition_weights(agent, weights)
    planner._apply_despair_override(agent, weights)
    # Phase 43: Enhanced Narrative & Ego influence
    identity_biases = IdentityInfluence.apply(agent)
    if identity_biases:
        weights["explore"] = max(
            0.0, weights.get("explore", 0.0) + identity_biases.get("curiosity", 0.0)
        )
        # Ego reduces survival fear-based priority, favoring ambition
        fear_bias = identity_biases.get("fear", 0.0)
        weights["get_food"] = max(0.0, weights["get_food"] + fear_bias)
        weights["rest"] = max(0.0, weights["rest"] + fear_bias)
    return weights


def survival_weight(
    planner: "HTNPlanner", value: float, weight: float, threshold: float
) -> float:
    return value * weight if value > threshold else 0.0


def apply_ambition_weights(
    planner: "HTNPlanner", agent: AgentState, weights: dict[str, float]
) -> None:
    inventory_total = sum(agent.inventory.values())
    if agent.ambition == "wealth":
        weights["accumulate_wealth"] = (
            CO_HTN.WEALTH_AMBITION_WEIGHT_LOW
            if inventory_total < CO_HTN.WEALTH_AMBITION_THRESHOLD
            else CO_HTN.WEALTH_AMBITION_WEIGHT_HIGH
        )
    elif agent.ambition == "knowledge":
        weights["seek_knowledge"] = (
            CO_HTN.KNOWLEDGE_AMBITION_WEIGHT_LOW
            if len(agent.lexicon) < CO_HTN.KNOWLEDGE_AMBITION_THRESHOLD
            else CO_HTN.KNOWLEDGE_AMBITION_WEIGHT_HIGH
        )
    elif agent.ambition == "power":
        weights["socialize"] *= CO_HTN.POWER_AMBITION_SOCIAL_MULTIPLIER
    elif (
        agent.ambition == "raise_family"
        and agent.inventory.get("food", 0) >= planner.FAMILY_FOOD_TARGET
        and agent.health > planner.FAMILY_HEALTH_TARGET
    ):
        weights["raise_family"] = 2.0


def apply_despair_override(
    planner: "HTNPlanner", agent: AgentState, weights: dict[str, float]
) -> None:
    if agent.despair <= planner.DESPAIR_OVERRIDE_THRESHOLD:
        return

    weights["accumulate_wealth"] = 0.0
    weights["seek_knowledge"] = 0.0
    weights["socialize"] *= 0.1
    weights["explore"] *= 0.1
    weights["raise_family"] = 0.0

    if agent.hunger < CO_HTN.CRITICAL_HUNGER_THRESHOLD:
        weights["get_food"] *= 0.2
    if agent.fatigue < CO_HTN.CRITICAL_FATIGUE_THRESHOLD:
        weights["rest"] *= 0.2


def add_role_goals(planner: "HTNPlanner", root: Goal, agent: AgentState) -> None:
    if agent.role == "elder":
        if planner.world.hour_of_day == 10:
            root.add_subgoal(Goal(name="op_tax", priority=3.0))
        elif (
            planner.world.hour_of_day == 12
            and planner.world.public_funds.get("wood", 0) >= 20
        ):
            root.add_subgoal(
                Goal(name="op_build", priority=4.0)
            )  # Building is high priority
        elif (
            planner.world.hour_of_day == 14
            and planner.world.public_funds.get("food", 0) > 10
        ):
            # Distribute welfare if we have enough funds
            root.add_subgoal(Goal(name="op_welfare", priority=3.5))

    if agent.role == "guard":
        root.add_subgoal(Goal(name="op_enforce", priority=1.5))

    if agent.role == "artisan" and agent.inventory.get("wood", 0) >= 5:
        root.add_subgoal(Goal(name="op_craft", priority=2.5))


def add_weighted_goal(
    planner: "HTNPlanner",
    root: Goal,
    goal_name: str,
    priority: float,
    threshold: float = 0.0,
    metadata: Optional[dict] = None,
) -> None:
    if priority > threshold:
        root.add_subgoal(
            Goal(name=goal_name, priority=priority, metadata=metadata or {})
        )


def add_weighted_survival_goals(
    planner: "HTNPlanner",
    root: Goal,
    weights: dict[str, float],
    goal_metadata: dict[str, dict[str, Any]] | None = None,
) -> None:
    goal_metadata = goal_metadata or {}
    planner._add_weighted_goal(
        root,
        "get_food",
        weights["get_food"],
        metadata=goal_metadata.get("get_food"),
    )
    planner._add_weighted_goal(
        root,
        "rest",
        weights["rest"],
        metadata=goal_metadata.get("rest"),
    )
    planner._add_weighted_goal(
        root,
        "accumulate_wealth",
        weights["accumulate_wealth"],
        threshold=0.2,
        metadata=goal_metadata.get("accumulate_wealth"),
    )
    planner._add_weighted_goal(
        root,
        "seek_knowledge",
        weights["seek_knowledge"] * 1.5,
        threshold=0.2,
        metadata=goal_metadata.get("seek_knowledge"),
    )


def can_experiment(planner: "HTNPlanner", agent: AgentState) -> bool:
    exp_engine = getattr(planner, "_experiment_engine", None)
    if exp_engine is None or not hasattr(exp_engine, "get_available_items"):
        return False
    return len(exp_engine.get_available_items(agent)) >= 2


def has_salient_signal_nearby(planner: "HTNPlanner", agent: AgentState) -> bool:
    stimuli = planner.world.nearby_stimuli(
        agent.position, radius=planner.SIGNAL_SUPPRESSION_RADIUS
    )
    return any(
        stimulus.intensity >= planner.SIGNAL_SUPPRESSION_INTENSITY
        for stimulus in stimuli
    )


def add_experiment_goal(
    planner: "HTNPlanner",
    root: Goal,
    agent: AgentState,
    metadata: dict[str, Any] | None = None,
) -> None:
    if (
        planner._has_salient_signal_nearby(agent)
        or agent.fear > planner.THREAT_EXPERIMENT_FEAR_MAX
    ):
        return
    if (
        agent.curiosity > planner.EXPERIMENT_MIN_CURIOSITY
        and agent.health > planner.EXPERIMENT_MIN_HEALTH
        and planner._can_experiment(agent)
    ):
        priority = min(
            planner.EXPERIMENT_MAX_PRIORITY,
            agent.curiosity * planner.EXPERIMENT_PRIORITY_MULTIPLIER,
        )
        root.add_subgoal(
            Goal(name="experiment", priority=priority, metadata=metadata or {})
        )


def add_prayer_goal(
    planner: "HTNPlanner",
    root: Goal,
    agent: AgentState,
    metadata: dict[str, Any] | None = None,
) -> None:
    if (
        planner._has_salient_signal_nearby(agent)
        or agent.fear > planner.THREAT_PRAYER_FEAR_MAX
    ):
        return
    if (
        agent.curiosity > planner.PRAYER_MIN_CURIOSITY
        and agent.age > planner.PRAYER_MIN_AGE
        and agent.health > planner.PRAYER_MIN_HEALTH
        and agent.hunger < planner.PRAYER_MAX_HUNGER
        and agent.fatigue < planner.PRAYER_MAX_FATIGUE
    ):
        root.add_subgoal(Goal(name="pray", priority=0.5, metadata=metadata or {}))


def add_reproduction_goal(
    planner: "HTNPlanner", root: Goal, agent: AgentState, agents: list[AgentState]
) -> None:
    if (
        planner._has_salient_signal_nearby(agent)
        or agent.fear > planner.THREAT_REPRODUCTION_FEAR_MAX
        or agent.hunger >= CO_HTN.CRITICAL_HUNGER_THRESHOLD
        or agent.fatigue >= CO_HTN.CRITICAL_FATIGUE_THRESHOLD
        or agent.energy <= planner.LOW_ENERGY_TRIGGER_THRESHOLD
    ):
        return

    alive_agents = [a for a in agents if a.is_alive]
    alive_now = len(alive_agents)

    # Baseline priority from population pressure (sigmoidal)
    base_priority = planner._population_pressure_priority(alive_now)

    # Early exit if population is at or above ceiling
    if alive_now >= planner.FAMILY_AGGRESSIVE_CEILING:
        return

    # Continuous condition scaling
    # The smaller the population, the more "desperate" and less choosy agents become.
    condition_scale = max(
        0.0, min(1.0, (alive_now - 3) / 12.0)
    )  # 0.0 at pop 3, 1.0 at pop 15

    health_needed = 0.1 + (condition_scale * 0.35)  # 0.1 to 0.45
    age_min = 20 + (condition_scale * 15)  # 20 to 35
    food_needed = 0 + int(condition_scale * 3)  # 0 to 3

    if (
        agent.health > health_needed
        and age_min < agent.age < 550
        and agent.inventory.get("food", 0) >= food_needed
    ):
        # Scale priority based on urgency
        final_priority = base_priority
        if alive_now <= 5:
            # Extra boost for small populations to jumpstart recovery
            final_priority = max(final_priority, 7.5 + (5 - alive_now) * 0.5)

        # Reproduction can be urgent, but it should still lose steam when
        # day-to-day survival needs start climbing.
        survival_pressure = max(agent.hunger, agent.fatigue, 1.0 - agent.energy)
        final_priority *= (
            1.0 - survival_pressure
        ) ** planner.FAMILY_SURVIVAL_PRIORITY_EXPONENT

        root.add_subgoal(Goal(name="compound_form_family", priority=final_priority))


def population_pressure_priority(planner: "HTNPlanner", alive_count: int) -> float:
    priority = planner.POPULATION_PRIORITY_MAX / (
        1.0
        + math.exp(
            planner.POPULATION_PRIORITY_STEEPNESS
            * (alive_count - planner.POPULATION_PRIORITY_MIDPOINT)
        )
    )
    return max(0.0, min(planner.POPULATION_PRIORITY_MAX, priority))


def best_social_target(planner: "HTNPlanner", agent: AgentState) -> str | None:
    best_social_target = None
    max_rep = -1.0
    for target_id, mental_model in agent.mental_models.items():
        reputation = mental_model.get(
            "public_reputation", planner.SOCIAL_TARGET_DEFAULT_REPUTATION
        )
        if reputation > max_rep:
            max_rep = reputation
            best_social_target = target_id
    return best_social_target


def add_social_and_explore_goals(
    planner: "HTNPlanner",
    root: Goal,
    agent: AgentState,
    weights: dict[str, float],
    goal_metadata: dict[str, dict[str, Any]] | None = None,
) -> None:
    goal_metadata = goal_metadata or {}
    if weights["socialize"] > 0.1:
        target_agent_id = planner._best_social_target(agent)
        metadata = planner._merge_metadata(
            goal_metadata.get("socialize"),
            {"target_agent_id": target_agent_id}
            if target_agent_id is not None
            else None,
        )
        planner._add_weighted_goal(
            root,
            "socialize",
            weights["socialize"],
            threshold=0.1,
            metadata=metadata,
        )

    planner._add_weighted_goal(
        root,
        "explore",
        weights["explore"],
        threshold=0.1,
        metadata=goal_metadata.get("explore"),
    )


def add_redstone_goal(planner: "HTNPlanner", root: Goal, agent: AgentState) -> None:
    """Phase 18: Inject redstone construction goal if agent has learned patterns."""
    if agent.redstone_learner is None:
        return
    from village_sim.cognition.redstone_planner import RedstonePlanner

    if not RedstonePlanner.should_plan_redstone(agent, agent.redstone_learner):
        return
    best = RedstonePlanner.select_best_pattern(agent, agent.redstone_learner)
    if best is None:
        return
    goal = RedstonePlanner.plan_circuit(best, agent)
    if goal is not None:
        root.add_subgoal(goal)


def add_attack_goal(planner: "HTNPlanner", root: Goal, agent: AgentState) -> None:
    """Inject attack goal if agent is angry or violence-prone and has a target."""
    if agent.anger < 0.5 and agent.violence_tendency < 0.4:
        return
    # Find best target: highest resentment, nearby not needed here (target resolved at execution)
    best_target = None
    best_score = -1.0
    for target_id, resentment in agent.resentment.items():
        trust = agent.trust_of(target_id)
        score = resentment * 0.6 + (1.0 - trust) * 0.4
        if score > best_score:
            best_score = score
            best_target = target_id
    if best_target is None or best_score < 0.5:
        return
    priority = 0.5 + agent.anger * 0.3 + agent.violence_tendency * 0.2
    root.add_subgoal(
        Goal(
            name="op_attack",
            priority=priority,
            metadata={
                "target_agent_id": best_target,
                "reason": "anger-driven aggression",
            },
        )
    )


def add_intrinsic_goals(planner: "HTNPlanner", root: Goal, agent: AgentState) -> None:
    """Phase 31: Convert pending intrinsic goals into HTN Goal subgoals.

    Each intrinsic goal becomes a Goal node under the root 'survive' goal,
    with priority scaled by the intrinsic weight and agent curiosity.
    Subgoals from the intrinsic goal are recursively converted.
    """
    pending = planner._flush_intrinsic_goals()
    if not pending:
        return

    for goal_data, weight in pending:
        intrinsic_goal = Goal(
            name=goal_data["name"],
            priority=goal_data.get("priority", 0.5) * weight,
            status=GoalStatus.ACTIVE,
            metadata={
                "intrinsic": True,
                "motivation_type": goal_data.get("motivation_type", "unknown"),
                **goal_data.get("metadata", {}),
            },
        )
        # Convert subgoals recursively
        for sg_data in goal_data.get("subgoals", []):
            sg = Goal(
                name=sg_data["name"],
                priority=sg_data.get("priority", 0.3) * weight,
                status=GoalStatus.PENDING,
                metadata={"intrinsic_subgoal": True},
            )
            intrinsic_goal.add_subgoal(sg)

        root.add_subgoal(intrinsic_goal)


def track_intrinsic_completion(
    planner: "HTNPlanner", agent: AgentState, goal: Goal
) -> None:
    """Phase 31: If a completed goal was injected from an intrinsic generator,
    record its name so the pipeline can update OpenEndedGoalGenerator progress."""
    if goal.metadata.get("intrinsic") or goal.metadata.get("intrinsic_subgoal"):
        agent.completed_intrinsic_goals.append(goal.name)


def apply_contextual_goal_biases(
    planner: "HTNPlanner",
    agent: AgentState,
    context: DecisionContext,
    weights: dict[str, float],
) -> dict[str, dict[str, Any]]:
    goal_metadata: dict[str, dict[str, Any]] = {}
    for goal_name in (
        "get_food",
        "rest",
        "socialize",
        "explore",
        "accumulate_wealth",
        "seek_knowledge",
    ):
        candidates = planner._goal_support_candidates(agent, context, goal_name)
        if not candidates:
            continue
        best = max(candidates, key=lambda candidate: candidate["score"])
        adjustment = best["score"] * planner.GOAL_CONTEXT_WEIGHT
        weights[goal_name] = max(
            0.0,
            weights[goal_name] + adjustment,
        )
        if best["score"] > 0.04:
            goal_metadata[goal_name] = best["trace"]
    return goal_metadata

from __future__ import annotations
import math
import random
from typing import TYPE_CHECKING, Any, Optional
from village_sim.agents.models import Goal, GoalStatus
from village_sim.agents.roles import get_role_profile
from village_sim.cognition.utility import ActionProposal
from village_sim.cognition.rule_engine import RuleEvaluationResult
from village_sim.simulation.coefficients import COEFFICIENTS
from village_sim.cognition.strategy import StrategyManager
from village_sim.cognition.narrative_identity import IdentityInfluence
from village_sim.memory.models import (
    BELIEF_SOURCE_INFERENCE,
    BELIEF_SOURCE_OBSERVATION,
    BELIEF_SOURCE_RUMOR,
)


CO_HTN = COEFFICIENTS['htn']

if TYPE_CHECKING:
    from village_sim.cognition.planning.planner import HTNPlanner
    from village_sim.agents.models import AgentState
    from village_sim.cognition.utility import DecisionContext


def goal_step(planner: "HTNPlanner", 
    name: str,
    depth: int,
    reasoning: str,
    metadata: Optional[dict] = None,
) -> Goal:
    goal = Goal(name=name, metadata=metadata or {}, depth=depth)
    goal.add_reasoning_step(reasoning)
    return goal


def add_sibling_goals(planner: "HTNPlanner", parent: Goal, *children: Goal) -> None:
    for child in children:
        parent.add_subgoal(child)


def merge_metadata(planner: "HTNPlanner", 
    base: dict[str, Any] | None,
    extra: dict[str, Any] | None,
) -> dict[str, Any]:
    merged: dict[str, Any] = dict(base or {})
    if not extra:
        return merged

    for key, value in extra.items():
        if key in {
            "planner_applied_rules",
            "planner_applied_rule_ids",
            "planner_context_reasons",
        }:
            existing = list(merged.get(key, []))
            merged[key] = list(dict.fromkeys(existing + list(value)))
        elif key in {"planner_rule_modifier", "planner_belief_modifier"}:
            merged[key] = round(float(merged.get(key, 0.0)) + float(value), 4)
        else:
            merged[key] = value
    return merged


def step_metadata(
    planner: "HTNPlanner",
    goal: Goal,
    metadata: dict[str, Any] | None = None,
    *,
    carry_goal_trace: bool = False,
) -> dict[str, Any]:
    if carry_goal_trace:
        return planner._merge_metadata(goal.metadata, metadata)
    return dict(metadata or {})


def route_trace(
    planner: "HTNPlanner",
    goal: Goal,
    route_trace: dict[str, Any] | None = None,
) -> dict[str, Any]:
    base_metadata = {
        key: value
        for key, value in goal.metadata.items()
        if key not in planner.TRANSIENT_TRACE_KEYS
    }
    return planner._merge_metadata(base_metadata, route_trace)


def belief_signal(
    planner: "HTNPlanner",
    agent: AgentState,
    context: DecisionContext,
    subject: str,
    predicate: str,
    object_value: str,
) -> float:
    belief = context.beliefs.get((subject, predicate, object_value))
    if belief is None:
        return 0.0

    role = get_role_profile(
        agent.role if context.config.enable_role_asymmetry else "balanced"
    )
    source_weights = {
        BELIEF_SOURCE_OBSERVATION: role.source_weight_observation,
        BELIEF_SOURCE_INFERENCE: role.source_weight_inference,
        BELIEF_SOURCE_RUMOR: role.source_weight_rumor,
    }
    return belief.confidence * source_weights.get(belief.source_type, 0.5)


def location_support_modifier(
    planner: "HTNPlanner",
    agent: AgentState,
    context: DecisionContext,
    location_key: str,
    *,
    resource_sensitive: bool = False,
) -> float:
    modifier = (
        planner._belief_signal(agent, context, location_key, "is", "safe")
        * planner.SAFE_LOCATION_WEIGHT
    )
    modifier -= (
        planner._belief_signal(agent, context, location_key, "is", "dangerous")
        * planner.DANGER_LOCATION_WEIGHT
    )
    if resource_sensitive:
        modifier += (
            planner._belief_signal(agent, context, location_key, "has", "abundance")
            * planner.ABUNDANCE_LOCATION_WEIGHT
        )
        modifier -= (
            planner._belief_signal(agent, context, location_key, "has", "scarcity")
            * planner.SCARCITY_LOCATION_WEIGHT
        )
    return modifier


def target_support_modifier(
    planner: "HTNPlanner",
    agent: AgentState,
    context: DecisionContext,
    target_agent_id: str,
) -> float:
    modifier = (
        planner._belief_signal(agent, context, target_agent_id, "is", "trustworthy")
        * planner.TRUSTWORTHY_TARGET_WEIGHT
    )
    modifier -= (
        planner._belief_signal(agent, context, target_agent_id, "is", "untrustworthy")
        * planner.UNTRUSTWORTHY_TARGET_WEIGHT
    )
    modifier += (agent.trust_of(target_agent_id) - 0.5) * planner.SOCIAL_TRUST_WEIGHT
    return modifier


def support_trace(
    planner: "HTNPlanner",
    description: str,
    evaluation: RuleEvaluationResult,
    belief_modifier: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    trace: dict[str, Any] = {}
    if evaluation.total_modifier > 0.0:
        trace["planner_rule_modifier"] = round(
            evaluation.total_modifier * planner.TRACE_RULE_SCALE, 4
        )
        if evaluation.applied_rules:
            trace["planner_applied_rules"] = list(evaluation.applied_rules)
        if evaluation.applied_rule_ids:
            trace["planner_applied_rule_ids"] = list(evaluation.applied_rule_ids)
    if belief_modifier > 0.04:
        trace["planner_belief_modifier"] = round(
            belief_modifier * planner.TRACE_BELIEF_SCALE, 4
        )
    if description:
        trace["planner_context_reasons"] = [description]
    return planner._merge_metadata(trace, extra)


def causal_bias(planner: "HTNPlanner", agent: AgentState, action_type: str) -> float:
    """Returns a score modifier based on causal history (Phase 1/32).

    Phase 32: Uses interventional effect estimates when available.
    Falls back to observational correlations if interventional data
    is insufficient.
    """
    if planner._causal_engine is None:
        return 0.0

    # Phase 32: sync neural DAG periodically
    planner._sync_neural_dag(agent)

    bias = 0.0

    # Try interventional estimates first for success/failure
    for effect_template in [
        "success",
        "failure",
        f"success_{action_type}",
        f"failure_{action_type}",
    ]:
        interv_strength = planner._causal_engine.infer_interventional_effect(
            action_type, effect_template
        )
        if interv_strength is not None:
            if effect_template.startswith("success"):
                weight = 0.12 if action_type in effect_template else 0.08
                bias += weight * interv_strength
            else:
                weight = 0.20 if action_type in effect_template else 0.15
                bias -= weight * interv_strength
        else:
            # Fallback to observational
            obs_links = planner._causal_engine.infer_probable_effect(action_type)
            for effect, strength in obs_links:
                if effect == "success":
                    bias += 0.08 * strength
                elif effect == f"success_{action_type}":
                    bias += 0.12 * strength
                elif effect == "failure":
                    bias -= 0.15 * strength
                elif effect == f"failure_{action_type}":
                    bias -= 0.20 * strength
            break  # Only do fallback once

    return round(bias, 4)


def counterfactual_bias(planner: "HTNPlanner", agent: AgentState, action_type: str) -> float:
    """Returns a bias based on learned counterfactuals (Phase 2)."""
    if planner._counterfactual_engine is None:
        return 0.0
    return planner._counterfactual_engine.get_bias_for_action(agent, action_type)


def norm_compliance_bias(
    planner: "HTNPlanner", agent: AgentState, proposal: ActionProposal
) -> float:
    """Returns a bonus/penalty based on compliance with active norms (Phase 29)."""
    bias = 0.0
    # Internalized norms give a strong intrinsic bonus
    if agent.internalized_norms:
        # Map action types to rough norm categories
        action_norm_map = {
            "talk": "social",
            "trade": "economic",
            "enforce": "order",
            "welfare": "care",
            "tax": "economic",
            "pray": "spiritual",
            "gather": "resource",
            "eat": "survival",
            "rest": "survival",
        }
        category = action_norm_map.get(proposal.action_type, "general")
        # Simple heuristic: internalized norms boost prosocial actions
        if category in {"social", "economic", "order", "care"}:
            bias += 0.05 * len(agent.internalized_norms)

    # Emergent norms compliance bonus
    if planner._emergent_norms_engine is not None:
        for norm in planner._emergent_norms_engine.get_active_norms():
            # Simple keyword match between norm rule and action type
            if proposal.action_type in norm.rule:
                bias += 0.08 * norm.strength

    # Legacy norms engine compliance
    if planner._norms_engine is not None and proposal.applied_rules:
        bias += planner._norms_engine.get_norm_compliance_bonus(
            agent.agent_id, proposal.applied_rules
        )

    return round(bias, 4)


def concept_modulation(planner: "HTNPlanner", agent: AgentState, proposal: ActionProposal) -> float:
    """Phase 38: Apply concept-driven bias to action evaluation.

    If active concepts match the proposed action, boost or penalise
    based on concept confidence and prototype.
    """
    if planner._concept_formation_engine is None:
        return 0.0
    if not planner._concept_formation_engine.hierarchy.concepts:
        return 0.0

    bias = 0.0
    # Simple heuristic: match action type against concept prototype
    for name, concept in planner._concept_formation_engine.hierarchy.concepts.items():
        proto = concept.prototype
        # If concept is about "danger" and action is risky, penalise
        if proto.get("object") in {"dangerous", "scarcity", "death"}:
            if proposal.action_type in {"explore", "gather", "investigate"}:
                bias -= 0.04 * concept.confidence
        # If concept is about "safety" and action is cautious, boost
        if proto.get("object") in {"safe", "abundance", "life"}:
            if proposal.action_type in {"rest", "eat", "stay"}:
                bias += 0.04 * concept.confidence
        concept.usage_count += 1
    return round(bias, 4)


def evaluate_support(
    planner: "HTNPlanner",
    agent: AgentState,
    context: DecisionContext,
    proposal: ActionProposal,
    description: str,
    *,
    resource_sensitive: bool = False,
    social_target: bool = False,
    situational_bonus: float = 0.0,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    evaluation = planner.rule_engine.evaluate(agent, context, proposal)
    belief_modifier = 0.0

    if proposal.target_location is not None:
        belief_modifier += planner._location_support_modifier(
            agent,
            context,
            proposal.target_location,
            resource_sensitive=resource_sensitive,
        )
    if social_target and proposal.target_agent_id is not None:
        belief_modifier += planner._target_support_modifier(
            agent,
            context,
            proposal.target_agent_id,
        )

    causal_modifier = planner._causal_bias(agent, proposal.action_type)
    cf_modifier = planner._counterfactual_bias(agent, proposal.action_type)
    norm_modifier = planner._norm_compliance_bias(agent, proposal)
    concept_modifier = planner._concept_modulation(agent, proposal)
    total = (
        evaluation.total_modifier
        + belief_modifier
        + situational_bonus
        + causal_modifier
        + cf_modifier
        + norm_modifier
        + concept_modifier
    )

    trace = planner._support_trace(
        description,
        evaluation,
        belief_modifier,
        extra=extra_metadata,
    )
    if abs(causal_modifier) > 0.01:
        trace["planner_causal_modifier"] = causal_modifier
    if abs(cf_modifier) > 0.01:
        trace["planner_cf_modifier"] = cf_modifier
    if abs(norm_modifier) > 0.01:
        trace["planner_norm_modifier"] = norm_modifier
    if abs(concept_modifier) > 0.01:
        trace["planner_concept_modifier"] = concept_modifier

    return {
        "score": total,
        "trace": trace,
    }


def strongest_signal(planner: "HTNPlanner", context: DecisionContext):
    if not context.nearby_stimuli:
        return None
    return max(context.nearby_stimuli, key=lambda stimulus: stimulus.intensity)


def best_nearby_social_target(
    planner: "HTNPlanner",
    agent: AgentState,
    context: DecisionContext,
) -> str | None:
    if not context.nearby_agents:
        return None
    return max(
        context.nearby_agents,
        key=lambda other: (
            agent.trust_of(other.agent_id),
            agent.attachment_of(other.agent_id),
            -agent.resentment_of(other.agent_id),
        ),
    ).agent_id


def best_goal_support(
    planner: "HTNPlanner",
    agent: AgentState,
    context: DecisionContext,
    goal_name: str,
) -> dict[str, Any] | None:
    candidates = planner._goal_support_candidates(agent, context, goal_name)
    if not candidates:
        return None
    return max(candidates, key=lambda candidate: candidate["score"])


def preferred_survival_replan(
    planner: "HTNPlanner",
    agent: AgentState,
    context: DecisionContext,
    active_high_goal: str,
) -> dict[str, Any] | None:
    current_best = planner._best_goal_support(agent, context, active_high_goal)
    current_score = current_best["score"] if current_best is not None else 0.0
    contenders: list[dict[str, Any]] = []

    best_food = planner._best_goal_support(agent, context, "get_food")
    if (
        best_food is not None
        and best_food["score"] >= planner.SOFT_SURVIVAL_REPLAN_MIN_SCORE
    ):
        food_trace = best_food.get("trace", {})
        food_is_structurally_supported = bool(
            food_trace.get("planner_applied_rules")
            or food_trace.get("planner_belief_modifier", 0.0) > 0.0
        )
        if food_is_structurally_supported and (
            agent.hunger > CO_HTN.HUNGER_TRIGGER_THRESHOLD
            or planner._should_proactively_replenish_food(agent, context)
        ):
            contenders.append(
                {
                    "goal_name": "get_food",
                    "score": best_food["score"],
                    "trace": best_food["trace"],
                }
            )

    if context.config.scenario_name == "G" and (
        agent.fatigue > CO_HTN.FATIGUE_TRIGGER_THRESHOLD
        or agent.energy < planner.LOW_ENERGY_TRIGGER_THRESHOLD
    ):
        best_rest = planner._best_goal_support(agent, context, "rest")
        if (
            best_rest is not None
            and best_rest["score"] >= planner.SOFT_SURVIVAL_REPLAN_MIN_SCORE
        ):
            contenders.append(
                {
                    "goal_name": "rest",
                    "score": best_rest["score"],
                    "trace": best_rest["trace"],
                }
            )

    if not contenders:
        return None

    preferred = max(contenders, key=lambda contender: contender["score"])
    if preferred["goal_name"] == active_high_goal:
        return None
    if preferred["score"] <= current_score + planner.SOFT_SURVIVAL_REPLAN_MARGIN:
        return None
    return preferred


def should_proactively_replenish_food(
    planner: "HTNPlanner",
    agent: AgentState,
    context: DecisionContext,
) -> bool:
    if agent.inventory.get("food", 0) > planner.PROACTIVE_FOOD_BUFFER:
        return False
    best_food = planner._best_goal_support(agent, context, "get_food")
    if best_food is None:
        return False
    trace = best_food.get("trace", {})
    return bool(
        best_food["score"] >= planner.SOFT_SURVIVAL_REPLAN_MIN_SCORE
        and (
            trace.get("planner_applied_rules")
            or trace.get("planner_belief_modifier", 0.0) > 0.0
        )
    )


def should_replenish_before_eating(
    planner: "HTNPlanner",
    agent: AgentState,
    route: dict[str, Any],
) -> bool:
    if agent.hunger >= CO_HTN.CRITICAL_HUNGER_THRESHOLD:
        return False
    if agent.inventory.get("food", 0) > planner.PROACTIVE_FOOD_BUFFER:
        return False
    if route.get("branch") not in {"gather_here", "gather_route"}:
        return False
    return float(route.get("score", 0.0)) >= planner.SOFT_SURVIVAL_REPLAN_MIN_SCORE


def goal_support_candidates(
    planner: "HTNPlanner",
    agent: AgentState,
    context: DecisionContext,
    goal_name: str,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    current_location = context.current_location
    strongest_signal = planner._strongest_signal(context)
    nearby_target_id = planner._best_nearby_social_target(agent, context)

    if goal_name == "get_food":
        candidates.append(
            planner._evaluate_support(
                agent,
                context,
                ActionProposal(
                    action_type="move",
                    reason="heads toward food production",
                    predicted_outcome="should reach a food source soon",
                    target_location="field",
                ),
                "field looks viable for food",
                resource_sensitive=True,
                situational_bonus=0.03,
            )
        )
        candidates.append(
            planner._evaluate_support(
                agent,
                context,
                ActionProposal(
                    action_type="move",
                    reason="heads toward social food access",
                    predicted_outcome="may trade or eat at the tavern",
                    target_location="tavern",
                ),
                "tavern looks viable for food",
                resource_sensitive=True,
                situational_bonus=0.02,
            )
        )
        if current_location in {"field", "tavern"}:
            candidates.append(
                planner._evaluate_support(
                    agent,
                    context,
                    ActionProposal(
                        action_type="eat",
                        reason="food is already accessible",
                        predicted_outcome="should reduce hunger now",
                        target_location=current_location,
                    ),
                    "food is available right here",
                    resource_sensitive=True,
                    situational_bonus=0.08,
                )
            )
    elif goal_name == "rest":
        candidates.append(
            planner._evaluate_support(
                agent,
                context,
                ActionProposal(
                    action_type="move",
                    reason="returns to shelter",
                    predicted_outcome="should reach a safer resting place",
                    target_location=agent.home_key,
                ),
                "home looks safest for recovery",
                situational_bonus=0.06 + (0.06 if context.world.is_night else 0.0),
            )
        )
        candidates.append(
            planner._evaluate_support(
                agent,
                context,
                ActionProposal(
                    action_type="move",
                    reason="uses the tavern as fallback shelter",
                    predicted_outcome="should find a public resting spot",
                    target_location="tavern",
                ),
                "tavern looks safer than wandering",
                situational_bonus=0.02 + (0.04 if context.world.is_night else 0.0),
            )
        )
        if current_location is not None:
            current_kind = planner.world.locations[current_location].kind.value
            if current_kind in {"house", "tavern"}:
                candidates.append(
                    planner._evaluate_support(
                        agent,
                        context,
                        ActionProposal(
                            action_type="rest",
                            reason="rests in place",
                            predicted_outcome="should recover immediately",
                            target_location=current_location,
                        ),
                        "current shelter already supports rest",
                        situational_bonus=0.08,
                    )
                )
    elif goal_name == "socialize":
        if nearby_target_id is not None:
            candidates.append(
                planner._evaluate_support(
                    agent,
                    context,
                    ActionProposal(
                        action_type="talk",
                        reason="speaks with a trusted nearby agent",
                        predicted_outcome="should reinforce a bond or learn something",
                        target_agent_id=nearby_target_id,
                    ),
                    "a strong local social target is available",
                    social_target=True,
                    situational_bonus=0.05,
                    extra_metadata={"target_agent_id": nearby_target_id},
                )
            )
        candidates.append(
            planner._evaluate_support(
                agent,
                context,
                ActionProposal(
                    action_type="move",
                    reason="moves toward the tavern for company",
                    predicted_outcome="should find social opportunities soon",
                    target_location="tavern",
                ),
                "tavern looks like the best social hub",
                situational_bonus=0.03,
            )
        )
        candidates.append(
            planner._evaluate_support(
                agent,
                context,
                ActionProposal(
                    action_type="move",
                    reason="moves toward the village center",
                    predicted_outcome="should keep social options open",
                    target_location="well",
                ),
                "the village center keeps social options open",
                situational_bonus=0.02,
            )
        )
    elif goal_name == "explore":
        if strongest_signal is not None:
            if strongest_signal.location_key == current_location:
                candidates.append(
                    planner._evaluate_support(
                        agent,
                        context,
                        ActionProposal(
                            action_type="investigate",
                            reason="checks the nearby anomaly",
                            predicted_outcome="should resolve uncertainty",
                            target_location=current_location,
                        ),
                        "a local signal is worth investigating",
                        situational_bonus=strongest_signal.intensity * 0.10,
                    )
                )
            else:
                candidates.append(
                    planner._evaluate_support(
                        agent,
                        context,
                        ActionProposal(
                            action_type="move",
                            reason="heads toward the strongest signal",
                            predicted_outcome="should get closer to a salient anomaly",
                            target_location=strongest_signal.location_key,
                        ),
                        "a salient signal is pulling exploration",
                        situational_bonus=strongest_signal.intensity * 0.08,
                    )
                )
        candidates.append(
            planner._evaluate_support(
                agent,
                context,
                ActionProposal(
                    action_type="move",
                    reason="heads into the forest to explore",
                    predicted_outcome="may discover information or resources",
                    target_location="forest",
                ),
                "forest still looks worth exploring",
                situational_bonus=0.04 if not context.world.is_night else -0.08,
            )
        )
    elif goal_name == "accumulate_wealth":
        for location_key in ("field", "forest"):
            candidates.append(
                planner._evaluate_support(
                    agent,
                    context,
                    ActionProposal(
                        action_type="move",
                        reason=f"heads toward {location_key} for resources",
                        predicted_outcome="should find productive work",
                        target_location=location_key,
                    ),
                    f"{location_key} looks productive",
                    resource_sensitive=True,
                    situational_bonus=0.03,
                )
            )
    elif goal_name == "seek_knowledge":
        if agent.artifacts:
            candidates.append(
                planner._evaluate_support(
                    agent,
                    context,
                    ActionProposal(
                        action_type="read",
                        reason="studies existing artifacts",
                        predicted_outcome="should extract knowledge directly",
                        target_location=current_location,
                    ),
                    "artifacts already support study",
                    situational_bonus=0.10,
                )
            )
        if agent.inventory.get("wood", 0) >= 5 and agent.calm > 0.6:
            candidates.append(
                planner._evaluate_support(
                    agent,
                    context,
                    ActionProposal(
                        action_type="write",
                        reason="documents observations",
                        predicted_outcome="should externalize and refine knowledge",
                        target_location=current_location,
                    ),
                    "conditions support writing something down",
                    situational_bonus=0.08,
                )
            )
        candidates.append(
            planner._evaluate_support(
                agent,
                context,
                ActionProposal(
                    action_type="move",
                    reason="goes where people exchange information",
                    predicted_outcome="should hear useful rumors or perspectives",
                    target_location="tavern",
                ),
                "tavern looks promising for information exchange",
                situational_bonus=0.04,
            )
        )

    return candidates
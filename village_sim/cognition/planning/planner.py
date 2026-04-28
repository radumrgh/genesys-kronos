from __future__ import annotations
import math
from typing import TYPE_CHECKING, Any, Optional
from village_sim.agents.models import Goal, GoalStatus
from village_sim.agents.roles import get_role_profile
from village_sim.cognition.rule_engine import ActionRuleEngine, RuleEvaluationResult
from village_sim.cognition.utility import ActionProposal, DecisionContext
from village_sim.world.models import LocationType
from village_sim.cognition.tom import TheoryOfMind
from village_sim.cognition.strategy import StrategyManager
from village_sim.cognition.narrative_identity import IdentityInfluence
from village_sim.simulation.coefficients import COEFFICIENTS
from village_sim.memory.models import (
    BELIEF_SOURCE_INFERENCE,
    BELIEF_SOURCE_OBSERVATION,
    BELIEF_SOURCE_RUMOR,
)

CO_HTN = COEFFICIENTS["htn"]

if TYPE_CHECKING:
    from village_sim.agents import AgentState
    from village_sim.world.models import WorldState
    from village_sim.cognition.causal import CausalEngine


class HTNPlanner:
    """Hierarchical Task Network Planner.

    Translates high-level goals into primitive actions.
    Supports multi-hop reasoning chains for Proto-AGI.
    """

    MAX_PLANNING_DEPTH = 3
    CAUSAL_VETO_THRESHOLD = 0.3
    DESPAIR_OVERRIDE_THRESHOLD = 0.9
    EXPERIMENT_MIN_CURIOSITY = 0.3
    EXPERIMENT_MIN_HEALTH = 0.4
    EXPERIMENT_PRIORITY_MULTIPLIER = 1.2
    EXPERIMENT_MAX_PRIORITY = 2.0
    PRAYER_MIN_CURIOSITY = 0.6
    PRAYER_MIN_AGE = 200
    PRAYER_MIN_HEALTH = 0.6
    PRAYER_MAX_HUNGER = 0.5
    PRAYER_MAX_FATIGUE = 0.5
    POPULATION_PRIORITY_MAX = 10.0
    POPULATION_PRIORITY_STEEPNESS = 0.5
    POPULATION_PRIORITY_MIDPOINT = 15
    FAMILY_FOOD_TARGET = 8
    FAMILY_HEALTH_TARGET = 0.8
    FAMILY_AGGRESSIVE_CEILING = 20
    FAMILY_SURVIVAL_PRIORITY_EXPONENT = 3.0
    SOCIAL_TARGET_DEFAULT_REPUTATION = 0.5
    LOW_ENERGY_TRIGGER_THRESHOLD = 0.25
    LOW_ENERGY_REST_MULTIPLIER = 1.35
    SIGNAL_SUPPRESSION_RADIUS = 4
    SIGNAL_SUPPRESSION_INTENSITY = 0.55
    THREAT_EXPERIMENT_FEAR_MAX = 0.45
    THREAT_PRAYER_FEAR_MAX = 0.40
    THREAT_REPRODUCTION_FEAR_MAX = 0.35
    GOAL_CONTEXT_WEIGHT = 0.0
    SAFE_LOCATION_WEIGHT = 0.16
    DANGER_LOCATION_WEIGHT = 0.24
    ABUNDANCE_LOCATION_WEIGHT = 0.18
    SCARCITY_LOCATION_WEIGHT = 0.18
    TRUSTWORTHY_TARGET_WEIGHT = 0.18
    UNTRUSTWORTHY_TARGET_WEIGHT = 0.20
    SOCIAL_TRUST_WEIGHT = 0.10
    TRACE_RULE_SCALE = 0.80
    TRACE_BELIEF_SCALE = 0.60
    FOOD_PATH_MARGIN = 0.04
    SOCIAL_TALK_MARGIN = 0.03
    PROACTIVE_FOOD_BUFFER = 2
    SOFT_SURVIVAL_REPLAN_MIN_SCORE = 0.10
    SOFT_SURVIVAL_REPLAN_MARGIN = 0.02
    TRANSIENT_TRACE_KEYS = {
        "planner_rule_modifier",
        "planner_belief_modifier",
        "planner_causal_modifier",
        "planner_cf_modifier",
        "planner_applied_rules",
        "planner_applied_rule_ids",
        "planner_context_reasons",
    }

    def __init__(
        self,
        world: WorldState,
        experiment_engine=None,
        causal_engine: Optional[CausalEngine] = None,
        counterfactual_engine: Optional[CounterfactualEngine] = None,
        norms_engine=None,
        emergent_norms_engine=None,
        neural_causal_manager=None,
        forward_model_manager=None,
        concept_formation_engine=None,
        global_workspace=None,
    ):
        self.world = world
        self._experiment_engine = experiment_engine
        self._causal_engine = causal_engine
        self._counterfactual_engine = counterfactual_engine
        self._norms_engine = norms_engine
        self._emergent_norms_engine = emergent_norms_engine
        self._neural_causal_manager = neural_causal_manager
        self._forward_model_manager = forward_model_manager
        self._concept_formation_engine = concept_formation_engine
        self._global_workspace = global_workspace
        self.rule_engine = ActionRuleEngine()
        # Phase 31: pending intrinsic goals from OpenEndedGoalGenerator
        self._pending_intrinsic_goals: list[tuple[dict[str, Any], float]] = []

    def _sync_neural_dag(self, agent: AgentState) -> None:
        """Phase 32: Sync NeuralCausalDiscovery graph into CausalEngine DAG."""
        if self._causal_engine is None or self._neural_causal_manager is None:
            return
        neural = self._neural_causal_manager.get(agent.agent_id)
        if neural is None:
            return
        graph = neural.get_causal_graph()
        if graph is not None:
            self._causal_engine.build_dag_from_neural(graph)

    def get_next_action(
        self,
        agent: AgentState,
        agents: list[AgentState],
        context: DecisionContext | None = None,
    ) -> Optional[dict]:
        """Returns the next primitive action for the agent based on their goal stack."""
        agent.planning_chain = []
        forced_goal_name: str | None = None
        forced_goal_metadata: dict[str, Any] | None = None

        # Fix 1: Respect min_goal_lifetime to reduce churn, BUT always allow
        # survival-critical replanning to avoid starvation.
        min_life = (
            getattr(context, "min_goal_lifetime", 0) if context is not None else 0
        )
        if agent.goal_stack:
            critical_hunger = agent.hunger > CO_HTN.CRITICAL_HUNGER_THRESHOLD
            critical_fatigue = agent.fatigue > CO_HTN.CRITICAL_FATIGUE_THRESHOLD
            # Phase 49: Goal Locking (Self-Fulfilling Prophecy)
            # High ego agents lock their goals, making them much harder to abandon.
            ego = 0.5
            if hasattr(agent, "narrative_self") and agent.narrative_self is not None:
                ego = agent.narrative_self.identity_traits.get("ego_strength", 0.5)

            # Lock multiplier: High ego (0.9) triples the required goal lifetime
            lock_multiplier = 1.0 + (ego * 2.0)
            min_lifetime = getattr(context, "min_goal_lifetime", 0) * lock_multiplier

            can_replan = agent.goal_lifetime_ticks >= min_lifetime

            active_high_goal = next(
                (
                    goal.name
                    for goal in agent.goal_stack
                    if goal.name != "survive" and not goal.name.startswith("op_")
                ),
                agent.goal_stack[0].name,
            )

            is_survival_goal = active_high_goal in {"survive", "get_food", "rest"}
            # Survival-critical: ALWAYS replan regardless of min_goal_lifetime
            if (critical_hunger or critical_fatigue) and not is_survival_goal:
                # Phase 49: Even in critical hunger, high-ego agents might resist
                # unless health is actually dropping.
                if agent.health > 0.4 and ego > 0.8:
                    can_replan = False  # Locked in!
                else:
                    agent.goal_stack = []
                    agent.goal_lifetime_ticks = 0
            elif can_replan and context is not None and not is_survival_goal:
                forced_goal = self._preferred_survival_replan(
                    agent,
                    context,
                    active_high_goal,
                )
                if forced_goal is not None:
                    agent.goal_stack = []
                    agent.goal_lifetime_ticks = 0
                    forced_goal_name = forced_goal["goal_name"]
                    forced_goal_metadata = forced_goal["trace"]

        if not agent.goal_stack:
            self._generate_high_level_goals(
                agent,
                agents,
                context,
                forced_goal_name=forced_goal_name,
                forced_goal_metadata=forced_goal_metadata,
            )
            if not agent.goal_stack:
                return None

        result = self._process_stack(agent, agents, context)
        if result is None:
            agent.goal_stack = []
            agent.goal_lifetime_ticks = 0
            self._generate_high_level_goals(agent, agents, context)
            if agent.goal_stack:
                return self._process_stack(agent, agents, context)
            return None

        return result

    def _generate_high_level_goals(
        self,
        agent: AgentState,
        agents: list[AgentState],
        context: DecisionContext | None = None,
        *,
        forced_goal_name: str | None = None,
        forced_goal_metadata: dict[str, Any] | None = None,
    ):
        from village_sim.cognition.planning.goal_builder import (
            generate_high_level_goals as generate_high_level_goals_func,
        )

        return generate_high_level_goals_func(
            self,
            agent,
            agents,
            context,
            forced_goal_name=forced_goal_name,
            forced_goal_metadata=forced_goal_metadata,
        )

    def _build_goal_weights(self, agent: AgentState) -> dict[str, float]:
        from village_sim.cognition.planning.goal_builder import (
            build_goal_weights as build_goal_weights_func,
        )

        return build_goal_weights_func(self, agent)

    def _survival_weight(self, value: float, weight: float, threshold: float) -> float:
        from village_sim.cognition.planning.goal_builder import (
            survival_weight as survival_weight_func,
        )

        return survival_weight_func(self, value, weight, threshold)

    def _apply_ambition_weights(
        self, agent: AgentState, weights: dict[str, float]
    ) -> None:
        from village_sim.cognition.planning.goal_builder import (
            apply_ambition_weights as apply_ambition_weights_func,
        )

        return apply_ambition_weights_func(self, agent, weights)

    def _apply_despair_override(
        self, agent: AgentState, weights: dict[str, float]
    ) -> None:
        from village_sim.cognition.planning.goal_builder import (
            apply_despair_override as apply_despair_override_func,
        )

        return apply_despair_override_func(self, agent, weights)

    def _add_role_goals(self, root: Goal, agent: AgentState) -> None:
        from village_sim.cognition.planning.goal_builder import (
            add_role_goals as add_role_goals_func,
        )

        return add_role_goals_func(self, root, agent)

    def _add_weighted_goal(
        self,
        root: Goal,
        goal_name: str,
        priority: float,
        threshold: float = 0.0,
        metadata: Optional[dict] = None,
    ) -> None:
        from village_sim.cognition.planning.goal_builder import (
            add_weighted_goal as add_weighted_goal_func,
        )

        return add_weighted_goal_func(
            self, root, goal_name, priority, threshold, metadata
        )

    def _add_weighted_survival_goals(
        self,
        root: Goal,
        weights: dict[str, float],
        goal_metadata: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        from village_sim.cognition.planning.goal_builder import (
            add_weighted_survival_goals as add_weighted_survival_goals_func,
        )

        return add_weighted_survival_goals_func(self, root, weights, goal_metadata)

    def _can_experiment(self, agent: AgentState) -> bool:
        from village_sim.cognition.planning.goal_builder import (
            can_experiment as can_experiment_func,
        )

        return can_experiment_func(self, agent)

    def _has_salient_signal_nearby(self, agent: AgentState) -> bool:
        from village_sim.cognition.planning.goal_builder import (
            has_salient_signal_nearby as has_salient_signal_nearby_func,
        )

        return has_salient_signal_nearby_func(self, agent)

    def _add_experiment_goal(
        self,
        root: Goal,
        agent: AgentState,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        from village_sim.cognition.planning.goal_builder import (
            add_experiment_goal as add_experiment_goal_func,
        )

        return add_experiment_goal_func(self, root, agent, metadata)

    def _add_prayer_goal(
        self,
        root: Goal,
        agent: AgentState,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        from village_sim.cognition.planning.goal_builder import (
            add_prayer_goal as add_prayer_goal_func,
        )

        return add_prayer_goal_func(self, root, agent, metadata)

    def _add_reproduction_goal(
        self, root: Goal, agent: AgentState, agents: list[AgentState]
    ) -> None:
        from village_sim.cognition.planning.goal_builder import (
            add_reproduction_goal as add_reproduction_goal_func,
        )

        return add_reproduction_goal_func(self, root, agent, agents)

    def _population_pressure_priority(self, alive_count: int) -> float:
        from village_sim.cognition.planning.goal_builder import (
            population_pressure_priority as population_pressure_priority_func,
        )

        return population_pressure_priority_func(self, alive_count)

    def _best_social_target(self, agent: AgentState) -> str | None:
        from village_sim.cognition.planning.goal_builder import (
            best_social_target as best_social_target_func,
        )

        return best_social_target_func(self, agent)

    def _add_social_and_explore_goals(
        self,
        root: Goal,
        agent: AgentState,
        weights: dict[str, float],
        goal_metadata: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        from village_sim.cognition.planning.goal_builder import (
            add_social_and_explore_goals as add_social_and_explore_goals_func,
        )

        return add_social_and_explore_goals_func(
            self, root, agent, weights, goal_metadata
        )

    def _add_redstone_goal(self, root: Goal, agent: AgentState) -> None:
        from village_sim.cognition.planning.goal_builder import (
            add_redstone_goal as add_redstone_goal_func,
        )

        return add_redstone_goal_func(self, root, agent)

    def _add_attack_goal(self, root: Goal, agent: AgentState) -> None:
        from village_sim.cognition.planning.goal_builder import (
            add_attack_goal as add_attack_goal_func,
        )

        return add_attack_goal_func(self, root, agent)

    def _add_intrinsic_goals(self, root: Goal, agent: AgentState) -> None:
        from village_sim.cognition.planning.goal_builder import (
            add_intrinsic_goals as add_intrinsic_goals_func,
        )

        return add_intrinsic_goals_func(self, root, agent)

    def _track_intrinsic_completion(self, agent: AgentState, goal: Goal) -> None:
        """Phase 31: If a completed goal was injected from an intrinsic generator,
        record its name so the pipeline can update OpenEndedGoalGenerator progress."""
        if goal.metadata.get("intrinsic") or goal.metadata.get("intrinsic_subgoal"):
            agent.completed_intrinsic_goals.append(goal.name)

    def _process_stack(
        self,
        agent: AgentState,
        agents: list[AgentState],
        context: DecisionContext | None = None,
    ) -> Optional[dict]:
        """Iteratively decomposes goals until a primitive operator is found."""
        while agent.goal_stack:
            current = agent.goal_stack[-1]

            # If current goal is an operator, check for completion
            if current.name.startswith("op_"):
                # If it's the first time we see this operator, return it
                if current.status == GoalStatus.PENDING:
                    current.status = GoalStatus.ACTIVE
                    return self._decompose_goal(agent, current, context)

                # If it was already active, check if it's done
                if self._check_operator_completion(agent, current, agents):
                    current.status = GoalStatus.COMPLETED
                    self._update_performance(agent, current)
                    self._track_intrinsic_completion(agent, current)
                    agent.goal_stack.pop()
                    continue
                else:
                    # Still working on it (e.g. op_move)
                    return self._decompose_goal(agent, current, context)

            # If current goal is a leaf, try to decompose it
            if not current.subgoals:
                operator = self._decompose_goal(agent, current, context)
                if operator:
                    # If decompose returned an operator directly, it means it's a primitive goal
                    # We should push it or return it. But decompose_goal for leaves
                    # usually adds subgoals.
                    return operator

                # If decomposition added subgoals, continue to process them
                if current.subgoals:
                    continue

                # Tier 3: Plan repair — try to fix the plan before failing
                repaired = self._attempt_plan_repair(agent, current, context)
                if repaired:
                    current.status = GoalStatus.PENDING
                    # Continue processing the new subgoals
                    continue

                # If no operator and no subgoals, this goal cannot be satisfied
                current.status = GoalStatus.FAILED
                self._update_performance(agent, current)
                agent.goal_stack.pop()
                continue

            # If subgoals exist, find the one with highest priority among non-finished ones
            unfinished = [g for g in current.subgoals if not g.is_finished()]
            if unfinished:
                next_subgoal = max(unfinished, key=lambda g: g.priority)
                agent.goal_stack.append(next_subgoal)
            else:
                # All subgoals finished
                current.status = GoalStatus.COMPLETED
                self._update_performance(agent, current)
                self._track_intrinsic_completion(agent, current)
                agent.goal_stack.pop()

        return None

    def _check_operator_completion(
        self, agent: AgentState, goal: Goal, agents: list[AgentState]
    ) -> bool:
        """Determines if a primitive operator has completed its work."""
        if goal.name == "op_move":
            target_key = goal.metadata.get("target")
            target_agent = goal.metadata.get("target_agent_id")

            if target_key:
                current_loc = self.world.location_key_at(agent.position)
                return current_loc == target_key
            if target_agent:
                target = next((a for a in agents if a.agent_id == target_agent), None)
                if target:
                    distance = agent.position.distance_to(target.position)
                    return distance <= 1.5
                return True  # If target agent is gone, we're done here

        # Most actions are atomic for the planner's perspective (1 tick)
        return True

    def _update_performance(self, agent: AgentState, goal: Goal):
        """Update agent's self-model based on goal outcome."""
        if goal.name == "survive" or goal.name.startswith("op_"):
            return  # Don't track top-level or primitive ops

        success = 1.0 if goal.status == GoalStatus.COMPLETED else 0.0
        # Moving average for success rate
        alpha = 0.2
        agent.plan_success_rate = (alpha * success) + (
            (1 - alpha) * agent.plan_success_rate
        )

        # Phase 2: Despair mechanic
        if success == 0.0:
            agent.update_emotions(
                despair_delta=COEFFICIENTS["emotional"].DESPAIR_GROWTH_RATE
            )
        else:
            agent.update_emotions(
                despair_delta=-COEFFICIENTS["emotional"].DESPAIR_RECOVERY_RATE
            )

        # High failure rate leads to compounding despair
        if agent.plan_success_rate < 0.2:
            agent.update_emotions(despair_delta=0.05)

        # Track efficiency (needs delta / ticks) - simplest version for now
        # We'll just append success to history as a proxy for efficiency
        agent.efficiency_history.append(success)
        if len(agent.efficiency_history) > 50:
            agent.efficiency_history.pop(0)

    def _decompose_goal(
        self,
        agent: AgentState,
        goal: Goal,
        context: DecisionContext | None = None,
    ) -> Optional[dict]:
        """HTN Methods: Logic for decomposing goals into tasks or primitive actions."""
        decomposers = {
            "get_food": self._decompose_get_food,
            "socialize": self._decompose_socialize,
            "rest": self._decompose_rest,
            "explore": self._decompose_explore,
            "mischief": self._decompose_mischief,
            "accumulate_wealth": self._decompose_accumulate_wealth,
            "seek_knowledge": self._decompose_seek_knowledge,
            "compound_form_family": self._decompose_form_family,
            "experiment": self._decompose_experiment,
            "pray": self._decompose_pray,
            "op_welfare": self._decompose_welfare,
            "op_craft": self._decompose_craft,
            "op_build": self._decompose_build,
        }
        decomposer = decomposers.get(goal.name)
        if decomposer is not None:
            return decomposer(agent, goal, context)

        if goal.name == "op_experiment":
            item1 = goal.metadata.get("item1", "wood")
            item2 = goal.metadata.get("item2", "stone")
            goal.add_reasoning_step(f"Executing: {item1} + {item2}")
            return {
                "action_type": "experiment",
                "metadata": {"item1": item1, "item2": item2},
            }

        if goal.name == "op_pray":
            goal.add_reasoning_step("Praying to unknown power")
            return {
                "action_type": "pray",
                "metadata": goal.metadata,
            }

        if goal.name.startswith("op_"):
            goal.add_reasoning_step(f"Executing primitive: {goal.name}")
            return {"action_type": goal.name[3:], "metadata": goal.metadata}

        return None

    def _goal_step(
        self,
        name: str,
        depth: int,
        reasoning: str,
        metadata: Optional[dict] = None,
    ) -> Goal:
        from village_sim.cognition.planning.support_engine import (
            goal_step as goal_step_func,
        )

        return goal_step_func(self, name, depth, reasoning, metadata)

    def _add_sibling_goals(self, parent: Goal, *children: Goal) -> None:
        from village_sim.cognition.planning.support_engine import (
            add_sibling_goals as add_sibling_goals_func,
        )

        return add_sibling_goals_func(self, parent, *children)

    def _merge_metadata(
        self,
        base: dict[str, Any] | None,
        extra: dict[str, Any] | None,
    ) -> dict[str, Any]:
        from village_sim.cognition.planning.support_engine import (
            merge_metadata as merge_metadata_func,
        )

        return merge_metadata_func(self, base, extra)

    def _step_metadata(
        self,
        goal: Goal,
        metadata: dict[str, Any] | None = None,
        *,
        carry_goal_trace: bool = False,
    ) -> dict[str, Any]:
        from village_sim.cognition.planning.support_engine import (
            step_metadata as step_metadata_func,
        )

        return step_metadata_func(
            self, goal, metadata, carry_goal_trace=carry_goal_trace
        )

    def _route_trace(
        self,
        goal: Goal,
        route_trace: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        from village_sim.cognition.planning.support_engine import (
            route_trace as route_trace_func,
        )

        return route_trace_func(self, goal, route_trace)

    def _belief_signal(
        self,
        agent: AgentState,
        context: DecisionContext,
        subject: str,
        predicate: str,
        object_value: str,
    ) -> float:
        from village_sim.cognition.planning.support_engine import (
            belief_signal as belief_signal_func,
        )

        return belief_signal_func(
            self, agent, context, subject, predicate, object_value
        )

    def _location_support_modifier(
        self,
        agent: AgentState,
        context: DecisionContext,
        location_key: str,
        *,
        resource_sensitive: bool = False,
    ) -> float:
        from village_sim.cognition.planning.support_engine import (
            location_support_modifier as location_support_modifier_func,
        )

        return location_support_modifier_func(
            self, agent, context, location_key, resource_sensitive=resource_sensitive
        )

    def _target_support_modifier(
        self,
        agent: AgentState,
        context: DecisionContext,
        target_agent_id: str,
    ) -> float:
        from village_sim.cognition.planning.support_engine import (
            target_support_modifier as target_support_modifier_func,
        )

        return target_support_modifier_func(self, agent, context, target_agent_id)

    def _support_trace(
        self,
        description: str,
        evaluation: RuleEvaluationResult,
        belief_modifier: float,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        from village_sim.cognition.planning.support_engine import (
            support_trace as support_trace_func,
        )

        return support_trace_func(self, description, evaluation, belief_modifier, extra)

    def _causal_bias(self, agent: AgentState, action_type: str) -> float:
        from village_sim.cognition.planning.support_engine import (
            causal_bias as causal_bias_func,
        )

        return causal_bias_func(self, agent, action_type)

    def submit_intrinsic_goal(self, goal_data: dict[str, Any], weight: float) -> None:
        """Phase 31: Accept an intrinsic goal from OpenEndedGoalGenerator.

        The goal will be incorporated into the next goal-stack generation.
        """
        self._pending_intrinsic_goals.append((goal_data, weight))

    def _flush_intrinsic_goals(self) -> list[tuple[dict[str, Any], float]]:
        """Return and clear pending intrinsic goals."""
        goals = list(self._pending_intrinsic_goals)
        self._pending_intrinsic_goals.clear()
        return goals

    def _counterfactual_bias(self, agent: AgentState, action_type: str) -> float:
        from village_sim.cognition.planning.support_engine import (
            counterfactual_bias as counterfactual_bias_func,
        )

        return counterfactual_bias_func(self, agent, action_type)

    def _norm_compliance_bias(
        self, agent: AgentState, proposal: ActionProposal
    ) -> float:
        from village_sim.cognition.planning.support_engine import (
            norm_compliance_bias as norm_compliance_bias_func,
        )

        return norm_compliance_bias_func(self, agent, proposal)

    def _concept_modulation(self, agent: AgentState, proposal: ActionProposal) -> float:
        from village_sim.cognition.planning.support_engine import (
            concept_modulation as concept_modulation_func,
        )

        return concept_modulation_func(self, agent, proposal)

    def _evaluate_support(
        self,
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
        from village_sim.cognition.planning.support_engine import (
            evaluate_support as evaluate_support_func,
        )

        return evaluate_support_func(
            self,
            agent,
            context,
            proposal,
            description,
            resource_sensitive=resource_sensitive,
            social_target=social_target,
            situational_bonus=situational_bonus,
            extra_metadata=extra_metadata,
        )

    def _strongest_signal(self, context: DecisionContext):
        from village_sim.cognition.planning.support_engine import (
            strongest_signal as strongest_signal_func,
        )

        return strongest_signal_func(self, context)

    def _best_nearby_social_target(
        self,
        agent: AgentState,
        context: DecisionContext,
    ) -> str | None:
        from village_sim.cognition.planning.support_engine import (
            best_nearby_social_target as best_nearby_social_target_func,
        )

        return best_nearby_social_target_func(self, agent, context)

    def _best_goal_support(
        self,
        agent: AgentState,
        context: DecisionContext,
        goal_name: str,
    ) -> dict[str, Any] | None:
        from village_sim.cognition.planning.support_engine import (
            best_goal_support as best_goal_support_func,
        )

        return best_goal_support_func(self, agent, context, goal_name)

    def _preferred_survival_replan(
        self,
        agent: AgentState,
        context: DecisionContext,
        active_high_goal: str,
    ) -> dict[str, Any] | None:
        from village_sim.cognition.planning.support_engine import (
            preferred_survival_replan as preferred_survival_replan_func,
        )

        return preferred_survival_replan_func(self, agent, context, active_high_goal)

    def _should_proactively_replenish_food(
        self,
        agent: AgentState,
        context: DecisionContext,
    ) -> bool:
        from village_sim.cognition.planning.support_engine import (
            should_proactively_replenish_food as should_proactively_replenish_food_func,
        )

        return should_proactively_replenish_food_func(self, agent, context)

    def _should_replenish_before_eating(
        self,
        agent: AgentState,
        route: dict[str, Any],
    ) -> bool:
        from village_sim.cognition.planning.support_engine import (
            should_replenish_before_eating as should_replenish_before_eating_func,
        )

        return should_replenish_before_eating_func(self, agent, route)

    def _goal_support_candidates(
        self,
        agent: AgentState,
        context: DecisionContext,
        goal_name: str,
    ) -> list[dict[str, Any]]:
        from village_sim.cognition.planning.support_engine import (
            goal_support_candidates as goal_support_candidates_func,
        )

        return goal_support_candidates_func(self, agent, context, goal_name)

    def _apply_contextual_goal_biases(
        self,
        agent: AgentState,
        context: DecisionContext,
        weights: dict[str, float],
    ) -> dict[str, dict[str, Any]]:
        from village_sim.cognition.planning.goal_builder import (
            apply_contextual_goal_biases as apply_contextual_goal_biases_func,
        )

        return apply_contextual_goal_biases_func(self, agent, context, weights)

    def _choose_food_route(
        self,
        agent: AgentState,
        context: DecisionContext,
    ) -> dict[str, Any]:
        from village_sim.cognition.planning.decomposers.food import (
            choose_food_route as choose_food_route_func,
        )

        return choose_food_route_func(self, agent, context)

    def _choose_rest_route(
        self,
        agent: AgentState,
        context: DecisionContext,
    ) -> dict[str, Any]:
        from village_sim.cognition.planning.decomposers.rest import (
            choose_rest_route as choose_rest_route_func,
        )

        return choose_rest_route_func(self, agent, context)

    def _choose_social_route(
        self,
        agent: AgentState,
        goal: Goal,
        context: DecisionContext,
    ) -> dict[str, Any]:
        from village_sim.cognition.planning.decomposers.social import (
            choose_social_route as choose_social_route_func,
        )

        return choose_social_route_func(self, agent, goal, context)

    def _choose_wealth_route(
        self,
        agent: AgentState,
        context: DecisionContext,
    ) -> dict[str, Any]:
        from village_sim.cognition.planning.decomposers.wealth import (
            choose_wealth_route as choose_wealth_route_func,
        )

        return choose_wealth_route_func(self, agent, context)

    def _choose_knowledge_route(
        self,
        agent: AgentState,
        context: DecisionContext,
    ) -> dict[str, Any]:
        from village_sim.cognition.planning.decomposers.knowledge import (
            choose_knowledge_route as choose_knowledge_route_func,
        )

        return choose_knowledge_route_func(self, agent, context)

    def _choose_explore_route(
        self,
        agent: AgentState,
        context: DecisionContext,
    ) -> dict[str, Any]:
        from village_sim.cognition.planning.decomposers.explore import (
            choose_explore_route as choose_explore_route_func,
        )

        return choose_explore_route_func(self, agent, context)

    def _decompose_get_food(
        self,
        agent: AgentState,
        goal: Goal,
        context: DecisionContext | None = None,
    ) -> Optional[dict]:
        from village_sim.cognition.planning.decomposers.food import (
            decompose_get_food as decompose_get_food_func,
        )

        return decompose_get_food_func(self, agent, goal, context)

    def _decompose_socialize(
        self,
        agent: AgentState,
        goal: Goal,
        context: DecisionContext | None = None,
    ) -> Optional[dict]:
        from village_sim.cognition.planning.decomposers.social import (
            decompose_socialize as decompose_socialize_func,
        )

        return decompose_socialize_func(self, agent, goal, context)

    def _decompose_rest(
        self,
        agent: AgentState,
        goal: Goal,
        context: DecisionContext | None = None,
    ) -> Optional[dict]:
        from village_sim.cognition.planning.decomposers.rest import (
            decompose_rest as decompose_rest_func,
        )

        return decompose_rest_func(self, agent, goal, context)

    def _decompose_explore(
        self,
        agent: AgentState,
        goal: Goal,
        context: DecisionContext | None = None,
    ) -> Optional[dict]:
        from village_sim.cognition.planning.decomposers.explore import (
            decompose_explore as decompose_explore_func,
        )

        return decompose_explore_func(self, agent, goal, context)

    def _decompose_mischief(self, _agent: AgentState, goal: Goal) -> Optional[dict]:
        from village_sim.cognition.planning.decomposers.misc import (
            decompose_mischief as decompose_mischief_func,
        )

        return decompose_mischief_func(self, _agent, goal)

    def _decompose_accumulate_wealth(
        self,
        agent: AgentState,
        goal: Goal,
        context: DecisionContext | None = None,
    ) -> Optional[dict]:
        from village_sim.cognition.planning.decomposers.wealth import (
            decompose_accumulate_wealth as decompose_accumulate_wealth_func,
        )

        return decompose_accumulate_wealth_func(self, agent, goal, context)

    def _decompose_seek_knowledge(
        self,
        agent: AgentState,
        goal: Goal,
        context: DecisionContext | None = None,
    ) -> Optional[dict]:
        # Level 10: Centralized Knowledge
        # 1. If at Archive and it has books, read them
        from village_sim.cognition.planning.decomposers.knowledge import (
            decompose_seek_knowledge as decompose_seek_knowledge_func,
        )

        return decompose_seek_knowledge_func(self, agent, goal, context)

    def _decompose_form_family(
        self,
        agent: AgentState,
        goal: Goal,
        _context: DecisionContext | None = None,
    ) -> Optional[dict]:
        from village_sim.cognition.planning.decomposers.family import (
            decompose_form_family as decompose_form_family_func,
        )

        return decompose_form_family_func(self, agent, goal, _context)

    def _decompose_experiment(
        self,
        agent: AgentState,
        goal: Goal,
        _context: DecisionContext | None = None,
    ) -> Optional[dict]:
        from village_sim.cognition.planning.decomposers.experiment import (
            decompose_experiment as decompose_experiment_func,
        )

        return decompose_experiment_func(self, agent, goal, _context)

    def _decompose_pray(
        self,
        _agent: AgentState,
        goal: Goal,
        _context: DecisionContext | None = None,
    ) -> Optional[dict]:
        from village_sim.cognition.planning.decomposers.experiment import (
            decompose_pray as decompose_pray_func,
        )

        return decompose_pray_func(self, _agent, goal, _context)

    def _decompose_welfare(
        self,
        agent: AgentState,
        goal: Goal,
        _context: DecisionContext | None = None,
    ) -> Optional[dict]:
        from village_sim.cognition.planning.decomposers.misc import (
            decompose_welfare as decompose_welfare_func,
        )

        return decompose_welfare_func(self, agent, goal, _context)

    def _decompose_craft(
        self,
        agent: AgentState,
        goal: Goal,
        _context: DecisionContext | None = None,
    ) -> Optional[dict]:
        from village_sim.cognition.planning.decomposers.misc import (
            decompose_craft as decompose_craft_func,
        )

        return decompose_craft_func(self, agent, goal, _context)

    def _decompose_build(
        self,
        agent: AgentState,
        goal: Goal,
        _context: DecisionContext | None = None,
    ) -> Optional[dict]:
        from village_sim.cognition.planning.decomposers.misc import (
            decompose_build as decompose_build_func,
        )

        return decompose_build_func(self, agent, goal, _context)

    # ------------------------------------------------------------------
    # Tier 3: Plan Repair
    # ------------------------------------------------------------------

    def _attempt_plan_repair(
        self,
        agent: AgentState,
        goal: Goal,
        context: DecisionContext | None = None,
    ) -> bool:
        """Attempt to repair a failed goal by substituting alternative methods.

        Returns True if repair succeeded and goal has new subgoals.
        """
        repair_methods = {
            "get_food": self._repair_get_food,
            "rest": self._repair_rest,
            "explore": self._repair_explore,
            "socialize": self._repair_socialize,
        }
        repair_fn = repair_methods.get(goal.name)
        if repair_fn is None:
            return False
        return repair_fn(agent, goal, context)

    def _repair_get_food(
        self, agent: AgentState, goal: Goal, context: DecisionContext | None
    ) -> bool:
        """If food gathering failed, try alternative sources or crafting."""
        # Try alternative location
        if agent.inventory.get("wood", 0) >= 3 and agent.inventory.get("stone", 0) >= 1:
            goal.add_subgoal(Goal("op_craft", priority=0.9, metadata={"item": "tool"}))
            goal.add_reasoning_step("Repair: crafting tool to improve gathering")
            return True
        # Fallback: forage anywhere
        goal.add_subgoal(Goal("op_move", priority=0.8, metadata={"target": "field"}))
        goal.add_subgoal(Goal("op_gather", priority=0.9, metadata={"resource": "food"}))
        goal.add_reasoning_step("Repair: fallback forage in field")
        return True

    def _repair_rest(
        self, agent: AgentState, goal: Goal, context: DecisionContext | None
    ) -> bool:
        """If rest failed (e.g., home unsafe), try alternative resting spots."""
        goal.add_subgoal(Goal("op_move", priority=0.9, metadata={"target": "tavern"}))
        goal.add_subgoal(Goal("op_rest", priority=1.0))
        goal.add_reasoning_step("Repair: resting at tavern instead of home")
        return True

    def _repair_explore(
        self, agent: AgentState, goal: Goal, context: DecisionContext | None
    ) -> bool:
        """If explore failed, try a safer or closer target."""
        goal.add_subgoal(Goal("op_move", priority=0.8, metadata={"target": "well"}))
        goal.add_reasoning_step("Repair: exploring well as safer fallback")
        return True

    def _repair_socialize(
        self, agent: AgentState, goal: Goal, context: DecisionContext | None
    ) -> bool:
        """If socialize failed (target absent), try next best social target."""
        alt_target = self._best_social_target(agent)
        if alt_target:
            goal.add_subgoal(
                Goal("op_move", priority=0.8, metadata={"target_agent_id": alt_target})
            )
            goal.add_subgoal(
                Goal("op_talk", priority=0.9, metadata={"target_agent_id": alt_target})
            )
            goal.add_reasoning_step(f"Repair: social fallback to {alt_target}")
            return True
        return False

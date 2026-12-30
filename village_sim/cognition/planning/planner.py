from __future__ import annotations
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Optional
from village_sim.agents.models import Goal, GoalStatus, SURVIVAL_GOALS
from village_sim.cognition.goal_generation import SKILL_GOALS
from village_sim.cognition.rule_engine import ActionRuleEngine, RuleEvaluationResult
from village_sim.cognition.utility import ActionProposal, DecisionContext
from village_sim.simulation.coefficients import COEFFICIENTS

CO_HTN = COEFFICIENTS["htn"]

if TYPE_CHECKING:
    from village_sim.agents import AgentState
    from village_sim.world.models import WorldState
    from village_sim.cognition.causal import CausalEngine
    from village_sim.cognition.counterfactual import CounterfactualEngine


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
        concept_formation_engine=None,
        global_workspace=None,
    ):
        self.world = world
        self._experiment_engine = experiment_engine
        self._causal_engine = causal_engine
        self._counterfactual_engine = counterfactual_engine
        self._norms_engine = norms_engine
        self._emergent_norms_engine = emergent_norms_engine
        self._concept_formation_engine = concept_formation_engine
        self._global_workspace = global_workspace
        self.rule_engine = ActionRuleEngine()
        # Self-made goals waiting for their maker's next plan: agent -> name -> goal
        self._pending_intrinsic_goals: dict[
            str, dict[str, tuple[dict[str, Any], float]]
        ] = {}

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

        if agent.goal_stack:
            active = agent.goal_stack[min(1, len(agent.goal_stack) - 1)].name
            ego = 0.5
            if getattr(agent, "narrative_self", None) is not None:
                ego = agent.narrative_self.identity_traits.get("ego_strength", 0.5)

            neglected = self._neglected_need(agent, active)
            if neglected is not None:
                # Phase 49: a very proud agent finishes what it set out to do,
                # until its health suffers
                locked = agent.health > 0.4 and ego > 0.8
                if active in SURVIVAL_GOALS or not locked:
                    forced_goal_name = neglected
            elif context is not None and active not in SURVIVAL_GOALS:
                # High ego (0.9) nearly triples the required goal lifetime
                min_lifetime = getattr(context, "min_goal_lifetime", 0)
                if agent.goal_lifetime_ticks >= min_lifetime * (1.0 + ego * 2.0):
                    preferred = self._preferred_survival_replan(agent, context, active)
                    if preferred is not None:
                        forced_goal_name = preferred["goal_name"]
                        forced_goal_metadata = preferred["trace"]
            if forced_goal_name is not None:
                agent.goal_stack = []

        if not agent.goal_stack:
            agent.goal_lifetime_ticks = 0
            self._generate_high_level_goals(
                agent,
                agents,
                context,
                forced_goal_name=forced_goal_name,
                forced_goal_metadata=forced_goal_metadata,
            )

        # Pursue the chosen goal; when it is over, choose again from the needs of
        # now. Pastimes wait until every other one has had its turn.
        new_round = False
        while True:
            action = self._process_stack(agent, agents, context)
            if action is not None:
                return action
            served = agent.goal_stack[0].metadata.get("served", [])
            agent.goal_lifetime_ticks = 0
            self._generate_high_level_goals(agent, agents, context, served=served)
            if not agent.goal_stack[0].subgoals:
                if new_round:
                    agent.goal_stack = []
                    return None
                new_round = True
                self._generate_high_level_goals(agent, agents, context)

    @staticmethod
    def _neglected_need(agent: AgentState, active: str) -> str | None:
        """The most urgent critical need, unless the agent is already seeing to it."""
        needs = []
        if agent.hunger > CO_HTN.CRITICAL_HUNGER_THRESHOLD:
            needs.append((agent.hunger * agent.genetic_weights["hunger"], "get_food"))
        if agent.fatigue > CO_HTN.CRITICAL_FATIGUE_THRESHOLD:
            needs.append((agent.fatigue * agent.genetic_weights["fatigue"], "rest"))
        most_urgent = max(needs)[1] if needs else active
        return most_urgent if most_urgent != active else None

    def _generate_high_level_goals(
        self,
        agent: AgentState,
        agents: list[AgentState],
        context: DecisionContext | None = None,
        *,
        forced_goal_name: str | None = None,
        forced_goal_metadata: dict[str, Any] | None = None,
        served: list[str] | None = None,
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
            served=served,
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
        """Work down the stack to the next step; None once the chosen goal is over."""
        chosen = len(agent.goal_stack) > 1
        while True:
            current = agent.goal_stack[-1]
            if current is agent.goal_stack[0]:
                if chosen or not current.subgoals:
                    return None
                chosen = True
                current = max(current.subgoals, key=lambda g: g.priority)
                agent.goal_stack.append(current)

            if current.name.startswith("op_"):
                if not self._step_is_over(agent, current):
                    current.status = GoalStatus.ACTIVE
                    return self._decompose_goal(agent, current, context)
            elif current.status != GoalStatus.FAILED:
                if not current.subgoals:
                    self._decompose_goal(agent, current, context)
                unfinished = [g for g in current.subgoals if not g.is_finished()]
                if unfinished:
                    agent.goal_stack.append(max(unfinished, key=lambda g: g.priority))
                    continue
                current.status = (
                    GoalStatus.COMPLETED if current.subgoals else GoalStatus.FAILED
                )

            agent.goal_stack.pop()
            self._close_goal(agent, current)

    def _step_is_over(self, agent: AgentState, step: Goal) -> bool:
        """Settle a step that has been taken, or that needs no taking."""
        if step.status == GoalStatus.FAILED:
            return True
        if step.name == "op_move":
            target = step.metadata.get("target")
            over = target == self.world.location_key_at(agent.position)
        else:
            over = step.status == GoalStatus.ACTIVE  # every other step is one tick
        if over:
            step.status = GoalStatus.COMPLETED
        return over

    def _close_goal(self, agent: AgentState, goal: Goal) -> None:
        """Account for a finished goal; a failed one takes its parent with it."""
        self._update_performance(agent, goal)
        failed = goal.status == GoalStatus.FAILED
        if not failed:
            self._track_intrinsic_completion(agent, goal)
        parent = agent.goal_stack[-1]
        if parent is not agent.goal_stack[0]:
            if failed:
                parent.status = GoalStatus.FAILED
        elif failed or goal.name not in SURVIVAL_GOALS:
            parent.metadata.setdefault("served", []).append(goal.name)
        if parent is agent.goal_stack[0]:
            self._pending_intrinsic_goals.get(agent.agent_id, {}).pop(goal.name, None)

    @staticmethod
    def record_step(step: Goal, *, taken: bool, success: bool) -> None:
        """Tell the plan what became of the step it asked for."""
        if not taken:
            step.status = GoalStatus.PENDING
        elif not success:
            step.status = GoalStatus.FAILED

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
            "accumulate_wealth": self._decompose_accumulate_wealth,
            "seek_knowledge": self._decompose_seek_knowledge,
            "study": self._decompose_study,
            "compound_form_family": self._decompose_form_family,
            "experiment": self._decompose_experiment,
            "pray": self._decompose_pray,
        }
        skill = goal.metadata.get("skill", goal.name)
        decomposer = decomposers.get(SKILL_GOALS.get(skill, goal.name))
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
            if goal.name in {"op_talk", "op_trade"} and context is not None:
                self._find_partner(agent, goal, context)
            goal.add_reasoning_step(f"Executing primitive: {goal.name}")
            return {"action_type": goal.name[3:], "metadata": goal.metadata}

        return None

    def _find_partner(
        self, agent: AgentState, step: Goal, context: DecisionContext
    ) -> None:
        """Pick whom to talk or trade with once there, unless already decided."""
        if step.metadata.get("target_agent_id"):
            return
        nearby = context.nearby_agents
        if step.name == "op_trade":  # the planner only trades for food
            nearby = [a for a in nearby if a.inventory.get("food", 0) > 0]
        partner = self._best_nearby_social_target(
            agent, replace(context, nearby_agents=nearby)
        )
        if partner is not None:
            step.metadata = {**step.metadata, "target_agent_id": partner}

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

    def submit_intrinsic_goal(
        self, agent_id: str, goal_data: dict[str, Any], weight: float
    ) -> None:
        """Offer an agent's self-made goal to its own next plan."""
        self._pending_intrinsic_goals.setdefault(agent_id, {})[goal_data["name"]] = (
            goal_data,
            weight,
        )

    def _intrinsic_goals_of(
        self, agent_id: str
    ) -> list[tuple[dict[str, Any], float]]:
        """One agent's own goals; each stays on offer until it has been pursued."""
        return list(self._pending_intrinsic_goals.get(agent_id, {}).values())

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
        from village_sim.cognition.planning.decomposers.knowledge import (
            decompose_seek_knowledge as decompose_seek_knowledge_func,
        )

        return decompose_seek_knowledge_func(self, agent, goal, context)

    def _decompose_study(
        self,
        agent: AgentState,
        goal: Goal,
        context: DecisionContext | None = None,
    ) -> Optional[dict]:
        from village_sim.cognition.planning.decomposers.knowledge import (
            decompose_study as decompose_study_func,
        )

        return decompose_study_func(self, agent, goal, context)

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

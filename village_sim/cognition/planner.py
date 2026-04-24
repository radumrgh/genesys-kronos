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
        has_lifetime = hasattr(agent, "goal_lifetime_ticks")
        can_replan = not has_lifetime or agent.goal_lifetime_ticks >= min_life

        if agent.goal_stack:
            critical_hunger = agent.hunger > CO_HTN.CRITICAL_HUNGER_THRESHOLD
            critical_fatigue = agent.fatigue > CO_HTN.CRITICAL_FATIGUE_THRESHOLD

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
        """Creates the initial Goal Hierarchy based on agent needs."""
        root = Goal(name="survive", priority=1.0, status=GoalStatus.ACTIVE)
        weights = StrategyManager.apply_strategy_modifiers(
            agent, self._build_goal_weights(agent)
        )
        goal_metadata = (
            self._apply_contextual_goal_biases(agent, context, weights)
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
                goal_metadata[forced_goal_name] = self._merge_metadata(
                    goal_metadata.get(forced_goal_name),
                    forced_goal_metadata,
                )

        self._add_role_goals(root, agent)
        self._add_weighted_survival_goals(root, weights, goal_metadata)
        self._add_experiment_goal(root, agent, goal_metadata.get("experiment"))
        self._add_prayer_goal(root, agent, goal_metadata.get("pray"))
        self._add_reproduction_goal(root, agent, agents)
        self._add_social_and_explore_goals(root, agent, weights, goal_metadata)
        self._add_redstone_goal(root, agent)
        self._add_intrinsic_goals(root, agent)

        agent.goal_stack = [root]

    def _build_goal_weights(self, agent: AgentState) -> dict[str, float]:
        energy_depletion = 1.0 - agent.energy
        weights = {
            "get_food": self._survival_weight(
                agent.hunger,
                agent.genetic_weights["hunger"],
                CO_HTN.HUNGER_TRIGGER_THRESHOLD,
            ),
            "rest": max(
                self._survival_weight(
                    agent.fatigue,
                    agent.genetic_weights["fatigue"],
                    CO_HTN.FATIGUE_TRIGGER_THRESHOLD,
                ),
                self._survival_weight(
                    energy_depletion,
                    max(agent.genetic_weights["fatigue"], 0.8)
                    * self.LOW_ENERGY_REST_MULTIPLIER,
                    1.0 - self.LOW_ENERGY_TRIGGER_THRESHOLD,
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
        self._apply_ambition_weights(agent, weights)
        self._apply_despair_override(agent, weights)
        return weights

    @staticmethod
    def _survival_weight(value: float, weight: float, threshold: float) -> float:
        return value * weight if value > threshold else 0.0

    def _apply_ambition_weights(
        self, agent: AgentState, weights: dict[str, float]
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
            and agent.inventory.get("food", 0) >= self.FAMILY_FOOD_TARGET
            and agent.health > self.FAMILY_HEALTH_TARGET
        ):
            weights["raise_family"] = 2.0

    def _apply_despair_override(
        self, agent: AgentState, weights: dict[str, float]
    ) -> None:
        if agent.despair <= self.DESPAIR_OVERRIDE_THRESHOLD:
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

    def _add_role_goals(self, root: Goal, agent: AgentState) -> None:
        if agent.role == "elder":
            if self.world.hour_of_day == 10:
                root.add_subgoal(Goal(name="op_tax", priority=3.0))
            elif (
                self.world.hour_of_day == 12
                and self.world.public_funds.get("wood", 0) >= 20
            ):
                root.add_subgoal(
                    Goal(name="op_build", priority=4.0)
                )  # Building is high priority
            elif (
                self.world.hour_of_day == 14
                and self.world.public_funds.get("food", 0) > 10
            ):
                # Distribute welfare if we have enough funds
                root.add_subgoal(Goal(name="op_welfare", priority=3.5))

        if agent.role == "guard":
            root.add_subgoal(Goal(name="op_enforce", priority=1.5))

        if agent.role == "artisan" and agent.inventory.get("wood", 0) >= 5:
            root.add_subgoal(Goal(name="op_craft", priority=2.5))

    @staticmethod
    def _add_weighted_goal(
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

    def _add_weighted_survival_goals(
        self,
        root: Goal,
        weights: dict[str, float],
        goal_metadata: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        goal_metadata = goal_metadata or {}
        self._add_weighted_goal(
            root,
            "get_food",
            weights["get_food"],
            metadata=goal_metadata.get("get_food"),
        )
        self._add_weighted_goal(
            root,
            "rest",
            weights["rest"],
            metadata=goal_metadata.get("rest"),
        )
        self._add_weighted_goal(
            root,
            "accumulate_wealth",
            weights["accumulate_wealth"],
            threshold=0.2,
            metadata=goal_metadata.get("accumulate_wealth"),
        )
        self._add_weighted_goal(
            root,
            "seek_knowledge",
            weights["seek_knowledge"] * 1.5,
            threshold=0.2,
            metadata=goal_metadata.get("seek_knowledge"),
        )

    def _can_experiment(self, agent: AgentState) -> bool:
        exp_engine = getattr(self, "_experiment_engine", None)
        if exp_engine is None or not hasattr(exp_engine, "get_available_items"):
            return False
        return len(exp_engine.get_available_items(agent)) >= 2

    def _has_salient_signal_nearby(self, agent: AgentState) -> bool:
        stimuli = self.world.nearby_stimuli(
            agent.position, radius=self.SIGNAL_SUPPRESSION_RADIUS
        )
        return any(
            stimulus.intensity >= self.SIGNAL_SUPPRESSION_INTENSITY
            for stimulus in stimuli
        )

    def _add_experiment_goal(
        self,
        root: Goal,
        agent: AgentState,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if (
            self._has_salient_signal_nearby(agent)
            or agent.fear > self.THREAT_EXPERIMENT_FEAR_MAX
        ):
            return
        if (
            agent.curiosity > self.EXPERIMENT_MIN_CURIOSITY
            and agent.health > self.EXPERIMENT_MIN_HEALTH
            and self._can_experiment(agent)
        ):
            priority = min(
                self.EXPERIMENT_MAX_PRIORITY,
                agent.curiosity * self.EXPERIMENT_PRIORITY_MULTIPLIER,
            )
            root.add_subgoal(
                Goal(name="experiment", priority=priority, metadata=metadata or {})
            )

    def _add_prayer_goal(
        self,
        root: Goal,
        agent: AgentState,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if (
            self._has_salient_signal_nearby(agent)
            or agent.fear > self.THREAT_PRAYER_FEAR_MAX
        ):
            return
        if (
            agent.curiosity > self.PRAYER_MIN_CURIOSITY
            and agent.age > self.PRAYER_MIN_AGE
            and agent.health > self.PRAYER_MIN_HEALTH
            and agent.hunger < self.PRAYER_MAX_HUNGER
            and agent.fatigue < self.PRAYER_MAX_FATIGUE
        ):
            root.add_subgoal(Goal(name="pray", priority=0.5, metadata=metadata or {}))

    def _add_reproduction_goal(
        self, root: Goal, agent: AgentState, agents: list[AgentState]
    ) -> None:
        if (
            self._has_salient_signal_nearby(agent)
            or agent.fear > self.THREAT_REPRODUCTION_FEAR_MAX
            or agent.hunger >= CO_HTN.CRITICAL_HUNGER_THRESHOLD
            or agent.fatigue >= CO_HTN.CRITICAL_FATIGUE_THRESHOLD
            or agent.energy <= self.LOW_ENERGY_TRIGGER_THRESHOLD
        ):
            return

        alive_agents = [a for a in agents if a.is_alive]
        alive_now = len(alive_agents)

        # Baseline priority from population pressure (sigmoidal)
        base_priority = self._population_pressure_priority(alive_now)

        # Early exit if population is at or above ceiling
        if alive_now >= self.FAMILY_AGGRESSIVE_CEILING:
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
            ) ** self.FAMILY_SURVIVAL_PRIORITY_EXPONENT

            root.add_subgoal(Goal(name="compound_form_family", priority=final_priority))

    def _population_pressure_priority(self, alive_count: int) -> float:
        priority = self.POPULATION_PRIORITY_MAX / (
            1.0
            + math.exp(
                self.POPULATION_PRIORITY_STEEPNESS
                * (alive_count - self.POPULATION_PRIORITY_MIDPOINT)
            )
        )
        return max(0.0, min(self.POPULATION_PRIORITY_MAX, priority))

    def _best_social_target(self, agent: AgentState) -> str | None:
        best_social_target = None
        max_rep = -1.0
        for target_id, mental_model in agent.mental_models.items():
            reputation = mental_model.get(
                "public_reputation", self.SOCIAL_TARGET_DEFAULT_REPUTATION
            )
            if reputation > max_rep:
                max_rep = reputation
                best_social_target = target_id
        return best_social_target

    def _add_social_and_explore_goals(
        self,
        root: Goal,
        agent: AgentState,
        weights: dict[str, float],
        goal_metadata: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        goal_metadata = goal_metadata or {}
        if weights["socialize"] > 0.1:
            target_agent_id = self._best_social_target(agent)
            metadata = self._merge_metadata(
                goal_metadata.get("socialize"),
                {"target_agent_id": target_agent_id}
                if target_agent_id is not None
                else None,
            )
            self._add_weighted_goal(
                root,
                "socialize",
                weights["socialize"],
                threshold=0.1,
                metadata=metadata,
            )

        self._add_weighted_goal(
            root,
            "explore",
            weights["explore"],
            threshold=0.1,
            metadata=goal_metadata.get("explore"),
        )

    def _add_redstone_goal(self, root: Goal, agent: AgentState) -> None:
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

    def _add_intrinsic_goals(self, root: Goal, agent: AgentState) -> None:
        """Phase 31: Convert pending intrinsic goals into HTN Goal subgoals.

        Each intrinsic goal becomes a Goal node under the root 'survive' goal,
        with priority scaled by the intrinsic weight and agent curiosity.
        Subgoals from the intrinsic goal are recursively converted.
        """
        pending = self._flush_intrinsic_goals()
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

    @staticmethod
    def _goal_step(
        name: str,
        depth: int,
        reasoning: str,
        metadata: Optional[dict] = None,
    ) -> Goal:
        goal = Goal(name=name, metadata=metadata or {}, depth=depth)
        goal.add_reasoning_step(reasoning)
        return goal

    @staticmethod
    def _add_sibling_goals(parent: Goal, *children: Goal) -> None:
        for child in children:
            parent.add_subgoal(child)

    @staticmethod
    def _merge_metadata(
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

    def _step_metadata(
        self,
        goal: Goal,
        metadata: dict[str, Any] | None = None,
        *,
        carry_goal_trace: bool = False,
    ) -> dict[str, Any]:
        if carry_goal_trace:
            return self._merge_metadata(goal.metadata, metadata)
        return dict(metadata or {})

    def _route_trace(
        self,
        goal: Goal,
        route_trace: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        base_metadata = {
            key: value
            for key, value in goal.metadata.items()
            if key not in self.TRANSIENT_TRACE_KEYS
        }
        return self._merge_metadata(base_metadata, route_trace)

    def _belief_signal(
        self,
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

    def _location_support_modifier(
        self,
        agent: AgentState,
        context: DecisionContext,
        location_key: str,
        *,
        resource_sensitive: bool = False,
    ) -> float:
        modifier = (
            self._belief_signal(agent, context, location_key, "is", "safe")
            * self.SAFE_LOCATION_WEIGHT
        )
        modifier -= (
            self._belief_signal(agent, context, location_key, "is", "dangerous")
            * self.DANGER_LOCATION_WEIGHT
        )
        if resource_sensitive:
            modifier += (
                self._belief_signal(agent, context, location_key, "has", "abundance")
                * self.ABUNDANCE_LOCATION_WEIGHT
            )
            modifier -= (
                self._belief_signal(agent, context, location_key, "has", "scarcity")
                * self.SCARCITY_LOCATION_WEIGHT
            )
        return modifier

    def _target_support_modifier(
        self,
        agent: AgentState,
        context: DecisionContext,
        target_agent_id: str,
    ) -> float:
        modifier = (
            self._belief_signal(agent, context, target_agent_id, "is", "trustworthy")
            * self.TRUSTWORTHY_TARGET_WEIGHT
        )
        modifier -= (
            self._belief_signal(agent, context, target_agent_id, "is", "untrustworthy")
            * self.UNTRUSTWORTHY_TARGET_WEIGHT
        )
        modifier += (agent.trust_of(target_agent_id) - 0.5) * self.SOCIAL_TRUST_WEIGHT
        return modifier

    def _support_trace(
        self,
        description: str,
        evaluation: RuleEvaluationResult,
        belief_modifier: float,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        trace: dict[str, Any] = {}
        if evaluation.total_modifier > 0.0:
            trace["planner_rule_modifier"] = round(
                evaluation.total_modifier * self.TRACE_RULE_SCALE, 4
            )
            if evaluation.applied_rules:
                trace["planner_applied_rules"] = list(evaluation.applied_rules)
            if evaluation.applied_rule_ids:
                trace["planner_applied_rule_ids"] = list(evaluation.applied_rule_ids)
        if belief_modifier > 0.04:
            trace["planner_belief_modifier"] = round(
                belief_modifier * self.TRACE_BELIEF_SCALE, 4
            )
        if description:
            trace["planner_context_reasons"] = [description]
        return self._merge_metadata(trace, extra)

    def _causal_bias(self, agent: AgentState, action_type: str) -> float:
        """Returns a score modifier based on causal history (Phase 1/32).

        Phase 32: Uses interventional effect estimates when available.
        Falls back to observational correlations if interventional data
        is insufficient.
        """
        if self._causal_engine is None:
            return 0.0

        # Phase 32: sync neural DAG periodically
        self._sync_neural_dag(agent)

        bias = 0.0

        # Try interventional estimates first for success/failure
        for effect_template in [
            "success",
            "failure",
            f"success_{action_type}",
            f"failure_{action_type}",
        ]:
            interv_strength = self._causal_engine.infer_interventional_effect(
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
                obs_links = self._causal_engine.infer_probable_effect(action_type)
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
        """Returns a bias based on learned counterfactuals (Phase 2)."""
        if self._counterfactual_engine is None:
            return 0.0
        return self._counterfactual_engine.get_bias_for_action(agent, action_type)

    def _norm_compliance_bias(
        self, agent: AgentState, proposal: ActionProposal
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
        if self._emergent_norms_engine is not None:
            for norm in self._emergent_norms_engine.get_active_norms():
                # Simple keyword match between norm rule and action type
                if proposal.action_type in norm.rule:
                    bias += 0.08 * norm.strength

        # Legacy norms engine compliance
        if self._norms_engine is not None and proposal.applied_rules:
            bias += self._norms_engine.get_norm_compliance_bonus(
                agent.agent_id, proposal.applied_rules
            )

        return round(bias, 4)

    def _concept_modulation(self, agent: AgentState, proposal: ActionProposal) -> float:
        """Phase 38: Apply concept-driven bias to action evaluation.

        If active concepts match the proposed action, boost or penalise
        based on concept confidence and prototype.
        """
        if self._concept_formation_engine is None:
            return 0.0
        if not self._concept_formation_engine.hierarchy.concepts:
            return 0.0

        bias = 0.0
        # Simple heuristic: match action type against concept prototype
        for name, concept in self._concept_formation_engine.hierarchy.concepts.items():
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
        evaluation = self.rule_engine.evaluate(agent, context, proposal)
        belief_modifier = 0.0

        if proposal.target_location is not None:
            belief_modifier += self._location_support_modifier(
                agent,
                context,
                proposal.target_location,
                resource_sensitive=resource_sensitive,
            )
        if social_target and proposal.target_agent_id is not None:
            belief_modifier += self._target_support_modifier(
                agent,
                context,
                proposal.target_agent_id,
            )

        causal_modifier = self._causal_bias(agent, proposal.action_type)
        cf_modifier = self._counterfactual_bias(agent, proposal.action_type)
        norm_modifier = self._norm_compliance_bias(agent, proposal)
        concept_modifier = self._concept_modulation(agent, proposal)
        total = (
            evaluation.total_modifier
            + belief_modifier
            + situational_bonus
            + causal_modifier
            + cf_modifier
            + norm_modifier
            + concept_modifier
        )

        trace = self._support_trace(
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

    def _strongest_signal(self, context: DecisionContext):
        if not context.nearby_stimuli:
            return None
        return max(context.nearby_stimuli, key=lambda stimulus: stimulus.intensity)

    def _best_nearby_social_target(
        self,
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

    def _best_goal_support(
        self,
        agent: AgentState,
        context: DecisionContext,
        goal_name: str,
    ) -> dict[str, Any] | None:
        candidates = self._goal_support_candidates(agent, context, goal_name)
        if not candidates:
            return None
        return max(candidates, key=lambda candidate: candidate["score"])

    def _preferred_survival_replan(
        self,
        agent: AgentState,
        context: DecisionContext,
        active_high_goal: str,
    ) -> dict[str, Any] | None:
        current_best = self._best_goal_support(agent, context, active_high_goal)
        current_score = current_best["score"] if current_best is not None else 0.0
        contenders: list[dict[str, Any]] = []

        best_food = self._best_goal_support(agent, context, "get_food")
        if (
            best_food is not None
            and best_food["score"] >= self.SOFT_SURVIVAL_REPLAN_MIN_SCORE
        ):
            food_trace = best_food.get("trace", {})
            food_is_structurally_supported = bool(
                food_trace.get("planner_applied_rules")
                or food_trace.get("planner_belief_modifier", 0.0) > 0.0
            )
            if food_is_structurally_supported and (
                agent.hunger > CO_HTN.HUNGER_TRIGGER_THRESHOLD
                or self._should_proactively_replenish_food(agent, context)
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
            or agent.energy < self.LOW_ENERGY_TRIGGER_THRESHOLD
        ):
            best_rest = self._best_goal_support(agent, context, "rest")
            if (
                best_rest is not None
                and best_rest["score"] >= self.SOFT_SURVIVAL_REPLAN_MIN_SCORE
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
        if preferred["score"] <= current_score + self.SOFT_SURVIVAL_REPLAN_MARGIN:
            return None
        return preferred

    def _should_proactively_replenish_food(
        self,
        agent: AgentState,
        context: DecisionContext,
    ) -> bool:
        if agent.inventory.get("food", 0) > self.PROACTIVE_FOOD_BUFFER:
            return False
        best_food = self._best_goal_support(agent, context, "get_food")
        if best_food is None:
            return False
        trace = best_food.get("trace", {})
        return bool(
            best_food["score"] >= self.SOFT_SURVIVAL_REPLAN_MIN_SCORE
            and (
                trace.get("planner_applied_rules")
                or trace.get("planner_belief_modifier", 0.0) > 0.0
            )
        )

    def _should_replenish_before_eating(
        self,
        agent: AgentState,
        route: dict[str, Any],
    ) -> bool:
        if agent.hunger >= CO_HTN.CRITICAL_HUNGER_THRESHOLD:
            return False
        if agent.inventory.get("food", 0) > self.PROACTIVE_FOOD_BUFFER:
            return False
        if route.get("branch") not in {"gather_here", "gather_route"}:
            return False
        return float(route.get("score", 0.0)) >= self.SOFT_SURVIVAL_REPLAN_MIN_SCORE

    def _goal_support_candidates(
        self,
        agent: AgentState,
        context: DecisionContext,
        goal_name: str,
    ) -> list[dict[str, Any]]:
        candidates: list[dict[str, Any]] = []
        current_location = context.current_location
        strongest_signal = self._strongest_signal(context)
        nearby_target_id = self._best_nearby_social_target(agent, context)

        if goal_name == "get_food":
            candidates.append(
                self._evaluate_support(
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
                self._evaluate_support(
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
                    self._evaluate_support(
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
                self._evaluate_support(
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
                self._evaluate_support(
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
                current_kind = self.world.locations[current_location].kind.value
                if current_kind in {"house", "tavern"}:
                    candidates.append(
                        self._evaluate_support(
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
                    self._evaluate_support(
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
                self._evaluate_support(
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
                self._evaluate_support(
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
                        self._evaluate_support(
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
                        self._evaluate_support(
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
                self._evaluate_support(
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
                    self._evaluate_support(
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
                    self._evaluate_support(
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
                    self._evaluate_support(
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
                self._evaluate_support(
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

    def _apply_contextual_goal_biases(
        self,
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
            candidates = self._goal_support_candidates(agent, context, goal_name)
            if not candidates:
                continue
            best = max(candidates, key=lambda candidate: candidate["score"])
            adjustment = best["score"] * self.GOAL_CONTEXT_WEIGHT
            weights[goal_name] = max(
                0.0,
                weights[goal_name] + adjustment,
            )
            if best["score"] > 0.04:
                goal_metadata[goal_name] = best["trace"]
        return goal_metadata

    def _choose_food_route(
        self,
        agent: AgentState,
        context: DecisionContext,
    ) -> dict[str, Any]:
        current_location = context.current_location
        options: list[dict[str, Any]] = []

        if current_location == "field":
            gather_here = self._evaluate_support(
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
            eat_here = self._evaluate_support(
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
            gather_route = self._evaluate_support(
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
            trade_route = self._evaluate_support(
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

    def _choose_rest_route(
        self,
        agent: AgentState,
        context: DecisionContext,
    ) -> dict[str, Any]:
        current_location = context.current_location
        options: list[dict[str, Any]] = []

        if current_location is not None:
            current_kind = self.world.locations[current_location].kind.value
            if current_kind in {"house", "tavern"}:
                rest_here = self._evaluate_support(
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

        go_home = self._evaluate_support(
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

        tavern_fallback = self._evaluate_support(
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

    def _choose_social_route(
        self,
        agent: AgentState,
        goal: Goal,
        context: DecisionContext,
    ) -> dict[str, Any]:
        options: list[dict[str, Any]] = []
        target_agent_id = goal.metadata.get(
            "target_agent_id"
        ) or self._best_nearby_social_target(agent, context)

        if target_agent_id is not None and any(
            other.agent_id == target_agent_id for other in context.nearby_agents
        ):
            talk_here = self._evaluate_support(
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

        move_tavern = self._evaluate_support(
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

        move_well = self._evaluate_support(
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
            if direct["score"] >= best["score"] - self.SOCIAL_TALK_MARGIN:
                return direct
        return best

    def _choose_wealth_route(
        self,
        agent: AgentState,
        context: DecisionContext,
    ) -> dict[str, Any]:
        options = [
            {
                "branch": "resource_route",
                "target_location": "field",
                **self._evaluate_support(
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
                **self._evaluate_support(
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

    def _choose_knowledge_route(
        self,
        agent: AgentState,
        context: DecisionContext,
    ) -> dict[str, Any]:
        options: list[dict[str, Any]] = []
        current_location = context.current_location

        if agent.artifacts:
            read_here = self._evaluate_support(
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
            write_here = self._evaluate_support(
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

        move_tavern = self._evaluate_support(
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

    def _choose_explore_route(
        self,
        agent: AgentState,
        context: DecisionContext,
    ) -> dict[str, Any]:
        current_location = context.current_location
        strongest_signal = self._strongest_signal(context)
        options: list[dict[str, Any]] = []

        if strongest_signal is not None:
            if strongest_signal.location_key == current_location:
                investigate_here = self._evaluate_support(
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
                move_signal = self._evaluate_support(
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

        forest_route = self._evaluate_support(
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

    def _decompose_get_food(
        self,
        agent: AgentState,
        goal: Goal,
        context: DecisionContext | None = None,
    ) -> Optional[dict]:
        route: dict[str, Any] | None = None
        if context is not None:
            route = self._choose_food_route(agent, context)

        if agent.inventory.get("food", 0) > 0 and (
            route is None or not self._should_replenish_before_eating(agent, route)
        ):
            goal.add_subgoal(
                self._goal_step(
                    "op_eat",
                    goal.depth + 1,
                    f"Have food -> eat directly (depth {goal.depth})",
                    metadata=self._step_metadata(
                        goal,
                        {"reason": "inventory exists"},
                        carry_goal_trace=True,
                    ),
                )
            )
            return None

        if context is not None and route is not None:
            route_trace = self._route_trace(goal, route.get("trace"))
            goal.metadata = route_trace
            first_step_metadata = self._step_metadata(
                Goal(name=goal.name, metadata=route_trace),
                {"target": route.get("target_location")},
                carry_goal_trace=True,
            )
            if route["branch"] == "eat_now":
                goal.add_subgoal(
                    self._goal_step(
                        "op_eat",
                        goal.depth + 1,
                        "Food is available here -> eat now",
                        metadata=self._step_metadata(
                            Goal(name=goal.name, metadata=route_trace),
                            {"reason": "food already available"},
                            carry_goal_trace=True,
                        ),
                    )
                )
                return None
            if route["branch"] == "gather_here":
                self._add_sibling_goals(
                    goal,
                    self._goal_step(
                        "op_gather",
                        goal.depth + 1,
                        "Hop 1: Gather food in place",
                        metadata=self._step_metadata(
                            Goal(name=goal.name, metadata=route_trace),
                            {"type": "food", "reason": "food source is already here"},
                            carry_goal_trace=True,
                        ),
                    ),
                    self._goal_step(
                        "op_eat",
                        goal.depth + 1,
                        "Hop 2: Eat gathered food",
                        metadata=self._step_metadata(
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
                    field_loc = self.world.nearest_location(
                        LocationType.FIELD, agent.position
                    )
                    self._add_sibling_goals(
                        goal,
                        self._goal_step(
                            "op_move",
                            goal.depth + 1,
                            "Starving! Move to field",
                            metadata={"target": field_loc.key},
                        ),
                        self._goal_step(
                            "op_gather",
                            goal.depth + 1,
                            "Gather food directly",
                            metadata={"type": "food"},
                        ),
                    )
                    return None

                self._add_sibling_goals(
                    goal,
                    self._goal_step(
                        "op_move",
                        goal.depth + 1,
                        "Hop 1: Move to tavern",
                        metadata=self._merge_metadata(
                            first_step_metadata,
                            {"target": "tavern", "reason": "seeking trade partner"},
                        ),
                    ),
                    self._goal_step(
                        "op_trade",
                        goal.depth + 1,
                        "Hop 2: Trade wood -> food",
                        metadata=self._step_metadata(
                            Goal(name=goal.name, metadata=route_trace),
                            {"reason": "barter for food"},
                            carry_goal_trace=True,
                        ),
                    ),
                    self._goal_step(
                        "op_eat",
                        goal.depth + 1,
                        "Hop 3: Eat food",
                        metadata=self._step_metadata(
                            Goal(name=goal.name, metadata=route_trace),
                            {"reason": "traded for food"},
                            carry_goal_trace=True,
                        ),
                    ),
                )
                return None
            self._add_sibling_goals(
                goal,
                self._goal_step(
                    "op_move",
                    goal.depth + 1,
                    "Hop 1: Move to field",
                    metadata=self._merge_metadata(
                        first_step_metadata,
                        {"target": "field"},
                    ),
                ),
                self._goal_step(
                    "op_gather",
                    goal.depth + 1,
                    "Hop 2: Gather food",
                    metadata=self._step_metadata(
                        Goal(name=goal.name, metadata=route_trace),
                        {"type": "food"},
                        carry_goal_trace=True,
                    ),
                ),
                self._goal_step(
                    "op_eat",
                    goal.depth + 1,
                    "Hop 3: Eat food",
                    metadata=self._step_metadata(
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
            self._add_sibling_goals(
                goal,
                self._goal_step(
                    "op_move",
                    goal.depth + 1,
                    "Hop 1: Move to tavern",
                    metadata={"target": "tavern", "reason": "seeking trade partner"},
                ),
                self._goal_step(
                    "op_trade",
                    goal.depth + 1,
                    "Hop 2: Trade wood -> food",
                    metadata={"reason": "barter for food"},
                ),
                self._goal_step(
                    "op_eat",
                    goal.depth + 1,
                    "Hop 3: Eat food",
                    metadata={"reason": "traded for food"},
                ),
            )
            return None

        field_loc = self.world.nearest_location(LocationType.FIELD, agent.position)
        self._add_sibling_goals(
            goal,
            self._goal_step(
                "op_move",
                goal.depth + 1,
                f"Hop 1: Move to {field_loc.key}",
                metadata={"target": field_loc.key},
            ),
            self._goal_step(
                "op_gather",
                goal.depth + 1,
                "Hop 2: Gather food",
                metadata={"type": "food"},
            ),
            self._goal_step(
                "op_eat",
                goal.depth + 1,
                "Hop 3: Eat food",
                metadata={"reason": "gathered food"},
            ),
        )
        return None

    def _decompose_socialize(
        self,
        agent: AgentState,
        goal: Goal,
        context: DecisionContext | None = None,
    ) -> Optional[dict]:
        if context is not None:
            route = self._choose_social_route(agent, goal, context)
            route_trace = self._route_trace(goal, route.get("trace"))
            goal.metadata = route_trace
            if route["branch"] == "talk_here":
                goal.add_subgoal(
                    self._goal_step(
                        "op_talk",
                        goal.depth + 1,
                        "Talk with the best nearby target",
                        metadata=self._step_metadata(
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

            self._add_sibling_goals(
                goal,
                self._goal_step(
                    "op_move",
                    goal.depth + 1,
                    f"Hop 1: Move to {route['target_location']}",
                    metadata=self._step_metadata(
                        Goal(name=goal.name, metadata=route_trace),
                        {"target": route["target_location"]},
                        carry_goal_trace=True,
                    ),
                ),
                self._goal_step(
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

        self._add_sibling_goals(
            goal,
            self._goal_step(
                "op_move",
                goal.depth + 1,
                "Hop 1: Move to well",
                metadata={"target": "well"},
            ),
            self._goal_step(
                "op_talk",
                goal.depth + 1,
                "Hop 2: Talk with others",
                metadata={"reason": "socializing"},
            ),
        )
        return None

    def _decompose_rest(
        self,
        agent: AgentState,
        goal: Goal,
        context: DecisionContext | None = None,
    ) -> Optional[dict]:
        if context is not None:
            route = self._choose_rest_route(agent, context)
            route_trace = self._route_trace(goal, route.get("trace"))
            goal.metadata = route_trace
            if route["branch"] == "rest_here":
                goal.add_subgoal(
                    self._goal_step(
                        "op_rest",
                        goal.depth + 1,
                        "Rest in the current shelter",
                        metadata=self._step_metadata(
                            Goal(name=goal.name, metadata=route_trace),
                            {"reason": "current shelter is suitable"},
                            carry_goal_trace=True,
                        ),
                    )
                )
                return None

            self._add_sibling_goals(
                goal,
                self._goal_step(
                    "op_move",
                    goal.depth + 1,
                    f"Hop 1: Move to {route['target_location']}",
                    metadata=self._step_metadata(
                        Goal(name=goal.name, metadata=route_trace),
                        {"target": route["target_location"]},
                        carry_goal_trace=True,
                    ),
                ),
                self._goal_step("op_rest", goal.depth + 1, "Hop 2: Rest"),
            )
            return None

        self._add_sibling_goals(
            goal,
            self._goal_step(
                "op_move",
                goal.depth + 1,
                "Hop 1: Move home",
                metadata={"target": agent.home_key},
            ),
            self._goal_step("op_rest", goal.depth + 1, "Hop 2: Rest"),
        )
        return None

    def _decompose_explore(
        self,
        agent: AgentState,
        goal: Goal,
        context: DecisionContext | None = None,
    ) -> Optional[dict]:
        if context is None:
            goal.add_subgoal(
                self._goal_step(
                    "op_move",
                    goal.depth + 1,
                    "Move toward the forest",
                    metadata={"target": "forest"},
                )
            )
            return None

        route = self._choose_explore_route(agent, context)
        route_trace = self._route_trace(goal, route.get("trace"))
        goal.metadata = route_trace
        if route["branch"] == "investigate_here":
            goal.add_subgoal(
                self._goal_step(
                    "op_investigate",
                    goal.depth + 1,
                    "Investigate the strongest local signal",
                    metadata=self._step_metadata(
                        Goal(name=goal.name, metadata=route_trace),
                        {"reason": "following a local anomaly"},
                        carry_goal_trace=True,
                    ),
                )
            )
            return None

        move_step = self._goal_step(
            "op_move",
            goal.depth + 1,
            f"Move toward {route['target_location']}",
            metadata=self._step_metadata(
                Goal(name=goal.name, metadata=route_trace),
                {"target": route["target_location"]},
                carry_goal_trace=True,
            ),
        )
        goal.add_subgoal(move_step)
        if route["branch"] == "move_then_investigate":
            goal.add_subgoal(
                self._goal_step(
                    "op_investigate",
                    goal.depth + 1,
                    "Investigate after reaching the signal",
                    metadata={"reason": "verifying the signal"},
                )
            )
        return None

    def _decompose_mischief(self, _agent: AgentState, goal: Goal) -> Optional[dict]:
        target_id = goal.metadata.get("target_agent_id")
        move = self._goal_step(
            "op_move",
            goal.depth + 1,
            "Hop 1: Approach target",
            metadata={"target_agent_id": target_id, "reason": "spreading rumors"},
        )
        talk = self._goal_step(
            "op_talk",
            goal.depth + 2,
            "Hop 2: Deceive",
            metadata={"target_agent_id": target_id, "reason": "casual conversation"},
        )
        goal.add_subgoal(move)
        move.add_subgoal(talk)
        return None

    def _decompose_accumulate_wealth(
        self,
        agent: AgentState,
        goal: Goal,
        context: DecisionContext | None = None,
    ) -> Optional[dict]:
        if context is not None:
            route = self._choose_wealth_route(agent, context)
            route_trace = self._route_trace(goal, route.get("trace"))
            goal.metadata = route_trace
            move = self._goal_step(
                "op_move",
                goal.depth + 1,
                "Hop 1: Move to resource",
                metadata=self._step_metadata(
                    Goal(name=goal.name, metadata=route_trace),
                    {"target": route["target_location"]},
                    carry_goal_trace=True,
                ),
            )
            gather_type = "food" if route["target_location"] == "field" else "wood"
            gather = self._goal_step(
                "op_gather",
                goal.depth + 2,
                "Hop 2: Gather",
                metadata={"type": gather_type},
            )
            goal.add_subgoal(move)
            move.add_subgoal(gather)
            return None

        role = get_role_profile(agent.role)
        pref_res = (
            "food"
            if role.productivity_multipliers.get("food", 1.0)
            > role.productivity_multipliers.get("wood", 1.0)
            else "wood"
        )
        target_kind = LocationType.FIELD if pref_res == "food" else LocationType.FOREST
        loc = self.world.nearest_location(target_kind, agent.position)
        move = self._goal_step(
            "op_move",
            goal.depth + 1,
            "Hop 1: Move to resource",
            metadata={"target": loc.key},
        )
        gather = self._goal_step(
            "op_gather",
            goal.depth + 2,
            "Hop 2: Gather",
            metadata={"type": pref_res},
        )
        goal.add_subgoal(move)
        move.add_subgoal(gather)

    def _decompose_seek_knowledge(
        self,
        agent: AgentState,
        goal: Goal,
        context: DecisionContext | None = None,
    ) -> Optional[dict]:
        # Level 10: Centralized Knowledge
        # 1. If at Archive and it has books, read them
        is_at_archive = self.world.location_key_at(agent.position) == "archive"
        if is_at_archive and self.world.shared_manuscripts:
            goal.add_subgoal(
                self._goal_step(
                    "op_read", goal.depth + 1, "Reading from Public Archive"
                )
            )
            return None

        # 2. If at Archive and we have our own books, DONATE them
        if is_at_archive and agent.artifacts:
            goal.add_subgoal(
                self._goal_step("op_write", goal.depth + 1, "Donating work to Archive")
            )
            return None

        # 3. If we have own books, read them anywhere
        if agent.artifacts:
            goal.add_subgoal(
                self._goal_step(
                    "op_read", goal.depth + 1, "Studying personal collection"
                )
            )
            return None

        # 4. If we are smart but have no books, move to Archive
        if not is_at_archive:
            goal.add_subgoal(
                self._goal_step(
                    "op_move",
                    goal.depth + 1,
                    "Heading to the Great Archive",
                    metadata={"target": "archive"},
                )
            )
            return None

        # Fallback: Talk
        goal.add_subgoal(
            self._goal_step("op_talk", goal.depth + 1, "Seeking wisdom from others")
        )
        return None

    def _decompose_form_family(
        self,
        agent: AgentState,
        goal: Goal,
        _context: DecisionContext | None = None,
    ) -> Optional[dict]:
        self._add_sibling_goals(
            goal,
            self._goal_step(
                "op_move",
                goal.depth + 1,
                "Hop 1: Go home",
                metadata={"target": agent.home_key},
            ),
            self._goal_step(
                "op_reproduce",
                goal.depth + 1,
                "Hop 2: Reproduce",
                metadata={"reason": "conscious decision to start family"},
            ),
        )
        return None

    def _decompose_experiment(
        self,
        agent: AgentState,
        goal: Goal,
        _context: DecisionContext | None = None,
    ) -> Optional[dict]:
        exp_engine = getattr(self, "_experiment_engine", None)
        suggestion = (
            exp_engine.suggest_combination(agent)
            if exp_engine is not None and hasattr(exp_engine, "suggest_combination")
            else None
        )
        if suggestion:
            goal.add_subgoal(
                self._goal_step(
                    "op_experiment",
                    goal.depth + 1,
                    f"Hop 1: Experiment with {suggestion[0]}+{suggestion[1]}",
                    metadata={
                        "item1": suggestion[0],
                        "item2": suggestion[1],
                        "reason": "testing hypothesis",
                    },
                )
            )
            return None

        goal.add_subgoal(
            self._goal_step(
                "op_gather",
                goal.depth + 1,
                "Hop 1: Gather materials first",
                metadata={
                    "type": "materials",
                    "reason": "collecting experiment materials",
                },
            )
        )
        return None

    def _decompose_pray(
        self,
        _agent: AgentState,
        goal: Goal,
        _context: DecisionContext | None = None,
    ) -> Optional[dict]:
        goal.add_subgoal(
            self._goal_step(
                "op_pray",
                goal.depth + 1,
                "Praying to the unknown force",
                metadata={"reason": "communicating with Creator"},
            )
        )
        return None

    def _decompose_welfare(
        self,
        agent: AgentState,
        goal: Goal,
        _context: DecisionContext | None = None,
    ) -> Optional[dict]:
        """Elder distributes resources to the needy."""
        # Note: In a more complex version, this could involve moving to where the needy are.
        # For Level 9, we'll just execute it (ActionHandler handles the radius check).
        goal.add_subgoal(
            self._goal_step(
                "op_welfare",
                goal.depth + 1,
                "Distributing public resources to the needy",
                metadata={"reason": "stabilizing the community"},
            )
        )
        return None

    def _decompose_craft(
        self,
        agent: AgentState,
        goal: Goal,
        _context: DecisionContext | None = None,
    ) -> Optional[dict]:
        """Artisan crafts a tool."""
        goal.add_subgoal(
            self._goal_step(
                "op_craft",
                goal.depth + 1,
                "Crafting a specialized tool",
                metadata={"reason": "improving efficiency"},
            )
        )
        return None

    def _decompose_build(
        self,
        agent: AgentState,
        goal: Goal,
        _context: DecisionContext | None = None,
    ) -> Optional[dict]:
        """Elder orders a new building."""
        goal.add_subgoal(
            self._goal_step(
                "op_build",
                goal.depth + 1,
                "Ordering construction project",
                metadata={"reason": "village expansion"},
            )
        )
        return None

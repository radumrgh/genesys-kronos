from __future__ import annotations
import math
from typing import TYPE_CHECKING, Optional
from village_sim.agents.models import Goal, GoalStatus
from village_sim.agents.roles import get_role_profile
from village_sim.world.models import LocationType
from village_sim.cognition.tom import TheoryOfMind
from village_sim.cognition.strategy import StrategyManager
from village_sim.simulation.coefficients import COEFFICIENTS

CO_HTN = COEFFICIENTS["htn"]

if TYPE_CHECKING:
    from village_sim.agents import AgentState
    from village_sim.world.models import WorldState


class HTNPlanner:
    """Hierarchical Task Network Planner.

    Translates high-level goals into primitive actions.
    Supports multi-hop reasoning chains for Proto-AGI.
    """

    MAX_PLANNING_DEPTH = 3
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

    def __init__(self, world: WorldState, experiment_engine=None):
        self.world = world
        self._experiment_engine = experiment_engine

    def get_next_action(
        self, agent: AgentState, agents: list[AgentState]
    ) -> Optional[dict]:
        """Returns the next primitive action for the agent based on their goal stack."""
        agent.planning_chain = []

        if len(agent.goal_stack) > 1:
            critical_hunger = agent.hunger > CO_HTN.CRITICAL_HUNGER_THRESHOLD
            critical_fatigue = agent.fatigue > CO_HTN.CRITICAL_FATIGUE_THRESHOLD

            active_high_goal = agent.goal_stack[1].name

            is_survival_goal = active_high_goal in {"get_food", "rest"}
            if (critical_hunger or critical_fatigue) and not is_survival_goal:
                agent.goal_stack = []

        if not agent.goal_stack:
            self._generate_high_level_goals(agent, agents)
            if not agent.goal_stack:
                return None

        result = self._process_stack(agent, agents)
        if result is None:
            agent.goal_stack = []
            self._generate_high_level_goals(agent, agents)
            if agent.goal_stack:
                return self._process_stack(agent, agents)
            return None

        return result

    def _generate_high_level_goals(self, agent: AgentState, agents: list[AgentState]):
        """Creates the initial Goal Hierarchy based on agent needs."""
        root = Goal(name="survive", priority=1.0, status=GoalStatus.ACTIVE)
        weights = StrategyManager.apply_strategy_modifiers(
            agent, self._build_goal_weights(agent)
        )

        self._add_role_goals(root, agent)
        self._add_weighted_survival_goals(root, weights)
        self._add_experiment_goal(root, agent)
        self._add_prayer_goal(root, agent)
        self._add_reproduction_goal(root, agent, agents)
        self._add_social_and_explore_goals(root, agent, weights)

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
        if agent.role == "elder" and self.world.hour_of_day == 10:
            root.add_subgoal(Goal(name="op_tax", priority=3.0))
        if agent.role == "guard":
            root.add_subgoal(Goal(name="op_enforce", priority=1.5))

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
        self, root: Goal, weights: dict[str, float]
    ) -> None:
        self._add_weighted_goal(root, "get_food", weights["get_food"])
        self._add_weighted_goal(root, "rest", weights["rest"])
        self._add_weighted_goal(
            root,
            "accumulate_wealth",
            weights["accumulate_wealth"],
            threshold=0.2,
        )
        self._add_weighted_goal(
            root,
            "seek_knowledge",
            weights["seek_knowledge"] * 1.5,
            threshold=0.2,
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

    def _add_experiment_goal(self, root: Goal, agent: AgentState) -> None:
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
            root.add_subgoal(Goal(name="experiment", priority=priority))

    def _add_prayer_goal(self, root: Goal, agent: AgentState) -> None:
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
            root.add_subgoal(Goal(name="pray", priority=0.5))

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
        condition_scale = max(0.0, min(1.0, (alive_now - 3) / 12.0)) # 0.0 at pop 3, 1.0 at pop 15

        health_needed = 0.1 + (condition_scale * 0.35) # 0.1 to 0.45
        age_min = 20 + (condition_scale * 15)           # 20 to 35
        food_needed = 0 + int(condition_scale * 3)      # 0 to 3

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
            final_priority *= (1.0 - survival_pressure) ** self.FAMILY_SURVIVAL_PRIORITY_EXPONENT

            root.add_subgoal(
                Goal(name="compound_form_family", priority=final_priority)
            )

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
        self, root: Goal, agent: AgentState, weights: dict[str, float]
    ) -> None:
        if weights["socialize"] > 0.1:
            target_agent_id = self._best_social_target(agent)
            metadata = (
                {"target_agent_id": target_agent_id}
                if target_agent_id is not None
                else None
            )
            self._add_weighted_goal(
                root,
                "socialize",
                weights["socialize"],
                threshold=0.1,
                metadata=metadata,
            )

        self._add_weighted_goal(root, "explore", weights["explore"], threshold=0.1)

    def _process_stack(
        self, agent: AgentState, agents: list[AgentState]
    ) -> Optional[dict]:
        """Iteratively decomposes goals until a primitive operator is found."""
        while agent.goal_stack:
            current = agent.goal_stack[-1]

            # If current goal is an operator, check for completion
            if current.name.startswith("op_"):
                # If it's the first time we see this operator, return it
                if current.status == GoalStatus.PENDING:
                    current.status = GoalStatus.ACTIVE
                    return self._decompose_goal(agent, current)

                # If it was already active, check if it's done
                if self._check_operator_completion(agent, current, agents):
                    current.status = GoalStatus.COMPLETED
                    self._update_performance(agent, current)
                    agent.goal_stack.pop()
                    continue
                else:
                    # Still working on it (e.g. op_move)
                    return self._decompose_goal(agent, current)

            # If current goal is a leaf, try to decompose it
            if not current.subgoals:
                operator = self._decompose_goal(agent, current)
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

    def _decompose_goal(self, agent: AgentState, goal: Goal) -> Optional[dict]:
        """HTN Methods: Logic for decomposing goals into tasks or primitive actions."""
        decomposers = {
            "get_food": self._decompose_get_food,
            "socialize": self._decompose_socialize,
            "rest": self._decompose_rest,
            "mischief": self._decompose_mischief,
            "accumulate_wealth": self._decompose_accumulate_wealth,
            "seek_knowledge": self._decompose_seek_knowledge,
            "compound_form_family": self._decompose_form_family,
            "experiment": self._decompose_experiment,
            "pray": self._decompose_pray,
        }
        decomposer = decomposers.get(goal.name)
        if decomposer is not None:
            return decomposer(agent, goal)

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

    def _decompose_get_food(self, agent: AgentState, goal: Goal) -> Optional[dict]:
        if agent.inventory.get("food", 0) > 0:
            goal.add_subgoal(
                self._goal_step(
                    "op_eat",
                    goal.depth + 1,
                    f"Have food -> eat directly (depth {goal.depth})",
                    metadata={"reason": "inventory exists"},
                )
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

    def _decompose_socialize(self, _agent: AgentState, goal: Goal) -> Optional[dict]:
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

    def _decompose_rest(self, agent: AgentState, goal: Goal) -> Optional[dict]:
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
        self, agent: AgentState, goal: Goal
    ) -> Optional[dict]:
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
        return None

    def _decompose_seek_knowledge(
        self, agent: AgentState, goal: Goal
    ) -> Optional[dict]:
        if agent.artifacts:
            goal.add_subgoal(
                self._goal_step(
                    "op_read",
                    goal.depth + 1,
                    "Read manuscripts",
                    metadata={"reason": "expanding knowledge through study"},
                )
            )
            return None

        if agent.inventory.get("wood", 0) >= 5 and agent.calm > 0.6:
            goal.add_subgoal(
                self._goal_step(
                    "op_write",
                    goal.depth + 1,
                    "Write manuscript",
                    metadata={"reason": "documenting personal wisdom"},
                )
            )
            return None

        move = self._goal_step(
            "op_move",
            goal.depth + 1,
            "Hop 1: Go to tavern",
            metadata={"target": "tavern"},
        )
        talk = self._goal_step(
            "op_talk",
            goal.depth + 2,
            "Hop 2: Ask around",
            metadata={"reason": "seeking information"},
        )
        goal.add_subgoal(move)
        move.add_subgoal(talk)
        return None

    def _decompose_form_family(
        self, agent: AgentState, goal: Goal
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
        self, agent: AgentState, goal: Goal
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

    def _decompose_pray(self, _agent: AgentState, goal: Goal) -> Optional[dict]:
        goal.add_subgoal(
            self._goal_step(
                "op_pray",
                goal.depth + 1,
                "Praying to the unknown force",
                metadata={"reason": "communicating with Creator"},
            )
        )
        return None

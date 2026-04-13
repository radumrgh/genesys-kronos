from __future__ import annotations
from typing import TYPE_CHECKING, Optional
from village_sim.agents.models import Goal, GoalStatus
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
    """
    
    def __init__(self, world: WorldState):
        self.world = world

    def get_next_action(self, agent: AgentState, agents: list[AgentState]) -> Optional[dict]:
        """Returns the next primitive action for the agent based on their goal stack."""
        # Level 5: Emergency Interrupt System
        if len(agent.goal_stack) > 1:
            critical_hunger = agent.hunger > CO_HTN.CRITICAL_HUNGER_THRESHOLD
            critical_fatigue = agent.fatigue > CO_HTN.CRITICAL_FATIGUE_THRESHOLD
            
            # The active high-level goal is the one right below 'survive'
            active_high_goal = agent.goal_stack[1].name
            
            # If we are in an emergency but doing something non-critical, abort the whole plan
            is_survival_goal = active_high_goal in {"get_food", "rest"}
            if (critical_hunger or critical_fatigue) and not is_survival_goal:
                agent.goal_stack = [] # Wipe stack to force re-evaluation
        
        if not agent.goal_stack or len(agent.goal_stack) == 1:
            self._generate_high_level_goals(agent)
            
        return self._process_stack(agent, agents)

    def _generate_high_level_goals(self, agent: AgentState):
        """Creates the initial Goal Hierarchy based on agent needs."""
        # Top level: Survival
        root = Goal(name="survive", priority=1.0, status=GoalStatus.ACTIVE)
        
        # Decide subgoals based on needs
        # Level 5: Use Genetic Weights & Ambition
        weights = {
            "get_food": agent.hunger * agent.genetic_weights["hunger"] if agent.hunger > CO_HTN.HUNGER_TRIGGER_THRESHOLD else 0.0,
            "rest": agent.fatigue * agent.genetic_weights["fatigue"] if agent.fatigue > CO_HTN.FATIGUE_TRIGGER_THRESHOLD else 0.0,
            "socialize": CO_HTN.SOCIALIZE_BASE_WEIGHT * agent.genetic_weights["social"],
            "explore": CO_HTN.EXPLORE_BASE_OFFSET + (agent.curiosity * agent.genetic_weights["curiosity"] * CO_HTN.EXPLORE_CURIOSITY_WEIGHT),
            "accumulate_wealth": 0.0,
            "seek_knowledge": 0.0,
            "raise_family": 0.0
        }
        
        # Ambition drives weights
        if agent.ambition == "wealth":
            weights["accumulate_wealth"] = CO_HTN.WEALTH_AMBITION_WEIGHT_LOW if sum(agent.inventory.values()) < CO_HTN.WEALTH_AMBITION_THRESHOLD else CO_HTN.WEALTH_AMBITION_WEIGHT_HIGH
        elif agent.ambition == "knowledge":
            weights["seek_knowledge"] = CO_HTN.KNOWLEDGE_AMBITION_WEIGHT_LOW if len(agent.lexicon) < CO_HTN.KNOWLEDGE_AMBITION_THRESHOLD else CO_HTN.KNOWLEDGE_AMBITION_WEIGHT_HIGH
        elif agent.ambition == "power":
            weights["socialize"] *= CO_HTN.POWER_AMBITION_SOCIAL_MULTIPLIER # Power seekers are social climbers
        elif agent.ambition == "raise_family":
            if agent.inventory.get("food", 0) >= 8 and agent.health > 0.8:
                weights["raise_family"] = 2.0
                
        # Phase 2: Despair Override
        if agent.despair > 0.9:
            weights["accumulate_wealth"] = 0.0
            weights["seek_knowledge"] = 0.0
            weights["socialize"] *= 0.1
            weights["explore"] *= 0.1
            weights["raise_family"] = 0.0
            # If extremely despondent, even survival weights are dampened unless critical
            if agent.hunger < CO_HTN.CRITICAL_HUNGER_THRESHOLD:
                weights["get_food"] *= 0.2
            if agent.fatigue < CO_HTN.CRITICAL_FATIGUE_THRESHOLD:
                weights["rest"] *= 0.2
            
        weights = StrategyManager.apply_strategy_modifiers(agent, weights)
        
        # Level 8: Political Ambitions
        if agent.role == "elder" and self.world.hour_of_day == 10: # Morning tax collection
            root.add_subgoal(Goal(name="op_tax", priority=3.0))
        
        # Check for angry citizens nearby if Guard
        if agent.role == "guard":
            # Accessing grid from world (assuming it's passed or available through simulation engine)
            # Since planner only has world, we check world's active stimuli or wait for decomposition
            # Better: Move the specific logic to decomposition or pass context to planner
            root.add_subgoal(Goal(name="op_enforce", priority=1.5)) # Regular patrol
        
        # Add subgoals based on weighted needs
        if weights["get_food"] > 0:
            root.add_subgoal(Goal(name="get_food", priority=weights["get_food"]))
        if weights["rest"] > 0:
            root.add_subgoal(Goal(name="rest", priority=weights["rest"]))
        # Ambition Goals
        if weights["accumulate_wealth"] > 0.2:
            root.add_subgoal(Goal(name="accumulate_wealth", priority=weights["accumulate_wealth"]))
        if weights["seek_knowledge"] > 0.2:
            root.add_subgoal(Goal(name="seek_knowledge", priority=weights["seek_knowledge"] * 1.5))

        # Family: All agents can decide to raise family if they have enough food (Level 6)
        if agent.inventory.get("food", 0) >= 4 and agent.health > 0.8:
            family_priority = weights.get("raise_family", 0.5)
            # Boost priority if it's their main ambition, but allow others too
            if agent.ambition == "raise_family":
                family_priority = 2.0
            root.add_subgoal(Goal(name="compound_form_family", priority=family_priority))

        # Social/Strategic goals
        if weights["socialize"] > 0.1:
            # check for deception or sabotage
            for mm_id, mm in agent.mental_models.items():
                should_sabotage = TheoryOfMind.should_deceive(agent, mm_id) or (agent.ambition == "power" and agent.trust_of(mm_id) < 0.4)
                if should_sabotage:
                     root.add_subgoal(Goal(name="mischief", metadata={"target_agent_id": mm_id}, priority=CO_HTN.MISCHIEF_PRIORITY_MULTIPLIER * weights["socialize"]))
                     break
            
            if not any(g.name == "mischief" for g in root.subgoals):
                # Choose target based on reputation (Level 4)
                best_social_target = None
                max_rep = -1.0
                for target_id, mm in agent.mental_models.items():
                    rep = mm.get("public_reputation", 0.5)
                    if rep > max_rep:
                        max_rep = rep
                        best_social_target = target_id
                
                # Power seekers always target the most reputable person to climb social ladder
                if best_social_target:
                    root.add_subgoal(Goal(name="socialize", metadata={"target_agent_id": best_social_target}, priority=weights["socialize"]))
                else:
                    root.add_subgoal(Goal(name="socialize", priority=weights["socialize"]))
        
        if weights["explore"] > 0.1:
            root.add_subgoal(Goal(name="explore", priority=weights["explore"]))
            
        agent.goal_stack = [root]

    def _process_stack(self, agent: AgentState, agents: list[AgentState]) -> Optional[dict]:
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

    def _check_operator_completion(self, agent: AgentState, goal: Goal, agents: list[AgentState]) -> bool:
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
                return True # If target agent is gone, we're done here
                
        # Most actions are atomic for the planner's perspective (1 tick)
        return True

    def _update_performance(self, agent: AgentState, goal: Goal):
        """Update agent's self-model based on goal outcome."""
        if goal.name == "survive" or goal.name.startswith("op_"):
            return # Don't track top-level or primitive ops
            
        success = 1.0 if goal.status == GoalStatus.COMPLETED else 0.0
        # Moving average for success rate
        alpha = 0.2
        agent.plan_success_rate = (alpha * success) + ((1 - alpha) * agent.plan_success_rate)
        
        # Phase 2: Despair mechanic
        if success == 0.0:
            agent.update_emotions(despair_delta=COEFFICIENTS["emotional"].DESPAIR_GROWTH_RATE)
        else:
            agent.update_emotions(despair_delta=-COEFFICIENTS["emotional"].DESPAIR_RECOVERY_RATE)
        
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
        
        if goal.name == "get_food":
            # Method 1: If flămând și avem inventory, Eat (Primitive)
            if agent.inventory.get("food", 0) > 0:
                goal.add_subgoal(Goal(name="op_eat", metadata={"reason": "inventory exists"}))
                return None
            
            # Method 2: Trade (Level 5 Proactive Economy)
            # Only trade if we have resources AND we aren't starving (Level 6 balance)
            is_starving = agent.hunger > CO_HTN.CRITICAL_HUNGER_THRESHOLD
            if agent.role != "farmer" and agent.inventory.get("wood", 0) > 0 and not is_starving:
                # Find a target (tavern or specific trusted neighbor)
                goal.add_subgoal(Goal(name="op_move", metadata={"target": "tavern", "reason": "seeking trade partner"}))
                goal.add_subgoal(Goal(name="op_trade", metadata={"reason": "barter for food"}))
                goal.add_subgoal(Goal(name="op_eat", metadata={"reason": "traded for food"}))
                return None

            # Method 3: Gather from field (Backup/Fallback)
            field_loc = self.world.nearest_location(LocationType.FIELD, agent.position)
            goal.add_subgoal(Goal(name="op_move", metadata={"target": field_loc.key}))
            goal.add_subgoal(Goal(name="op_gather", metadata={"type": "food"}))
            goal.add_subgoal(Goal(name="op_eat", metadata={"reason": "gathered food"}))
            return None

        if goal.name == "socialize":
            # Find nearest agent
            # For now, just move to well and talk
            goal.add_subgoal(Goal(name="op_move", metadata={"target": "well"}))
            goal.add_subgoal(Goal(name="op_talk", metadata={"reason": "socializing"}))
            return None

        if goal.name == "rest":
            goal.add_subgoal(Goal(name="op_move", metadata={"target": agent.home_key}))
            goal.add_subgoal(Goal(name="op_rest"))
            return None

        if goal.name == "mischief":
            target_id = goal.metadata.get("target_agent_id")
            # Move to target and talk (strategic deception is handled in talk logic)
            goal.add_subgoal(Goal(name="op_move", metadata={"target_agent_id": target_id, "reason": "spreading rumors"}))
            goal.add_subgoal(Goal(name="op_talk", metadata={"target_agent_id": target_id, "reason": "casual conversation"}))
            return None

        if goal.name == "accumulate_wealth":
            # Priority: gather our specialty
            from village_sim.agents.roles import get_role_profile
            role = get_role_profile(agent.role)
            pref_res = "food" if role.productivity_multipliers.get("food", 1.0) > role.productivity_multipliers.get("wood", 1.0) else "wood"
            target_kind = LocationType.FIELD if pref_res == "food" else LocationType.FOREST
            
            loc = self.world.nearest_location(target_kind, agent.position)
            goal.add_subgoal(Goal(name="op_move", metadata={"target": loc.key}))
            goal.add_subgoal(Goal(name="op_gather", metadata={"type": pref_res}))
            return None

        if goal.name == "seek_knowledge":
            # Level 7: Cultural knowledge seeking
            # If we have books, read them
            if agent.artifacts:
                goal.add_subgoal(Goal(name="op_read", metadata={"reason": "expanding knowledge through study"}))
                return None
            
            # If we have wood and feel calm, write our own
            if agent.inventory.get("wood", 0) >= 5 and agent.calm > 0.6:
                goal.add_subgoal(Goal(name="op_write", metadata={"reason": "documenting personal wisdom"}))
                return None

            # Go where people are
            goal.add_subgoal(Goal(name="op_move", metadata={"target": "tavern"}))
            goal.add_subgoal(Goal(name="op_talk", metadata={"reason": "seeking information"}))
            return None

        if goal.name == "compound_form_family":
            goal.add_subgoal(Goal(name="op_move", metadata={"target": agent.home_key}))
            goal.add_subgoal(Goal(name="op_reproduce", metadata={"reason": "conscious decision to start family"}))
            return None

        # Primitive Operators (Prefix 'op_')
        if goal.name.startswith("op_"):
            return {
                "action_type": goal.name[3:],
                "metadata": goal.metadata
            }
            
        return None

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from village_sim.agents import AgentState, get_role_profile
from village_sim.config import SimulationConfig
from village_sim.cognition.rule_engine import ActionRuleEngine
from village_sim.memory.models import (
    BELIEF_SOURCE_INFERENCE,
    BELIEF_SOURCE_OBSERVATION,
    BELIEF_SOURCE_RUMOR,
    BeliefRecord,
    MemoryEvent,
    RuleRecord,
)
from village_sim.world.models import LocationType, WorldState, WorldStimulus
from village_sim.simulation.coefficients import COEFFICIENTS

CO_MOVE = COEFFICIENTS["move"]
CO_SURVIVE = COEFFICIENTS["survival"]
CO_SOCIAL = COEFFICIENTS["social"]
CO_COG = COEFFICIENTS["cognitive"]


DANGEROUS_EVENT_TYPES = {"noise_in_forest", "agent_conflict"}
FOOD_LOCATIONS = {"field", "tavern"}
REST_LOCATIONS = {LocationType.HOUSE.value, LocationType.TAVERN.value}
BELIEF_WEIGHT_BY_SOURCE = {
    BELIEF_SOURCE_OBSERVATION: 1.0,
    BELIEF_SOURCE_INFERENCE: 0.8,
    BELIEF_SOURCE_RUMOR: 0.55,
}
INVESTIGATE_FALSE_ALARM_WEIGHT = 1.0
INVESTIGATE_RECHECK_WEIGHT = 0.4
INVESTIGATE_SAFE_BELIEF_PENALTY = 0.20
INVESTIGATE_DANGER_CONFIRMATION_BONUS = 0.08
INVESTIGATE_UNCERTAINTY_BONUS = 0.05


@dataclass
class ActionProposal:
    action_type: str
    reason: str
    predicted_outcome: str
    target_location: str | None = None
    target_agent_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    base_score: float = 0.0
    memory_modifier: float = 0.0
    belief_modifier: float = 0.0
    predicted_risk_modifier: float = 0.0
    social_modifier: float = 0.0
    rule_modifier: float = 0.0
    applied_rules: list[str] = field(default_factory=list)
    applied_rule_ids: list[int] = field(default_factory=list)
    rule_conflicts: list[str] = field(default_factory=list)
    expected_value: float = 0.0  # Level 4: Metric for calibration

    @property
    def score(self) -> float:
        return max(
            0.01,
            self.base_score
            + self.memory_modifier
            + self.belief_modifier
            + self.predicted_risk_modifier
            + self.social_modifier
            + self.rule_modifier,
        )

    def decision_trace(self) -> dict[str, float | str | None]:
        return {
            "action_type": self.action_type,
            "target_location": self.target_location,
            "target_agent_id": self.target_agent_id,
            "base_score": round(self.base_score, 4),
            "memory_modifier": round(self.memory_modifier, 4),
            "belief_modifier": round(self.belief_modifier, 4),
            "predicted_risk_modifier": round(self.predicted_risk_modifier, 4),
            "social_modifier": round(self.social_modifier, 4),
            "rule_modifier": round(self.rule_modifier, 4),
            "total_score": round(self.score, 4),
            "predicted_outcome": self.predicted_outcome,
            "applied_rules": list(self.applied_rules),
            "applied_rule_ids": list(self.applied_rule_ids),
            "rule_conflicts": list(self.rule_conflicts),
            "expected_value": round(self.expected_value, 4),
        }


@dataclass
class DecisionContext:
    config: SimulationConfig
    world: WorldState
    current_location: str | None
    nearby_agents: list[AgentState]
    recent_events: list[MemoryEvent]
    nearby_stimuli: list[WorldStimulus]
    beliefs: dict[tuple[str, str, str], BeliefRecord]
    rules: list[RuleRecord]


class UtilityDecisionEngine:
    def __init__(self) -> None:
        self.rule_engine = ActionRuleEngine()

    def score_proposal(
        self,
        agent: AgentState,
        context: DecisionContext,
        proposal: ActionProposal,
    ) -> ActionProposal:
        self._apply_contextual_biases(agent, context, proposal)
        proposal.expected_value = proposal.score
        return proposal

    def choose_action(
        self, agent: AgentState, context: DecisionContext, return_all: bool = False
    ) -> ActionProposal | tuple[ActionProposal, list[ActionProposal]]:
        options: list[ActionProposal] = []
        options.extend(self._movement_options(agent, context))

        for option in (
            self._eat_option(agent, context),
            self._talk_option(agent, context),
            self._rest_option(agent, context),
            self._investigate_option(agent, context),
            self._gather_option(agent, context),
            self._trade_option(agent, context),
            self._attack_option(agent, context),
        ):
            if option is not None:
                options.append(option)

        for option in options:
            self.score_proposal(agent, context, option)

        if not options:
            return None if not return_all else (None, [])

        best = max(options, key=lambda option: option.score)
        if return_all:
            return best, options
        return best

    def _movement_options(
        self, agent: AgentState, context: DecisionContext
    ) -> list[ActionProposal]:
        world = context.world
        current_location = context.current_location
        recent_risk = self._recent_risk_by_location(context.recent_events)
        proposals: list[ActionProposal] = []

        for kind, reason, predicted_outcome in (
            (
                LocationType.HOUSE,
                "seeks shelter and recovery",
                "should recover energy and lower fatigue soon",
            ),
            (
                LocationType.FIELD,
                "seeks food or to harvest",
                "may reach food or gather resources",
            ),
            (
                LocationType.TAVERN,
                "looks for food or company",
                "may find food or stabilize socially",
            ),
            (
                LocationType.FOREST,
                "explores or harvests wood",
                "may gather wood or discover stimuli",
            ),
            (
                LocationType.WELL,
                "drifts toward the village center",
                "keeps options open for the next tick",
            ),
        ):
            location = world.nearest_location(kind, agent.position)
            if location is None or current_location == location.key:
                continue

            distance = agent.position.distance_to(
                world.target_cell(location.key, agent.position)
            )
            local_danger = self._belief_signal(
                agent, context, context.beliefs, location.key, "is", "dangerous"
            )
            local_trust = 0.0
            if kind == LocationType.TAVERN:
                local_trust = (
                    sum(
                        agent.trust_of(other.agent_id)
                        for other in context.nearby_agents
                    )
                    * CO_MOVE.TAVERN_TRUST_WEIGHT
                )

            base_score = self._base_move_score(agent, context, kind)
            memory_modifier = self._memory_move_modifier(
                location.key, context.recent_events, recent_risk
            )
            belief_modifier = (
                -local_danger * CO_MOVE.BELIEF_DANGER_WEIGHT
            ) + local_trust
            predicted_risk_modifier = self._predicted_move_risk(
                agent, context, kind, distance, local_danger
            )
            social_modifier = self._move_social_modifier(agent, context, kind)
            proposals.append(
                ActionProposal(
                    action_type="move",
                    reason=reason,
                    predicted_outcome=predicted_outcome,
                    target_location=location.key,
                    base_score=base_score,
                    memory_modifier=memory_modifier,
                    belief_modifier=belief_modifier,
                    predicted_risk_modifier=predicted_risk_modifier,
                    social_modifier=social_modifier,
                )
            )

        urgent_stimulus = self._highest_intensity_stimulus(context.nearby_stimuli)
        if (
            urgent_stimulus is not None
            and urgent_stimulus.location_key != current_location
        ):
            proposals.append(
                ActionProposal(
                    action_type="move",
                    reason=f"reacts to nearby {urgent_stimulus.event_type}",
                    predicted_outcome="will get close enough to verify the disturbance",
                    target_location=urgent_stimulus.location_key,
                    base_score=(
                        agent.curiosity
                        * agent.genetic_weights["curiosity"]
                        * CO_MOVE.STIMULUS_CURIOSITY_WEIGHT
                    )
                    + (urgent_stimulus.intensity * CO_MOVE.STIMULUS_INTENSITY_WEIGHT),
                    memory_modifier=self._memory_move_modifier(
                        urgent_stimulus.location_key, context.recent_events, recent_risk
                    ),
                    belief_modifier=-self._belief_signal(
                        agent,
                        context,
                        context.beliefs,
                        urgent_stimulus.location_key,
                        "is",
                        "dangerous",
                    )
                    * CO_MOVE.STIMULUS_DANGER_PENALTY,
                    predicted_risk_modifier=-(
                        agent.fear
                        * agent.genetic_weights["fear"]
                        * CO_MOVE.STIMULUS_FEAR_PENALTY
                    ),
                    social_modifier=0.0,
                )
            )
        return proposals

    def _eat_option(
        self, agent: AgentState, context: DecisionContext
    ) -> ActionProposal | None:
        current_location = context.current_location
        if current_location not in FOOD_LOCATIONS:
            return None
        if context.world.available_resource(current_location) <= 0.08:
            return None

        recent_shortages = sum(
            1
            for event in context.recent_events
            if event.location == current_location
            and event.event_type == "resource_shortage"
        )
        belief_modifier = (
            -self._belief_signal(
                agent, context, context.beliefs, current_location, "is", "dangerous"
            )
            * CO_SURVIVE.EAT_DANGER_PENALTY
        )
        return ActionProposal(
            action_type="eat",
            reason="is hungry and found food",
            predicted_outcome="should reduce hunger immediately",
            base_score=CO_SURVIVE.EAT_BASE_SCORE
            + self._survival_utility(agent.hunger, agent.genetic_weights["hunger"])
            + (0.15 if not context.world.is_night else -0.08),
            memory_modifier=-(recent_shortages * CO_SURVIVE.EAT_SHORTAGE_PENALTY),
            belief_modifier=belief_modifier,
            predicted_risk_modifier=-(
                agent.fear * agent.genetic_weights["fear"] * 0.08
            ),
            social_modifier=CO_SURVIVE.EAT_SOCIAL_BONUS
            * agent.genetic_weights["social"]
            if current_location == "tavern"
            else 0.0,
        )

    def _rest_option(
        self, agent: AgentState, context: DecisionContext
    ) -> ActionProposal | None:
        current_location = context.current_location
        if current_location is None:
            return None

        current_kind = context.world.locations[current_location].kind.value
        if current_kind not in REST_LOCATIONS:
            return None

        recent_conflicts = sum(
            1
            for event in context.recent_events
            if event.location == current_location
            and event.event_type == "agent_conflict"
        )
        belief_modifier = (
            -self._belief_signal(
                agent, context, context.beliefs, current_location, "is", "dangerous"
            )
            * CO_SURVIVE.REST_DANGER_PENALTY
        )
        social_modifier = (
            self._local_social_safety(agent, context)
            * CO_SURVIVE.REST_SOCIAL_SAFETY_BONUS
        )
        return ActionProposal(
            action_type="rest",
            reason="needs to recover",
            predicted_outcome="should regain energy and calm down",
            base_score=CO_SURVIVE.REST_BASE_SCORE
            + self._survival_utility(agent.fatigue, agent.genetic_weights["fatigue"])
            + ((1.0 - agent.energy) * CO_SURVIVE.REST_ENERGY_RECOVERY_WEIGHT)
            + (0.30 if context.world.is_night else 0.0),
            memory_modifier=-(recent_conflicts * CO_SURVIVE.REST_CONFLICT_PENALTY),
            belief_modifier=belief_modifier,
            predicted_risk_modifier=-(
                agent.fear
                * agent.genetic_weights["fear"]
                * CO_SURVIVE.REST_FEAR_PENALTY
            ),
            social_modifier=social_modifier * agent.genetic_weights["social"],
        )

    def _talk_option(
        self, agent: AgentState, context: DecisionContext
    ) -> ActionProposal | None:
        if not context.nearby_agents:
            return None

        from village_sim.cognition.psychological_aggression import (
            PsychologicalAggressionEngine,
        )

        best_option: ActionProposal | None = None
        for other in context.nearby_agents:
            trust = agent.trust_of(other.agent_id)
            familiarity = agent.familiarity_of(other.agent_id)
            attachment = agent.attachment_of(other.agent_id)
            resentment = agent.resentment_of(other.agent_id)
            shared_history = self._shared_positive_history(
                context.recent_events, other.agent_id
            )
            conflict_history = self._shared_conflict_history(
                context.recent_events, other.agent_id
            )
            belief_modifier = (
                self._belief_signal(
                    agent, context, context.beliefs, other.agent_id, "is", "trustworthy"
                )
                * CO_SOCIAL.TALK_BELIEF_TRUST_WEIGHT
            )
            predicted_risk = -(
                (agent.fear * CO_SOCIAL.TALK_FEAR_WEIGHT)
                + (resentment * CO_SOCIAL.TALK_RESENTMENT_RISK_WEIGHT)
                + (conflict_history * CO_SOCIAL.TALK_CONFLICT_RISK_WEIGHT)
            )
            social_modifier = (
                (trust * CO_SOCIAL.TALK_TRUST_SOCIAL_WEIGHT)
                + (familiarity * CO_SOCIAL.TALK_FAMILIARITY_SOCIAL_WEIGHT)
                + (attachment * CO_SOCIAL.TALK_ATTACHMENT_SOCIAL_WEIGHT)
                - (resentment * CO_SOCIAL.TALK_RESENTMENT_SOCIAL_PENALTY)
            )
            option = ActionProposal(
                action_type="talk",
                reason=f"wants to talk with {other.name}",
                predicted_outcome=f"likely learn from or bond with {other.name}",
                target_agent_id=other.agent_id,
                base_score=(
                    agent.calm
                    * agent.genetic_weights["calm"]
                    * CO_SOCIAL.TALK_CALM_BASE_WEIGHT
                )
                + (
                    agent.curiosity
                    * agent.genetic_weights["curiosity"]
                    * CO_SOCIAL.TALK_CURIOSITY_BASE_WEIGHT
                ),
                memory_modifier=(
                    shared_history * CO_SOCIAL.TALK_POSITIVE_HISTORY_WEIGHT
                )
                - (conflict_history * CO_SOCIAL.TALK_CONFLICT_HISTORY_PENALTY),
                belief_modifier=belief_modifier,
                predicted_risk_modifier=predicted_risk,
                social_modifier=social_modifier
                * agent.genetic_weights["social"]
                * CO_SOCIAL.TALK_SOCIAL_GLOBAL_MULTIPLIER,
            )

            # Evaluate psychological aggression alternatives
            bully_motivation = PsychologicalAggressionEngine.compute_bully_motivation(
                agent
            )
            vulnerability = PsychologicalAggressionEngine.compute_vulnerability(other)

            if bully_motivation > 0.6 and vulnerability > 0.5 and resentment > 0.4:
                bully_option = ActionProposal(
                    action_type="talk",
                    reason=f"wants to bully {other.name}",
                    predicted_outcome="will harm target's ego and vent anger",
                    target_agent_id=other.agent_id,
                    base_score=0.3 + bully_motivation * 0.4 + resentment * 0.3,
                    social_modifier=-0.4,
                    metadata={"talk_type": "bully"},
                )
                if bully_option.score > option.score:
                    option = bully_option
            elif bully_motivation > 0.5 and trust > 0.4 and vulnerability > 0.4:
                gaslight_option = ActionProposal(
                    action_type="talk",
                    reason=f"wants to manipulate {other.name}",
                    predicted_outcome="will undermine target's self-trust",
                    target_agent_id=other.agent_id,
                    base_score=0.2 + bully_motivation * 0.3 + trust * 0.2,
                    social_modifier=-0.2,
                    metadata={"talk_type": "gaslight"},
                )
                if gaslight_option.score > option.score:
                    option = gaslight_option
            elif other.despair > 0.6 and agent.anger < 0.3:
                support_option = ActionProposal(
                    action_type="talk",
                    reason=f"wants to support {other.name}",
                    predicted_outcome="will comfort and stabilize target",
                    target_agent_id=other.agent_id,
                    base_score=0.2 + agent.genetic_weights.get("altruism", 0.1) * 2.0,
                    social_modifier=0.3,
                    metadata={"talk_type": "support"},
                )
                if support_option.score > option.score:
                    option = support_option

            if best_option is None or option.score > best_option.score:
                best_option = option
        return best_option

    def _investigate_option(
        self, agent: AgentState, context: DecisionContext
    ) -> ActionProposal | None:
        if not context.nearby_stimuli or context.current_location is None:
            return None

        best_stimulus = self._highest_intensity_stimulus(
            [
                stimulus
                for stimulus in context.nearby_stimuli
                if stimulus.location_key == context.current_location
            ]
        )
        if best_stimulus is None:
            return None

        prior_investigations = sum(
            1
            for event in context.recent_events
            if event.event_type == "action_investigate"
            and event.location == best_stimulus.location_key
        )
        prior_false_alarms = sum(
            1
            for event in context.recent_events
            if self._is_false_alarm_investigation(event, best_stimulus.location_key)
        )
        dangerous_belief = self._belief_signal(
            agent,
            context,
            context.beliefs,
            best_stimulus.location_key,
            "is",
            "dangerous",
        )
        safe_belief = self._belief_signal(
            agent,
            context,
            context.beliefs,
            best_stimulus.location_key,
            "is",
            "safe",
        )
        uncertainty_bonus = max(0.0, 1.0 - max(dangerous_belief, safe_belief))
        return ActionProposal(
            action_type="investigate",
            reason=f"investigates {best_stimulus.event_type}",
            predicted_outcome="may confirm or dismiss a possible threat",
            base_score=(
                agent.curiosity
                * agent.genetic_weights["curiosity"]
                * CO_COG.INVESTIGATE_CURIOSITY_WEIGHT
            )
            + (best_stimulus.intensity * CO_COG.INVESTIGATE_INTENSITY_WEIGHT),
            memory_modifier=-(
                (
                    prior_investigations
                    * CO_COG.INVESTIGATE_PRIOR_PENALTY
                    * INVESTIGATE_RECHECK_WEIGHT
                )
                + (
                    prior_false_alarms
                    * CO_COG.INVESTIGATE_PRIOR_PENALTY
                    * INVESTIGATE_FALSE_ALARM_WEIGHT
                )
            ),
            belief_modifier=(
                dangerous_belief * INVESTIGATE_DANGER_CONFIRMATION_BONUS
                - safe_belief * INVESTIGATE_SAFE_BELIEF_PENALTY
                + uncertainty_bonus * INVESTIGATE_UNCERTAINTY_BONUS
            ),
            predicted_risk_modifier=-(
                agent.fear
                * agent.genetic_weights["fear"]
                * CO_COG.INVESTIGATE_FEAR_PENALTY
            ),
            social_modifier=-self._local_social_tension(agent, context)
            * CO_COG.INVESTIGATE_TENSION_PENALTY
            * agent.genetic_weights["social"],
        )

    def _gather_option(
        self, agent: AgentState, context: DecisionContext
    ) -> ActionProposal | None:
        current_location = context.current_location
        if not current_location:
            return None

        kind = context.world.locations[current_location].kind
        if kind not in {LocationType.FIELD, LocationType.FOREST}:
            return None

        resource_type = "food" if kind == LocationType.FIELD else "wood"
        stock = agent.inventory.get(resource_type, 0)

        # Priority increases if stock is low or needs are high
        need_multiplier = CO_COG.GATHER_NEED_BASE
        if resource_type == "food":
            need_multiplier = (
                1.0
                + (agent.hunger * CO_COG.GATHER_HUNGER_WEIGHT)
                + (CO_COG.GATHER_LOW_STOCK_BONUS_FOOD if stock < 2 else 0.0)
            )
        elif resource_type == "wood":
            need_multiplier = (
                1.0
                + (agent.fatigue * CO_COG.GATHER_FATIGUE_WEIGHT)
                + (CO_COG.GATHER_LOW_STOCK_BONUS_WOOD if stock < 1 else 0.0)
            )

        # Role bonus
        role_bonus = 0.0
        if agent.role == "farmer" and resource_type == "food":
            role_bonus = CO_COG.GATHER_ROLE_BONUS
        if agent.role == "woodcutter" and resource_type == "wood":
            role_bonus = CO_COG.GATHER_ROLE_BONUS

        return ActionProposal(
            action_type="gather",
            reason=f"needs to replenish {resource_type} stocks",
            predicted_outcome=f"will gain {resource_type} for future use",
            target_location=current_location,
            base_score=(0.65 * need_multiplier) + role_bonus - (agent.fatigue * 0.4),
            memory_modifier=0.0,
            belief_modifier=-(
                self._belief_signal(
                    agent, context, context.beliefs, current_location, "is", "dangerous"
                )
                * 0.4
            ),
            predicted_risk_modifier=-(agent.fear * agent.genetic_weights["fear"] * 0.1),
            metadata={"resource_type": resource_type},
        )

    def _trade_option(
        self, agent: AgentState, context: DecisionContext
    ) -> ActionProposal | None:
        if not context.nearby_agents:
            return None

        # Calculate what we want and what we have
        food_val = agent.calculate_subjective_value("food")
        wood_val = agent.calculate_subjective_value("wood")

        want_resource = "food" if food_val > wood_val else "wood"
        give_resource = "wood" if want_resource == "food" else "food"

        if agent.inventory.get(give_resource, 0) < 1:
            return None

        # Gain is the difference in subjective values
        gain = agent.calculate_subjective_value(
            want_resource
        ) - agent.calculate_subjective_value(give_resource)
        if gain < 0.05:  # Not worth the effort
            return None

        best_target = None
        best_score = -1.0

        # Desperation factor: if we are dying of hunger/cold, we trust less but trade more
        desperation = max(0.0, agent.hunger - 0.7, agent.fatigue - 0.7)
        trust_threshold = 0.55 - (desperation * 0.4)

        for other in context.nearby_agents:
            trust = agent.trust_of(other.agent_id)
            if trust < trust_threshold:
                continue

            # Score based on profit + social bond
            score = (gain * 1.5) + (trust * 0.5)
            if score > best_score:
                best_score = score
                best_target = other

        if not best_target:
            return None

        return ActionProposal(
            action_type="trade",
            reason=f"wants to trade {give_resource} for {want_resource} (Profit: {gain:.2f})",
            predicted_outcome="will gain a more valuable resource",
            target_agent_id=best_target.agent_id,
            base_score=0.3 + (gain * 1.2),
            social_modifier=agent.trust_of(best_target.agent_id)
            * 0.25
            * agent.genetic_weights["social"],
        )

    def _attack_option(
        self, agent: AgentState, context: DecisionContext
    ) -> ActionProposal | None:
        if not context.nearby_agents:
            return None

        # Attack only when angry or violence-prone
        if agent.anger < 0.5 and agent.violence_tendency < 0.4:
            return None

        best_target = None
        best_score = -1.0
        for other in context.nearby_agents:
            if other.agent_id == agent.agent_id:
                continue
            resentment = agent.resentment_of(other.agent_id)
            trust = agent.trust_of(other.agent_id)
            # Power asymmetry: prefer attacking weaker targets
            power_asymmetry = max(0.0, agent.energy - other.energy)
            score = (
                resentment * 0.4
                + (1.0 - trust) * 0.2
                + agent.anger * 0.2
                + agent.violence_tendency * 0.1
                + power_asymmetry * 0.1
            )
            if score > best_score:
                best_score = score
                best_target = other

        if best_target is None or best_score < 0.5:
            return None

        return ActionProposal(
            action_type="attack",
            reason=f"wants to attack {best_target.name}",
            predicted_outcome="will harm the target and vent anger",
            target_agent_id=best_target.agent_id,
            base_score=0.2 + best_score,
            memory_modifier=0.0,
            belief_modifier=0.0,
            predicted_risk_modifier=-(agent.fear * 0.2),
            social_modifier=-0.3,  # Social cost of violence
        )

    def _base_move_score(
        self, agent: AgentState, context: DecisionContext, kind: LocationType
    ) -> float:
        if kind == LocationType.HOUSE:
            return (
                self._survival_utility(
                    agent.fatigue, agent.genetic_weights["fatigue"] * 1.2
                )
                + ((1.0 - agent.energy) * 0.6)
                + (0.35 if context.world.is_night else 0.0)
                + (agent.fear * agent.genetic_weights["fear"] * 0.45)
            )
        if kind == LocationType.FIELD:
            return (
                self._survival_utility(
                    agent.hunger, agent.genetic_weights["hunger"] * 1.05
                )
                + (context.world.available_resource("field") * 0.20)
                + (0.18 if not context.world.is_night else -0.22)
            )
        if kind == LocationType.TAVERN:
            return (
                (agent.hunger * agent.genetic_weights["hunger"] * 0.85)
                + (agent.calm * agent.genetic_weights["calm"] * 0.20)
                + (0.12 if context.nearby_agents else 0.0)
            )
        if kind == LocationType.FOREST:
            return (agent.curiosity * agent.genetic_weights["curiosity"] * 1.00) + (
                0.12 if not context.world.is_night else -0.25
            )
        return (agent.calm * agent.genetic_weights["calm"] * 0.20) + 0.08

    def _memory_move_modifier(
        self,
        location_key: str,
        recent_events: list[MemoryEvent],
        recent_risk: dict[str, float],
    ) -> float:
        shortages = sum(
            1
            for event in recent_events
            if event.location == location_key
            and event.event_type == "resource_shortage"
        )
        successful_eats = sum(
            1
            for event in recent_events
            if event.location == location_key and event.event_type == "action_eat"
        )
        return (
            (successful_eats * 0.07)
            - (shortages * 0.16)
            - (recent_risk.get(location_key, 0.0) * 0.20)
        )

    def _predicted_move_risk(
        self,
        agent: AgentState,
        context: DecisionContext,
        kind: LocationType,
        distance: int,
        local_danger: float,
    ) -> float:
        modifier = -(distance * 0.015)
        modifier -= (
            local_danger * max(agent.fear * agent.genetic_weights["fear"], 0.35) * 0.35
        )
        if kind == LocationType.FOREST and context.world.is_night:
            modifier -= 0.18
        return modifier

    def _move_social_modifier(
        self, agent: AgentState, context: DecisionContext, kind: LocationType
    ) -> float:
        if (
            kind not in {LocationType.TAVERN, LocationType.WELL}
            or not context.nearby_agents
        ):
            return 0.0
        nearby_trust = sum(
            agent.trust_of(other.agent_id) for other in context.nearby_agents
        )
        nearby_attachment = sum(
            agent.attachment_of(other.agent_id) for other in context.nearby_agents
        )
        return (
            (nearby_trust * 0.04) + (nearby_attachment * 0.03)
        ) * agent.genetic_weights["social"]

    def _belief_signal(
        self,
        agent: AgentState,
        context: DecisionContext,
        beliefs: dict[tuple[str, str, str], BeliefRecord],
        subject: str,
        predicate: str,
        object_value: str,
    ) -> float:
        belief = beliefs.get((subject, predicate, object_value))
        if belief is None:
            return 0.0
        role = get_role_profile(
            agent.role if context.config.enable_role_asymmetry else "balanced"
        )
        source_weight = BELIEF_WEIGHT_BY_SOURCE.get(belief.source_type, 0.5)
        if belief.source_type == BELIEF_SOURCE_OBSERVATION:
            source_weight = role.source_weight_observation
        elif belief.source_type == BELIEF_SOURCE_INFERENCE:
            source_weight = role.source_weight_inference
        elif belief.source_type == BELIEF_SOURCE_RUMOR:
            source_weight = role.source_weight_rumor
        return belief.confidence * source_weight

    def _apply_contextual_biases(
        self, agent: AgentState, context: DecisionContext, option: ActionProposal
    ) -> None:
        role = get_role_profile(
            agent.role if context.config.enable_role_asymmetry else "balanced"
        )
        if option.action_type == "investigate":
            option.base_score += role.investigate_bias
        elif option.action_type == "talk":
            option.social_modifier += role.talk_bias
        elif option.action_type == "move" and option.target_location == "forest":
            option.predicted_risk_modifier -= max(0.0, role.caution_bias) * 0.24
        elif option.action_type in {"rest", "move"} and option.target_location in {
            None,
            "house",
            "well",
        }:
            option.social_modifier += (
                max(0.0, role.caution_bias) * max(agent.fear, 0.25) * 0.12
            )

        evaluation = self.rule_engine.evaluate(agent, context, option)
        option.rule_modifier += evaluation.total_modifier
        option.applied_rules.extend(evaluation.applied_rules)
        option.applied_rule_ids.extend(evaluation.applied_rule_ids)
        option.rule_conflicts.extend(evaluation.conflicts)

    def _local_social_safety(
        self, agent: AgentState, context: DecisionContext
    ) -> float:
        if not context.nearby_agents:
            return 0.0
        total = 0.0
        for other in context.nearby_agents:
            total += agent.trust_of(other.agent_id)
            total += agent.attachment_of(other.agent_id) * 0.5
            total -= agent.resentment_of(other.agent_id) * 0.7
        return total / max(1, len(context.nearby_agents))

    def _local_social_tension(
        self, agent: AgentState, context: DecisionContext
    ) -> float:
        if not context.nearby_agents:
            return 0.0
        total = 0.0
        for other in context.nearby_agents:
            total += agent.resentment_of(other.agent_id)
            total += max(0.0, 0.5 - agent.trust_of(other.agent_id))
        return total / max(1, len(context.nearby_agents))

    @staticmethod
    def _recent_risk_by_location(events: list[MemoryEvent]) -> dict[str, float]:
        danger_counts = Counter(
            event.location
            for event in events
            if event.event_type in DANGEROUS_EVENT_TYPES
        )
        if not danger_counts:
            return {}
        max_count = max(danger_counts.values())
        return {
            location: count / max_count for location, count in danger_counts.items()
        }

    @staticmethod
    def _shared_positive_history(events: list[MemoryEvent], other_agent_id: str) -> int:
        return sum(
            1
            for event in events
            if event.event_type == "action_talk"
            and other_agent_id in event.agents_involved
        )

    @staticmethod
    def _shared_conflict_history(events: list[MemoryEvent], other_agent_id: str) -> int:
        return sum(
            1
            for event in events
            if event.event_type == "agent_conflict"
            and other_agent_id in event.agents_involved
        )

    @staticmethod
    def _highest_intensity_stimulus(
        stimuli: list[WorldStimulus],
    ) -> WorldStimulus | None:
        if not stimuli:
            return None
        return max(stimuli, key=lambda stimulus: stimulus.intensity)

    @staticmethod
    def _is_false_alarm_investigation(
        event: MemoryEvent, location_key: str | None = None
    ) -> bool:
        if event.event_type != "action_investigate":
            return False
        if location_key is not None and event.location != location_key:
            return False
        observation_beliefs = event.metadata.get("observation_beliefs", [])
        return event.metadata.get("stimulus_type") is None or any(
            " is safe" in str(item) for item in observation_beliefs
        )

    def _survival_utility(self, value: float, weight: float) -> float:
        """Level 5: Aggressive non-linear curve for critical needs."""
        # Linear part for low needs
        if value < 0.6:
            return value * weight

        # Exponential growth for serious needs
        utility = (0.6 * weight) + ((value - 0.6) ** 2.0) * 8.0 * weight

        # Hyper-aggressive spike for critical/emergency needs (above 0.85)
        if value > 0.85:
            emergency_spike = ((value - 0.85) ** 1.5) * 50.0 * weight
            utility += emergency_spike

        return utility

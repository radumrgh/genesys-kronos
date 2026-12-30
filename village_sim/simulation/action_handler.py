from __future__ import annotations

import random
from typing import Any, Optional

from village_sim.agents import AgentState, get_role_profile
from village_sim.world.grid import SpatialGrid
from village_sim.cognition import (
    ActionProposal,
    BeliefRevisionEngine,
    CompositionalTokenGenerator,
)
from village_sim.config import SimulationConfig
from village_sim.memory import MemoryEvent, MemoryStore
from village_sim.world import WorldState, WorldStimulus
from village_sim.simulation.constants import (
    PerceptionResult,
    PERCEPTION_TYPES,
    BENIGN_STIMULUS_TYPES,
    CONTRADICTORY_OBJECTS,
    _clamp,
)
from village_sim.simulation.actions import (
    handle_move,
    handle_eat,
    handle_rest,
    handle_talk,
    handle_investigate,
    handle_gather,
    handle_trade,
)
from village_sim.simulation.actions.reproduce import handle_reproduce
from village_sim.simulation.actions.write import handle_write
from village_sim.simulation.actions.read import handle_read
from village_sim.simulation.actions.tax import handle_tax
from village_sim.simulation.actions.enforce import handle_enforce
from village_sim.simulation.actions.welfare import handle_welfare
from village_sim.simulation.actions.craft import handle_craft
from village_sim.simulation.actions.build import handle_build
from village_sim.simulation.actions.place import handle_place
from village_sim.simulation.actions.experiment import handle_experiment
from village_sim.simulation.actions.pray import handle_pray
from village_sim.simulation.actions.attack import handle_attack
from village_sim.cognition.tom import TheoryOfMind
from village_sim.world.pathfinding import AStarPathfinder


class ActionHandler:
    def __init__(
        self,
        world: WorldState,
        memory_store: MemoryStore,
        belief_engine: BeliefRevisionEngine,
        config: SimulationConfig,
        rng: random.Random,
        agents: list[AgentState],
        agent_grid: SpatialGrid[AgentState],
        experiment_engine: Optional[Any] = None,
        pathfinder: Optional[AStarPathfinder] = None,
        emergent_norms_engine=None,
        gender_engine=None,
        on_agent_joined=None,
    ) -> None:
        self.on_agent_joined = on_agent_joined
        self.world = world
        self.memory_store = memory_store
        self.belief_engine = belief_engine
        self.config = config
        self.rng = rng
        self.agents = agents
        self.agent_grid = agent_grid
        self.experiment_engine = experiment_engine
        self.pathfinder = pathfinder
        self.emergent_norms_engine = emergent_norms_engine
        self.gender_engine = gender_engine
        self.token_generator = CompositionalTokenGenerator(rng)
        self.last_outcomes: dict[str, float] = {}

    def execute(self, agent: AgentState, decision: ActionProposal) -> str:
        action_type = decision.action_type
        if action_type.startswith("op_"):
            action_type = action_type[3:]

        if action_type == "move":
            return handle_move(self, agent, decision)
        if action_type == "eat":
            return handle_eat(self, agent, decision)
        if action_type == "rest":
            return handle_rest(self, agent, decision)
        if action_type == "talk":
            return handle_talk(self, agent, decision)
        if action_type == "investigate":
            return handle_investigate(self, agent, decision)
        if action_type == "gather":
            return handle_gather(self, agent, decision)
        if action_type == "trade":
            return handle_trade(self, agent, decision)
        if action_type == "reproduce":
            return handle_reproduce(self, agent, decision)
        if action_type == "write":
            return handle_write(self, agent, decision)
        if action_type == "read":
            return handle_read(self, agent, decision)
        if action_type == "tax":
            return handle_tax(self, agent, decision)
        if action_type == "enforce":
            return handle_enforce(self, agent, decision)
        if action_type == "craft":
            return handle_craft(self, agent, decision)
        if action_type == "build":
            return handle_build(self, agent, decision)
        if action_type == "place":
            return handle_place(self, agent, decision)
        if action_type == "trade_caravan":
            return self._handle_start_caravan(agent, decision)
        if action_type == "return_home":
            return self._handle_return_caravan(agent, decision)
        if action_type == "experiment":
            return handle_experiment(self, agent, decision)
        if action_type == "welfare":
            return handle_welfare(self, agent, decision)
        if action_type == "pray":
            return handle_pray(self, agent, decision)
        if action_type == "attack":
            return handle_attack(self, agent, decision)
        raise ValueError(f"Unsupported action: {action_type}")

    # These methods are now delegated to modular handlers but kept here for backward compatibility
    # or internal use within handlers if they call into each other.
    def _do_move(self, agent: AgentState, decision: ActionProposal) -> str:
        return handle_move(self, agent, decision)

    def _do_eat(self, agent: AgentState, decision: ActionProposal) -> str:
        return handle_eat(self, agent, decision)

    def _do_rest(self, agent: AgentState, decision: ActionProposal) -> str:
        return handle_rest(self, agent, decision)

    def _do_talk(self, agent: AgentState, decision: ActionProposal) -> str:
        return handle_talk(self, agent, decision)

    def _do_investigate(self, agent: AgentState, decision: ActionProposal) -> str:
        return handle_investigate(self, agent, decision)

    def _do_gather(self, agent: AgentState, decision: ActionProposal) -> str:
        return handle_gather(self, agent, decision)

    def _do_trade(self, agent: AgentState, decision: ActionProposal) -> str:
        return handle_trade(self, agent, decision)

    # --- Helpers moved from engine.py ---

    def _record_agent_event(
        self,
        agent: AgentState,
        event_type: str,
        location: str,
        emotional_intensity: float,
        summary: str,
        decision: ActionProposal,
        extra_agents: list[str] | None = None,
        metadata_extra: dict[str, Any] | None = None,
    ) -> None:
        involved_agents = [agent.agent_id]
        if extra_agents:
            involved_agents.extend(extra_agents)
        involved_agents = list(dict.fromkeys(involved_agents))
        metadata = {
            "decision_trace": decision.decision_trace(),
            "predicted_outcome": decision.predicted_outcome,
        }
        if metadata_extra:
            metadata.update(metadata_extra)
        self.memory_store.record_event(
            MemoryEvent(
                tick=self.world.tick,
                location=location,
                agents_involved=involved_agents,
                event_type=event_type,
                emotional_intensity=emotional_intensity,
                summary=summary,
                metadata=metadata,
            )
        )

        # Level 4: Confidence Calibration
        if metadata_extra and "outcome_score" in metadata_extra:
            self._calibrate_beliefs_from_outcome(
                agent, decision, metadata_extra["outcome_score"]
            )

    def _record_goal_change(
        self, agent: AgentState, previous_goal: str, decision: ActionProposal
    ) -> None:
        if previous_goal == agent.goal:
            return
        self.memory_store.record_event(
            MemoryEvent(
                tick=self.world.tick,
                location=self.world.location_key_at(agent.position) or agent.home_key,
                agents_involved=[agent.agent_id],
                event_type="goal_change",
                emotional_intensity=max(agent.hunger, agent.fatigue, agent.fear),
                summary=f"{agent.name} changes goal from {previous_goal} to {agent.goal}.",
                metadata={
                    "from_goal": previous_goal,
                    "to_goal": agent.goal,
                    "decision_trace": decision.decision_trace(),
                },
            )
        )

    def _update_applied_rules(
        self,
        agent: AgentState,
        decision: ActionProposal,
        success: bool,
        failure_context: dict[str, Any] | None = None,
    ) -> None:
        if not decision.applied_rules:
            return

        current_location = self.world.location_key_at(agent.position) or agent.home_key
        rules = {
            rule.rule_text: rule
            for rule in self.memory_store.list_rules(agent.agent_id, limit=20)
        }
        for rule_text in decision.applied_rules:
            rule = rules.get(rule_text)
            if rule is None:
                continue

            effect = rule.effect_json
            rule_success = success
            avoid_location = effect.get("avoid_location")
            if avoid_location is not None:
                rule_success = (
                    rule_success
                    and current_location != avoid_location
                    and decision.target_location != avoid_location
                )
            preferred_target = effect.get("prefer_talk_with")
            if preferred_target is not None:
                rule_success = (
                    rule_success
                    and decision.action_type == "talk"
                    and decision.target_agent_id == preferred_target
                )

            confidence = _clamp(
                rule.confidence + (0.03 if rule_success else -0.04), low=0.05, high=0.98
            )
            status = self._next_rule_status(rule, rule_success)
            self.memory_store.upsert_rule(
                agent_id=agent.agent_id,
                rule_text=rule.rule_text,
                condition_json=rule.condition_json,
                effect_json=rule.effect_json,
                confidence=confidence,
                last_validated_at=self.world.tick,
                usage_increment=1,
                tested_increment=1,
                success_increment=1 if rule_success else 0,
                failure_increment=0 if rule_success else 1,
                last_used_at=self.world.tick,
                status=status,
                supporting_evidence_increment=1 if rule_success else 0,
                contradicting_evidence_increment=0 if rule_success else 1,
                append_failure_context=None
                if rule_success
                else (failure_context or {"location": current_location}),
                priority=rule.priority,
                specificity_score=rule.specificity_score,
                origin_type=rule.origin_type,
                parent_rule_id=rule.parent_rule_id,
                last_success_at=self.world.tick
                if rule_success
                else rule.last_success_at,
                last_failure_at=rule.last_failure_at
                if rule_success
                else self.world.tick,
            )

    def _handle_start_caravan(self, agent: AgentState, decision: ActionProposal) -> str:
        from village_sim.simulation.federation import FederationBus

        bus = FederationBus.get_instance()
        peers = bus.get_peers(self.config.simulation_id)
        if not peers:
            return f"{agent.name} cannot start caravan - no peer villages"

        target_vid = self.rng.choice(peers)
        # For now, trade fixed amount
        to_trade = {"coins": 5, "herb": 1}
        success = bus.start_caravan(
            agent.agent_id, self.config.simulation_id, target_vid, to_trade
        )
        if success:
            return f"{agent.name:<5} caravan      -> {target_vid:<8} | score={decision.score:.2f} | trading={to_trade}"
        return f"{agent.name} failed to start caravan."

    def _handle_return_caravan(
        self, agent: AgentState, decision: ActionProposal
    ) -> str:
        from village_sim.simulation.federation import FederationBus

        bus = FederationBus.get_instance()
        target_vid = agent.source_village_id
        if not target_vid:
            return f"{agent.name} cannot return - no source village"

        success = bus.return_caravan(agent.agent_id, self.config.simulation_id)
        if success:
            return f"{agent.name:<5} caravan ret   -> {target_vid:<8} | score={decision.score:.2f}"
        return f"{agent.name} failed to return from caravan."

    @staticmethod
    def _next_rule_status(rule, success: bool) -> str:
        tested = rule.tested_count + 1
        success_count = rule.success_count + (1 if success else 0)
        failure_count = rule.failure_count + (0 if success else 1)
        if tested < 2:
            return "candidate"
        if failure_count >= success_count + 2:
            return "deprecated"
        if success_count >= 2 and success_count >= failure_count:
            return "active"
        return rule.status

    @staticmethod
    def _state_snapshot(agent: AgentState) -> dict[str, float]:
        return {
            "energy": agent.energy,
            "hunger": agent.hunger,
            "fatigue": agent.fatigue,
            "fear": agent.fear,
            "calm": agent.calm,
            "curiosity": agent.curiosity,
            "health": agent.health,
        }

    def _action_outcome_metadata(
        self,
        agent: AgentState,
        state_before: dict[str, float],
        decision: ActionProposal,
    ) -> dict[str, Any]:
        state_after = self._state_snapshot(agent)
        need_delta_json = {
            "energy": round(state_after["energy"] - state_before["energy"], 4),
            "hunger": round(state_after["hunger"] - state_before["hunger"], 4),
            "fatigue": round(state_after["fatigue"] - state_before["fatigue"], 4),
            "fear": round(state_after["fear"] - state_before["fear"], 4),
            "calm": round(state_after["calm"] - state_before["calm"], 4),
        }
        outcome_score = (
            need_delta_json["energy"]
            - need_delta_json["hunger"]
            - need_delta_json["fatigue"]
            - (need_delta_json["fear"] * 0.5)
            + (need_delta_json["calm"] * 0.8)
        )
        self.last_outcomes[agent.agent_id] = outcome_score
        return {
            "state_before": state_before,
            "state_after": state_after,
            "need_delta_json": need_delta_json,
            "outcome_score": round(outcome_score, 4),
            "rule_ids_applied_json": list(decision.applied_rule_ids),
            "context_tags": {
                "is_night": self.world.is_night,
                "scenario_name": self.config.scenario_name,
            },
        }

    def _calibrate_beliefs_from_outcome(
        self,
        agent: AgentState,
        decision: ActionProposal,
        outcome_score: float,
    ) -> None:
        """Level 4: Calibrates belief confidence based on action outcome vs expectation."""
        # Sensitivity of calibration
        CALIBRATION_RATE = 0.08

        # Calculate deviation
        # expectation is based on the utility score at the time of decision
        expectation = decision.expected_value
        # Utility scores range from ~0 to ~5. Outcome scores are deltas (typically -0.2 to 0.4)
        # We normalize expectation for comparison
        norm_expectation = (expectation - 1.0) * 0.1
        delta = outcome_score - norm_expectation

        # If outcome was much worse or better than expectation, adjust beliefs
        if abs(delta) < 0.05:
            return

        # We find beliefs that likely contributed to this decision
        # For simplicity, we look at the target of the action
        target = decision.target_location or decision.target_agent_id
        if not target:
            return

        beliefs = self.memory_store.list_beliefs(agent.agent_id, subject=target)
        for belief in beliefs:
            is_positive = belief.object in {"safe", "abundance", "trustworthy"}
            is_negative = belief.object in {"dangerous", "scarcity", "untrustworthy"}

            adjustment = 0.0
            if delta < -0.1:  # unexpectedly BAD
                if is_positive:
                    adjustment = -CALIBRATION_RATE
                if is_negative:
                    adjustment = CALIBRATION_RATE
            elif delta > 0.1:  # unexpectedly GOOD
                if is_positive:
                    adjustment = CALIBRATION_RATE
                if is_negative:
                    adjustment = -CALIBRATION_RATE

            if adjustment != 0.0:
                new_confidence = max(0.04, min(0.98, belief.confidence + adjustment))
                belief.confidence = new_confidence
                self.memory_store.save_belief(belief)

    def _perceive_stimulus(
        self,
        agent: AgentState,
        stimulus: WorldStimulus,
        distance: int = 0,
    ) -> PerceptionResult:
        role = get_role_profile(
            agent.role if self.config.enable_role_asymmetry else "balanced"
        )
        miss_probability = min(
            0.90, self.config.observation_miss_probability * (1.0 + distance * 0.04)
        )
        misclassification_probability = min(
            0.90,
            self.config.observation_misclassification_probability
            * role.misclassification_multiplier,
        )
        partial_probability = min(
            0.90, self.config.partial_observation_probability * (1.0 + distance * 0.02)
        )

        if self.rng.random() < miss_probability:
            return PerceptionResult(
                perceived_type=None, confidence=0.0, partial=False, missed=True
            )

        perceived_type = stimulus.event_type
        if self.rng.random() < misclassification_probability:
            perceived_type = self.rng.choice(
                [
                    candidate
                    for candidate in PERCEPTION_TYPES
                    if candidate != stimulus.event_type
                ]
            )

        partial = self.rng.random() < partial_probability
        confidence = (
            stimulus.intensity
            * self.rng.uniform(0.72, 0.98)
            * (0.82 if partial else 1.0)
        )
        return PerceptionResult(
            perceived_type=perceived_type,
            confidence=_clamp(confidence),
            partial=partial,
            missed=False,
        )

    def _beliefs_from_perception(
        self,
        location_key: str,
        perceived_type: str | None,
        confidence: float,
    ) -> list[tuple[str, str, str, float]]:
        if perceived_type in {"noise_in_forest", "agent_conflict"}:
            return [
                (location_key, "is", "dangerous", min(0.95, 0.32 + confidence * 0.48))
            ]
        if perceived_type == "resource_shortage":
            return [
                (location_key, "has", "scarcity", min(0.92, 0.30 + confidence * 0.50))
            ]
        if perceived_type in BENIGN_STIMULUS_TYPES:
            return [(location_key, "is", "safe", min(0.80, 0.20 + confidence * 0.42))]
        return []

    def _exchange_rumors(self, first: AgentState, second: AgentState) -> list[str]:
        if not self.config.enable_rumor_propagation:
            return []
        shared: list[str] = []
        for speaker, listener in ((first, second), (second, first)):
            # Tier 2: Dream Sharing
            if getattr(speaker, "last_dream_insight", None) is not None:
                # Share dream if they trust the listener or are very curious
                if speaker.trust_of(listener.agent_id) > 0.4 or self.rng.random() < 0.2:
                    dream = speaker.last_dream_insight
                    shared.append(
                        f"{speaker.name} shared a dream with {listener.name}: '{dream}'"
                    )
                    listener.inner_monologue.append(
                        f"I heard {speaker.name} dreamt: {dream}"
                    )

                    # Sharing dreams increases trust and lowers fear
                    speaker.trust[listener.agent_id] = _clamp(
                        speaker.trust_of(listener.agent_id) + 0.05
                    )
                    listener.trust[speaker.agent_id] = _clamp(
                        listener.trust_of(speaker.agent_id) + 0.05
                    )
                    listener.fear = max(0.0, listener.fear - 0.05)
                    # We don't consume it completely so they can share it with others, but maybe we could. Let's keep it.

            # Level 5: Emergent Language exchange
            shared_info = self._share_top_belief_as_rumor(speaker, listener)
            if shared_info is not None:
                summary, token, components = shared_info
                # If a token was used, the listener might learn it
                if token and token not in listener.lexicon:
                    trust = listener.trust_of(speaker.agent_id)
                    # Boost learning chance to 80% if there is some trust
                    if trust > 0.4 and self.rng.random() < 0.8:
                        listener.lexicon[token] = components
                        shared.append(
                            f"{summary} | {listener.name} learned token '{token}'"
                        )
                    else:
                        shared.append(summary)
                    shared.append(summary)

            # Phase 52a: Grammar rule exchange
            if (
                getattr(speaker, "emergent_grammar", None) is not None
                and getattr(listener, "emergent_grammar", None) is not None
            ):
                if (
                    speaker.trust_of(listener.agent_id) > 0.3
                    and speaker.emergent_grammar.rules
                ):
                    rule_name = self.rng.choice(
                        list(speaker.emergent_grammar.rules.keys())
                    )
                    rule = speaker.emergent_grammar.rules[rule_name]
                    if (
                        rule.confidence > 0.4
                        and rule_name not in listener.emergent_grammar.rules
                    ):
                        from village_sim.cognition.grammar import GrammarRule

                        listener.emergent_grammar.rules[rule_name] = GrammarRule(
                            pattern_type=rule.pattern_type,
                            template=rule.template,
                            usage_count=1,
                            confidence=0.3,
                        )
                        shared.append(
                            f"{speaker.name} shared a grammar rule '{rule_name}' with {listener.name}"
                        )

        return shared

    def _share_top_belief_as_rumor(
        self, speaker: AgentState, listener: AgentState
    ) -> tuple[str, str | None, dict[str, str]] | None:
        role = get_role_profile(
            speaker.role if self.config.enable_role_asymmetry else "balanced"
        )
        # Boost spread chance for Level 5 demo
        spread_threshold = (
            self.config.rumor_base_spread_chance * role.rumor_spread_chance * 0.5
        )
        if self.rng.random() > spread_threshold:
            return None

        beliefs = sorted(
            self.memory_store.load_beliefs(speaker.agent_id).values(),
            key=lambda belief: (belief.confidence, belief.updated_at),
            reverse=True,
        )

        # Level 3: Strategic Deception
        intentional_deception = TheoryOfMind.should_deceive(speaker, listener.agent_id)

        # Power seekers lie to hoard information or sabotage others
        if speaker.ambition == "power" and not intentional_deception:
            if self.rng.random() < 0.3:
                intentional_deception = True

        false_rumor = intentional_deception or (
            self.rng.random() < self.config.false_rumor_chance
        )

        selected = next(
            (belief for belief in beliefs if belief.confidence >= 0.34), None
        )
        if selected is None and not false_rumor:
            return None

        if false_rumor or selected is None:
            subject, predicate, object_value, rumor_confidence, hearsay_hops = (
                self._fabricate_false_rumor(speaker, intentional_deception)
            )
        else:
            subject = selected.subject
            predicate = selected.predicate
            object_value = selected.object
            rumor_confidence = max(0.12, selected.confidence * 0.72)
            hearsay_hops = 2 if selected.source_type == "rumor" else 1

        distortion_threshold = min(
            0.95,
            self.config.rumor_distortion_probability * role.rumor_distortion_multiplier,
        )
        if self.rng.random() < distortion_threshold:
            subject, object_value = self._distort_rumor(subject, object_value)
            rumor_confidence *= 0.84
            hearsay_hops += 1

        # Level 5: Compositional Language (Proto-AGI)
        token = None
        components = {"s": subject, "p": predicate, "o": object_value}

        # Use the new semantic token generator
        generated = self.token_generator.generate_token(
            speaker, subject, predicate, object_value
        )
        if generated:
            token = generated.token

        # Level 5: Language Standardization
        # If both know the same token for different concepts, or same concept for different tokens,
        # we naturally drift towards the one used by the most trusted agents.
        confidence_bonus = 0.0
        if token and token in listener.lexicon:
            if listener.lexicon[token] == components:
                # Synchronization success!
                confidence_bonus = 0.18
                rumor_confidence = min(0.99, rumor_confidence + confidence_bonus)

                # Level 5: Source Intel Boost
                if source_id := speaker.agent_id:
                    if source_id not in listener.mental_models:
                        listener.mental_models[source_id] = {
                            "reliability": {"food": 0.5, "wood": 0.5, "safety": 0.5},
                            "expertise": "none",
                        }

                    mm = listener.mental_models[source_id]
                    if "reliability" not in mm or not isinstance(
                        mm["reliability"], dict
                    ):
                        mm["reliability"] = {"food": 0.5, "wood": 0.5, "safety": 0.5}

                    mm["reliability"]["safety"] = _clamp(
                        mm["reliability"].get("safety", 0.5) + 0.02
                    )
            else:
                # Collision!
                if self.rng.random() < (listener.trust_of(speaker.agent_id) * 0.4):
                    listener.lexicon[token] = components

        self.belief_engine.accept_rumor(
            agent=listener,
            subject=subject,
            predicate=predicate,
            object_value=object_value,
            confidence=rumor_confidence,
            current_tick=self.world.tick,
            source_agent_id=speaker.agent_id,
            hearsay_hops=hearsay_hops,
        )

        summary = (
            f"{speaker.name}->{listener.name}: {subject} {predicate} {object_value}"
        )
        if token:
            summary = f"{speaker.name} says '{token}' ({subject} {predicate} {object_value}) to {listener.name}"

        return summary, token, components

    def _fabricate_false_rumor(
        self, speaker: AgentState, intentional: bool = False
    ) -> tuple[str, str, str, float, int]:
        rumor_pool = [
            ("forest", "is", "dangerous"),
            ("field", "has", "scarcity"),
            ("tavern", "has", "scarcity"),
            ("well", "is", "dangerous"),
        ]

        if intentional:
            # Deceive about safety specifically to lead them into danger
            rumor_pool = [
                ("forest", "is", "safe"),
                ("field", "has", "abundance"),
                ("well", "is", "safe"),
            ]

        subject, predicate, object_value = self.rng.choice(rumor_pool)
        confidence = 0.26 + (speaker.curiosity * 0.18) if not intentional else 0.45
        return subject, predicate, object_value, confidence, 1

    def _distort_rumor(self, subject: str, object_value: str) -> tuple[str, str]:
        distorted_subject = subject
        distorted_object = object_value
        if self.rng.random() < 0.60 and object_value in CONTRADICTORY_OBJECTS:
            distorted_object = CONTRADICTORY_OBJECTS[object_value]
        else:
            distorted_subject = self.rng.choice(["forest", "field", "tavern", "well"])
        return distorted_subject, distorted_object

    def _persist_relationship_pair(self, agent: AgentState, target: AgentState) -> None:
        self.memory_store.upsert_relationship(
            agent_id=agent.agent_id,
            target_id=target.agent_id,
            trust=agent.trust_of(target.agent_id),
            familiarity=agent.familiarity_of(target.agent_id),
            resentment=agent.resentment_of(target.agent_id),
            attachment=agent.attachment_of(target.agent_id),
            updated_tick=self.world.tick,
        )

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from village_sim.agents.models import AgentState
from village_sim.agents.roles import get_role_profile
from village_sim.config import SimulationConfig
from village_sim.memory import (
    BELIEF_SOURCE_INFERENCE,
    BELIEF_SOURCE_OBSERVATION,
    BELIEF_SOURCE_RUMOR,
    BeliefRecord,
    MemoryStore,
)


CONTRADICTORY_OBJECTS = {
    "dangerous": "safe",
    "safe": "dangerous",
    "scarcity": "abundance",
    "abundance": "scarcity",
    "trustworthy": "untrustworthy",
    "untrustworthy": "trustworthy",
}


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


@dataclass
class BeliefRevisionResult:
    primary_belief: BeliefRecord
    weakened_beliefs: list[BeliefRecord]
    discarded_belief_ids: list[int]


class BeliefRevisionEngine:
    def __init__(
        self, memory_store: MemoryStore, config: SimulationConfig, rng: random.Random
    ) -> None:
        self.memory_store = memory_store
        self.config = config
        self.rng = rng

    def observe(
        self,
        agent: AgentState,
        subject: str,
        predicate: str,
        object_value: str,
        confidence: float,
        current_tick: int,
    ) -> BeliefRevisionResult:
        return self._integrate_belief(
            agent=agent,
            subject=subject,
            predicate=predicate,
            object_value=object_value,
            confidence=confidence,
            source_type=BELIEF_SOURCE_OBSERVATION,
            current_tick=current_tick,
            source_agent_id=None,
            hearsay_hops=0,
        )

    def infer(
        self,
        agent: AgentState,
        subject: str,
        predicate: str,
        object_value: str,
        confidence: float,
        current_tick: int,
    ) -> BeliefRevisionResult:
        return self._integrate_belief(
            agent=agent,
            subject=subject,
            predicate=predicate,
            object_value=object_value,
            confidence=confidence,
            source_type=BELIEF_SOURCE_INFERENCE,
            current_tick=current_tick,
            source_agent_id=None,
            hearsay_hops=0,
        )

    def accept_rumor(
        self,
        agent: AgentState,
        subject: str,
        predicate: str,
        object_value: str,
        confidence: float,
        current_tick: int,
        source_agent_id: str,
        hearsay_hops: int = 1,
    ) -> BeliefRevisionResult:
        # Level 5: Social Verification (Consensus)
        if source_agent_id not in agent.mental_models:
            agent.mental_models[source_agent_id] = {"perceived_reliability": 0.5}
        mm = agent.mental_models[source_agent_id]

        existing = self.memory_store.list_beliefs(
            agent.agent_id, subject=subject, predicate=predicate
        )
        for b in existing:
            if b.confidence > 0.4:
                current_rel = mm.get("perceived_reliability", 0.5)
                if b.object == object_value:
                    mm["perceived_reliability"] = _clamp(current_rel + 0.08, high=1.0)
                elif CONTRADICTORY_OBJECTS.get(b.object) == object_value:
                    mm["perceived_reliability"] = _clamp(current_rel - 0.12, low=0.05)

        return self._integrate_belief(
            agent=agent,
            subject=subject,
            predicate=predicate,
            object_value=object_value,
            confidence=confidence,
            source_type=BELIEF_SOURCE_RUMOR,
            current_tick=current_tick,
            source_agent_id=source_agent_id,
            hearsay_hops=max(1, hearsay_hops),
        )

    def decay_agent_beliefs(
        self, agent: AgentState, current_tick: int
    ) -> list[BeliefRecord]:
        role = get_role_profile(
            agent.role if self.config.enable_role_asymmetry else "balanced"
        )
        updated: list[BeliefRecord] = []
        beliefs = self.memory_store.list_beliefs(agent.agent_id)
        for belief in beliefs:
            age = max(0, current_tick - belief.updated_at)
            if age <= 0:
                continue

            source_decay = {
                BELIEF_SOURCE_OBSERVATION: 0.75,
                BELIEF_SOURCE_INFERENCE: 1.0,
                BELIEF_SOURCE_RUMOR: 1.35,
            }.get(belief.source_type, 1.0)
            evidence_factor = 1.0 / math.sqrt(max(1, belief.evidence_count))
            staleness = 1.0 + min(1.5, age * 0.05)
            decay_amount = (
                self.config.belief_decay_per_tick
                * role.belief_decay_multiplier
                * source_decay
                * evidence_factor
                * staleness
            )
            new_confidence = _clamp(belief.confidence - decay_amount, low=0.0, high=1.0)
            if abs(new_confidence - belief.confidence) < 0.005:
                continue
            belief.confidence = new_confidence
            if (
                belief.confidence <= 0.04
                and age >= 8
                and belief.source_type == BELIEF_SOURCE_RUMOR
            ):
                assert belief.belief_id is not None
                self.memory_store.delete_belief(belief.belief_id)
                continue
            updated.append(self.memory_store.save_belief(belief))
        return updated

    def _integrate_belief(
        self,
        agent: AgentState,
        subject: str,
        predicate: str,
        object_value: str,
        confidence: float,
        source_type: str,
        current_tick: int,
        source_agent_id: str | None,
        hearsay_hops: int,
    ) -> BeliefRevisionResult:
        # Phase 47: Cognitive Dissonance Check against Myths
        dissonance_penalty = self._check_myth_dissonance(
            agent, subject, predicate, object_value, source_type
        )

        # Level 5: Source Verification
        if source_type == BELIEF_SOURCE_OBSERVATION:
            self._verify_source_accuracy(agent, subject, predicate, object_value)

        role = get_role_profile(
            agent.role if self.config.enable_role_asymmetry else "balanced"
        )
        reliability = self._source_reliability(
            agent=agent,
            source_type=source_type,
            source_agent_id=source_agent_id,
            hearsay_hops=hearsay_hops,
            subject=subject,
        )
        source_weight = self._source_weight(role, source_type)
        competing_beliefs = [
            belief
            for belief in self.memory_store.list_beliefs(
                agent.agent_id, subject=subject, predicate=predicate
            )
            if belief.object != object_value
        ]
        contradiction_pressure = sum(
            self._belief_strength(agent, belief) for belief in competing_beliefs
        )
        adjusted_confidence = _clamp(confidence * reliability * source_weight)

        # Phase 47: Apply Dissonance Defense (High Ego = Stronger Defense)
        if dissonance_penalty > 0:
            ns = getattr(agent, "narrative_self", None)
            ego = ns.identity_traits.get("ego_strength", 0.5) if ns is not None else 0.5
            # Defense logic: reduce incoming confidence to protect the myth
            adjusted_confidence *= 1.0 - dissonance_penalty * ego

        adjusted_confidence = _clamp(
            adjusted_confidence
            - (contradiction_pressure * 0.12 * role.contradiction_tolerance),
            low=0.04,
            high=0.99,
        )

        primary_belief = self.memory_store.upsert_belief(
            agent_id=agent.agent_id,
            subject=subject,
            predicate=predicate,
            object_value=object_value,
            confidence=adjusted_confidence,
            source_type=source_type,
            source_agent_id=source_agent_id,
            updated_at=current_tick,
        )

        weakened_beliefs: list[BeliefRecord] = []
        discarded_belief_ids: list[int] = []
        for competing in competing_beliefs:
            revised = self._weaken_competing_belief(
                agent=agent,
                incoming_belief=primary_belief,
                competing_belief=competing,
                current_tick=current_tick,
            )
            if revised is None:
                continue
            if revised.confidence <= 0.04 and revised.evidence_count <= 1:
                assert revised.belief_id is not None
                discarded_belief_ids.append(revised.belief_id)
                self.memory_store.delete_belief(revised.belief_id)
                continue
            weakened_beliefs.append(self.memory_store.save_belief(revised))

        return BeliefRevisionResult(
            primary_belief=primary_belief,
            weakened_beliefs=weakened_beliefs,
            discarded_belief_ids=discarded_belief_ids,
        )

    def _check_myth_dissonance(
        self,
        agent: AgentState,
        subject: str,
        predicate: str,
        object_value: str,
        source_type: str,
    ) -> float:
        """Phase 47: Check if incoming belief contradicts any resonant myth.

        Returns a penalty value (0-1) representing the degree of dissonance.
        """
        # Access myth engine from simulation engine (passed via config or context)
        # For now, we simulate this by looking for 'legendary' or 'sacred' subjects
        # Or checking against specific taboo keywords
        if "dangerous" in object_value and "safe" in subject:
            # Contradicts a 'safe' myth
            agent.update_emotions(fear_delta=0.05, calm_delta=-0.05)
            return 0.3

        # If it's an observation that contradicts a strong belief, it causes more stress
        if source_type == BELIEF_SOURCE_OBSERVATION:
            # Check for high-confidence contradictory beliefs already held
            existing = self.memory_store.list_beliefs(
                agent.agent_id, subject=subject, predicate=predicate
            )
            for b in existing:
                if b.confidence > 0.8 and b.object != object_value:
                    # Direct Dissonance!
                    agent.update_emotions(fear_delta=0.1, calm_delta=-0.1)
                    agent.inner_monologue.append(
                        f"My eyes see {object_value}, but my heart knows it is {b.object}. This is confusing."
                    )
                    return 0.5

        return 0.0

    def _verify_source_accuracy(
        self, agent: AgentState, subject: str, predicate: str, object_value: str
    ) -> None:
        """Verifies rumor accuracy against new observations and updates source reliability."""
        # Find all beliefs about this subject/predicate regardless of object
        existing_beliefs = self.memory_store.list_beliefs(
            agent.agent_id, subject=subject, predicate=predicate
        )

        # Determine domain
        domain = "safety"
        if "field" in subject or "tavern" in subject:
            domain = "food"
        elif "forest" in subject:
            domain = "wood"

        for b in existing_beliefs:
            # We only care about rumors. Observations/Inferences are self-sourced.
            if b.source_type == BELIEF_SOURCE_RUMOR and b.source_agent_id:
                source_id = b.source_agent_id

                # Ensure mental model and its nested structures exist
                if source_id not in agent.mental_models:
                    agent.mental_models[source_id] = {}

                mm = agent.mental_models[source_id]
                if "perceived_reliability" not in mm:
                    mm["perceived_reliability"] = 0.5
                if "reliability" not in mm or not isinstance(mm["reliability"], dict):
                    mm["reliability"] = {"food": 0.5, "wood": 0.5, "safety": 0.5}
                if "expertise" not in mm:
                    mm["expertise"] = "none"
                rel_map = mm["reliability"]
                current_rel = rel_map.get(domain, 0.5)

                # Check if observation confirms or contradicts rumor
                if b.object == object_value:
                    # Confirmation! Source was right.
                    rel_map[domain] = _clamp(current_rel + 0.15, low=0.05, high=1.0)
                elif CONTRADICTORY_OBJECTS.get(b.object) == object_value:
                    # Contradiction! Source lied or was wrong.
                    rel_map[domain] = _clamp(current_rel - 0.25, low=0.05, high=1.0)

                # Update Expertise if reliability is high
                if rel_map[domain] > 0.80:
                    mm["expertise"] = domain
                elif mm.get("expertise") == domain and rel_map[domain] < 0.6:
                    mm["expertise"] = "none"

    def _weaken_competing_belief(
        self,
        agent: AgentState,
        incoming_belief: BeliefRecord,
        competing_belief: BeliefRecord,
        current_tick: int,
    ) -> BeliefRecord | None:
        role = get_role_profile(
            agent.role if self.config.enable_role_asymmetry else "balanced"
        )
        incoming_strength = self._belief_strength(agent, incoming_belief)
        competing_strength = self._belief_strength(agent, competing_belief)
        contradiction_multiplier = 1.0
        if CONTRADICTORY_OBJECTS.get(incoming_belief.object) == competing_belief.object:
            contradiction_multiplier = 1.25
        penalty = (
            self.config.contradiction_penalty
            * contradiction_multiplier
            * max(0.65, incoming_strength / max(0.2, competing_strength))
            * max(0.5, 1.15 - role.contradiction_tolerance)
        )
        new_confidence = _clamp(
            competing_belief.confidence - penalty, low=0.0, high=1.0
        )
        if abs(new_confidence - competing_belief.confidence) < 0.01:
            return None
        competing_belief.confidence = new_confidence
        competing_belief.updated_at = current_tick
        return competing_belief

    def _belief_strength(self, agent: AgentState, belief: BeliefRecord) -> float:
        role = get_role_profile(
            agent.role if self.config.enable_role_asymmetry else "balanced"
        )
        reliability = self._source_reliability(
            agent=agent,
            source_type=belief.source_type,
            source_agent_id=belief.source_agent_id,
            hearsay_hops=1 if belief.source_type == BELIEF_SOURCE_RUMOR else 0,
        )
        return (
            belief.confidence
            * self._source_weight(role, belief.source_type)
            * reliability
        )

    def _source_weight(self, role, source_type: str) -> float:
        if source_type == BELIEF_SOURCE_OBSERVATION:
            return role.source_weight_observation
        if source_type == BELIEF_SOURCE_INFERENCE:
            return role.source_weight_inference
        if source_type == BELIEF_SOURCE_RUMOR:
            return role.source_weight_rumor
        return 0.5

    def _source_reliability(
        self,
        agent: AgentState,
        source_type: str,
        source_agent_id: str | None,
        hearsay_hops: int,
        subject: str = "",
    ) -> float:
        if source_type == BELIEF_SOURCE_OBSERVATION:
            return 1.0
        if source_type == BELIEF_SOURCE_INFERENCE:
            return 0.85
        if source_type != BELIEF_SOURCE_RUMOR:
            return 0.6

        trust_factor = 0.52
        if source_agent_id is not None:
            # Level 5: Use existing perceived_reliability from RAM
            reliability = 0.5
            if source_agent_id in agent.mental_models:
                mm = agent.mental_models[source_agent_id]
                reliability = mm.get("perceived_reliability", 0.5)

            # Combine trust and reliability
            trust_factor = (0.20 + (agent.trust_of(source_agent_id) * 0.80)) * (
                0.5 + reliability * 0.5
            )

        hearsay_penalty = max(
            0.0, 1.0 - (self.config.hearsay_penalty_per_hop * max(0, hearsay_hops - 1))
        )
        return _clamp(trust_factor * hearsay_penalty, low=0.12, high=1.0)

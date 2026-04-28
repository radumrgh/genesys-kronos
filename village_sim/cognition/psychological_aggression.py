from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from village_sim.agents.models import AgentState


class PsychologicalAggressionEngine:
    """Engine for psychological aggression: gaslighting and bullying.

    Gaslighting manipulates the target's beliefs via false causal attribution.
    Bullying attacks the target's ego through repeated negative social events.
    """

    BULLYING_REPEAT_THRESHOLD = 3
    EGO_DAMAGE_PER_BULLY = 0.08
    DESPAIR_BOOST_PER_BULLY = 0.12
    GASLIGHT_EGO_DAMAGE = 0.05

    @staticmethod
    def compute_vulnerability(target: AgentState) -> float:
        """How psychologically vulnerable is the target?

        Low ego + low calm + low social support = high vulnerability.
        """
        ego = getattr(target, "narrative_self", None)
        ego_strength = ego.identity_traits.get("ego_strength", 0.5) if ego else 0.5
        social_support = (
            sum(target.trust.values()) / max(len(target.trust), 1)
            if target.trust
            else 0.5
        )
        calm = target.calm
        vulnerability = (
            (1.0 - ego_strength) * 0.4
            + (1.0 - calm) * 0.3
            + (1.0 - social_support) * 0.3
        )
        return vulnerability

    @staticmethod
    def compute_bully_motivation(agent: AgentState) -> float:
        """How motivated is the agent to bully others?

        High anger + narcissistic ego (high ego_strength) + high total resentment.
        """
        ego = getattr(agent, "narrative_self", None)
        ego_strength = ego.identity_traits.get("ego_strength", 0.5) if ego else 0.5
        total_resentment = sum(agent.resentment.values())
        motivation = (
            agent.anger * 0.35
            + ego_strength * 0.25
            + min(total_resentment, 1.0) * 0.25
            + agent.violence_tendency * 0.15
        )
        return motivation

    @classmethod
    def attempt_gaslighting(
        cls,
        agent: AgentState,
        target: AgentState,
        belief_engine=None,
        tick: int = 0,
    ) -> bool:
        """Agent tries to insert a damaging belief into target's mind.

        Uses the target's trust in the agent as a vector.
        Returns True if the gaslighting was effective.
        """
        trust = target.trust_of(agent.agent_id)
        if trust < 0.3:
            return False  # Target doesn't believe the agent

        # The more the target trusts the agent, the more effective
        success_chance = trust * 0.6
        if success_chance < 0.3:
            return False

        # Damage ego via narrative
        ego = getattr(target, "narrative_self", None)
        if ego is not None:
            ego.add_event(
                tick=tick,
                event_type="gaslighting",
                interpretation=f"{agent.name} made me doubt my own competence",
                emotional_valence=-0.5,
                attribution={"agency": 0.1, "luck": 0.1},
            )

        # Insert false belief if belief engine available
        if belief_engine is not None:
            belief_engine.observe(
                agent=target,
                subject="self",
                predicate="is",
                object_value="incompetent",
                confidence=success_chance * 0.5,
                current_tick=tick,
            )

        # Direct ego damage
        target.despair = min(1.0, target.despair + cls.DESPAIR_BOOST_PER_BULLY * 0.5)
        return True

    @classmethod
    def attempt_bullying(
        cls,
        agent: AgentState,
        target: AgentState,
        tick: int = 0,
    ) -> bool:
        """Agent verbally attacks target, damaging ego and emotional state.

        Returns True if bullying occurred.
        """
        target.despair = min(1.0, target.despair + cls.DESPAIR_BOOST_PER_BULLY)
        target.anger = min(1.0, target.anger + 0.08)
        target.fear = min(1.0, target.fear + 0.05)

        # Narrative damage
        ego = getattr(target, "narrative_self", None)
        if ego is not None:
            ego.add_event(
                tick=tick,
                event_type="bullying",
                interpretation=f"{agent.name} mocked and demeaned me",
                emotional_valence=-0.6,
                attribution={"agency": 0.1, "luck": 0.2},
            )

        return True

    @classmethod
    def attempt_support(
        cls,
        agent: AgentState,
        target: AgentState,
        tick: int = 0,
    ) -> None:
        """Supportive talk that heals ego and emotional state."""
        target.despair = max(0.0, target.despair - 0.08)
        target.calm = min(1.0, target.calm + 0.05)
        target.fear = max(0.0, target.fear - 0.03)

        ego = getattr(target, "narrative_self", None)
        if ego is not None:
            ego.add_event(
                tick=tick,
                event_type="support",
                interpretation=f"{agent.name} encouraged and validated me",
                emotional_valence=+0.4,
                attribution={"agency": 0.6, "luck": 0.5},
            )

    @classmethod
    def is_repeated_bullying(
        cls,
        target: AgentState,
        bully_id: str,
        lookback: int = 20,
    ) -> bool:
        """Check if target has been bullied repeatedly by the same agent."""
        ego = getattr(target, "narrative_self", None)
        if ego is None:
            return False
        recent_events = [
            e
            for e in ego.events[-lookback:]
            if e.event_type in ("bullying", "gaslighting")
        ]
        count = sum(1 for e in recent_events if bully_id in e.interpretation)
        return count >= cls.BULLYING_REPEAT_THRESHOLD

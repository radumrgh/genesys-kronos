from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from village_sim.agents.models import AgentState


class SuicideEngine:
    """Engine for suicidal ideation, execution, and social contagion.

    Suicide is the physical manifestation of narrative death — the final act
    of an agent whose mental model has suffered total collapse.
    """

    SUICIDE_BASE_RATE = 0.15
    SUICIDE_THRESHOLD = 0.55
    IDEATION_DELAY_MIN = 1
    IDEATION_DELAY_MAX = 5
    FEAR_SPIKE_ATTACHMENT_HIGH = 0.5
    FEAR_SPIKE_ATTACHMENT_LOW = 0.3
    DESPAIR_SPIKE = 0.4
    GRIEF_SPIKE = 0.7
    CASCADE_EGO_PENALTY = 0.10
    INTERVENTION_DESPAIR_RECOVERY = 0.15
    INTERVENTION_CALM_BOOST = 0.10
    INTERVENTION_EGO_RECOVERY = 0.15

    @classmethod
    def evaluate_suicidal_intent(cls, agent: AgentState) -> float:
        """Return probability (0-1) that agent will develop suicidal ideation."""
        ns = getattr(agent, "narrative_self", None)
        if ns is None:
            return 0.0

        narrative_death = ns.identity_traits.get("narrative_death", 0.0)
        is_in_crisis = ns.identity_traits.get("is_in_crisis", 0.0)
        ego = ns.identity_traits.get("ego_strength", 0.5)

        # Immediate intent if narrative death has occurred
        if narrative_death > 0.5:
            return 1.0

        # Crisis + despair + grief + low ego
        if (
            is_in_crisis > 0.5
            and agent.despair > 0.85
            and agent.grief > 0.7
            and ego < 0.1
        ):
            social_support = cls._compute_social_support(agent)
            probability = (
                is_in_crisis
                * agent.despair
                * agent.grief
                * (1.0 - social_support)
                * cls.SUICIDE_BASE_RATE
            )
            return min(1.0, probability)

        return 0.0

    @classmethod
    def _compute_social_support(cls, agent: AgentState) -> float:
        avg_trust = (
            sum(agent.trust.values()) / max(len(agent.trust), 1) if agent.trust else 0.5
        )
        avg_attachment = (
            sum(agent.attachment.values()) / max(len(agent.attachment), 1)
            if agent.attachment
            else 0.5
        )
        return avg_trust * 0.3 + avg_attachment * 0.5

    @classmethod
    def should_enter_ideation(cls, agent: AgentState) -> bool:
        return cls.evaluate_suicidal_intent(agent) > cls.SUICIDE_THRESHOLD

    @classmethod
    def enter_ideation(cls, agent: AgentState, tick: int) -> None:
        """Mark agent as in suicidal ideation state."""
        agent.suicidal_ideation = True
        agent.suicidal_ideation_start_tick = tick
        agent.curiosity = max(0.0, agent.curiosity - 0.3)
        agent.inner_monologue.append(
            "I see no point in continuing. The pain is unbearable."
        )

    @classmethod
    def tick_ideation(cls, agent: AgentState, tick: int) -> bool:
        """Progress ideation. Returns True if agent should execute suicide this tick."""
        if not agent.suicidal_ideation:
            return False
        # Withdrawal behavior
        agent.energy = max(0.0, agent.energy - 0.05)
        elapsed = tick - agent.suicidal_ideation_start_tick
        # Execute after random delay
        if elapsed >= cls.IDEATION_DELAY_MIN:
            execution_chance = (elapsed / cls.IDEATION_DELAY_MAX) * 0.5
            if execution_chance > 0.3:
                return True
        return False

    @classmethod
    def execute_suicide(
        cls, agent: AgentState, all_agents: list[AgentState], tick: int
    ) -> list[str]:
        """Execute suicide and return log lines."""
        agent.is_alive = False
        agent.goal = "dead"
        agent.experiences.append({"type": "suicide", "tick": tick})

        lines = [f"death       -> {agent.name:<8} | died by suicide"]

        # Fear spike in social network
        for other in all_agents:
            if other.agent_id == agent.agent_id or not other.is_alive:
                continue
            distance = abs(agent.position.x - other.position.x) + abs(
                agent.position.y - other.position.y
            )
            if distance > 5:
                continue

            attachment = other.attachment_of(agent.agent_id)
            if attachment > 0.4:
                other.fear = min(1.0, other.fear + cls.FEAR_SPIKE_ATTACHMENT_HIGH)
                other.despair = min(1.0, other.despair + cls.DESPAIR_SPIKE)
                other.grief = min(1.0, other.grief + cls.GRIEF_SPIKE)
            else:
                other.fear = min(1.0, other.fear + cls.FEAR_SPIKE_ATTACHMENT_LOW)
                other.calm = max(0.0, other.calm - 0.2)

            # Emotional contagion: agents already in crisis are at risk
            other_ns = getattr(other, "narrative_self", None)
            if (
                other_ns is not None
                and other_ns.identity_traits.get("is_in_crisis", 0.0) > 0.5
            ):
                other_ns.identity_traits["ego_strength"] = max(
                    0.0,
                    other_ns.identity_traits["ego_strength"] - cls.CASCADE_EGO_PENALTY,
                )
                lines.append(
                    f"suicide_cascade -> {other.name:<8} | ego damaged by contagion"
                )

        return lines

    @classmethod
    def attempt_intervention(cls, rescuer: AgentState, agent: AgentState) -> bool:
        """A rescuer attempts to prevent suicide. Returns True if effective."""
        if not agent.suicidal_ideation:
            return False
        attachment = rescuer.attachment_of(agent.agent_id)
        if attachment < 0.5:
            return False

        agent.despair = max(0.0, agent.despair - cls.INTERVENTION_DESPAIR_RECOVERY)
        agent.calm = min(1.0, agent.calm + cls.INTERVENTION_CALM_BOOST)
        agent.update_emotions(fear_delta=-0.05)

        ns = getattr(agent, "narrative_self", None)
        if ns is not None:
            ns.identity_traits["ego_strength"] = min(
                1.0,
                ns.identity_traits.get("ego_strength", 0.5)
                + cls.INTERVENTION_EGO_RECOVERY,
            )
            ns.add_event(
                tick=0,
                event_type="intervention",
                interpretation=f"{rescuer.name} reached out and helped me",
                emotional_valence=+0.5,
                attribution={"agency": 0.3, "luck": 0.6},
            )

        # Reduce ideation intensity; may cancel it if despair drops enough
        if agent.despair < 0.5 and agent.calm >= 0.4:
            agent.suicidal_ideation = False
            agent.suicidal_ideation_start_tick = -1
            agent.inner_monologue.append(
                f"{rescuer.name} gave me hope. I will hold on."
            )
            return True

        return False

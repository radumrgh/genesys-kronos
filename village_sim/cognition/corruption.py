from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from village_sim.agents.models import AgentState


class CorruptionEngine:
    """Emergent corruption system for agents with power roles.

    Corruption arises from the interaction of:
    - corruption_tendency (genetic/personality)
    - ego_strength (narcissistic entitlement)
    - opportunity (role with distributive power)
    - lack of internalized norms against dishonesty
    """

    CORRUPTION_THRESHOLD = 0.45
    AUDIT_DISCREPANCY_THRESHOLD = 0.30
    REPUTATION_PENALTY = 0.40

    @classmethod
    def evaluate_corruption_opportunity(cls, agent: AgentState) -> float:
        """Return probability (0-1) that agent will act corruptly given opportunity."""
        tendency = agent.corruption_tendency
        ego = getattr(agent, "narrative_self", None)
        ego_strength = ego.identity_traits.get("ego_strength", 0.5) if ego else 0.5

        # Internalized norms are a brake on corruption
        norm_brake = 0.0
        if "honesty" in getattr(agent, "internalized_norms", set()):
            norm_brake = 0.25
        if "fair_distribution" in getattr(agent, "internalized_norms", set()):
            norm_brake = max(norm_brake, 0.30)

        motivation = (
            tendency * 0.4
            + ego_strength * 0.2
            + (1.0 - sum(agent.trust.values()) / max(len(agent.trust), 1)) * 0.2
            - norm_brake
        )
        return max(0.0, min(1.0, motivation))

    @classmethod
    def should_act_corruptly(cls, agent: AgentState) -> bool:
        return cls.evaluate_corruption_opportunity(agent) > cls.CORRUPTION_THRESHOLD

    @classmethod
    def apply_favoritism(
        cls, elder: AgentState, citizens: list[AgentState]
    ) -> dict[str, float]:
        """Compute welfare distribution weights with possible favoritism.

        Returns {citizen_id: weight_multiplier} where >1.0 means favoritism.
        """
        if not cls.should_act_corruptly(elder):
            return {c.agent_id: 1.0 for c in citizens}

        weights = {}
        for c in citizens:
            attachment = elder.attachment_of(c.agent_id)
            trust = elder.trust_of(c.agent_id)
            # Family favoritism: high attachment + shared surname proxy
            same_family = elder.name.split()[0] == c.name.split()[0]
            family_bonus = 0.5 if same_family else 0.0
            weight = 1.0 + (attachment * 0.5) + (trust * 0.2) + family_bonus
            weights[c.agent_id] = weight
        return weights

    @classmethod
    def attempt_extortion(
        cls, guard: AgentState, citizen: AgentState, tick: int = 0
    ) -> bool:
        """Guard attempts to extort a citizen using intimidation.

        Returns True if extortion occurred.
        """
        if not cls.should_act_corruptly(guard):
            return False
        if guard.resentment_of(citizen.agent_id) < 0.3:
            return False

        # Citizen pays "tax" in fear
        citizen.fear = min(1.0, citizen.fear + 0.15)
        citizen.calm = max(0.0, citizen.calm - 0.10)
        citizen.resentment[guard.agent_id] = min(
            1.0, citizen.resentment.get(guard.agent_id, 0.0) + 0.20
        )
        guard.joy = min(1.0, guard.joy + 0.05)  # Sadistic pleasure
        return True

    @classmethod
    def detect_fraud_in_manuscript(cls, manuscript: dict, author: AgentState) -> bool:
        """Simple fraud detection: check if manuscript contains beliefs
        that the author couldn't reasonably hold (very low confidence).
        """
        if not cls.should_act_corruptly(author):
            return False
        beliefs = manuscript.get("beliefs", [])
        # Fraudulently inflated confidence
        suspicious = sum(1 for b in beliefs if b.get("c", 0.0) > 0.95)
        return suspicious >= 2

    @classmethod
    def audit_welfare_distribution(
        cls,
        elder: AgentState,
        distributions: dict[str, int],
        citizens: list[AgentState],
    ) -> list[str]:
        """Audit welfare distribution for favoritism.

        Returns list of citizen_ids that received suspiciously high shares.
        """
        if not distributions:
            return []
        total = sum(distributions.values())
        if total == 0:
            return []
        avg_share = total / max(len(citizens), 1)
        suspicious = []
        for cid, amount in distributions.items():
            if amount >= avg_share * (1.0 + cls.AUDIT_DISCREPANCY_THRESHOLD * 2):
                suspicious.append(cid)
        return suspicious

    @classmethod
    def apply_reputation_penalty(
        cls, agent: AgentState, community: list[AgentState]
    ) -> None:
        """When corruption is detected, slash trust and boost resentment across the community."""
        for other in community:
            if other.agent_id == agent.agent_id:
                continue
            other.trust[agent.agent_id] = max(
                0.0, other.trust.get(agent.agent_id, 0.5) - cls.REPUTATION_PENALTY
            )
            other.resentment[agent.agent_id] = min(
                1.0, other.resentment.get(agent.agent_id, 0.0) + cls.REPUTATION_PENALTY
            )

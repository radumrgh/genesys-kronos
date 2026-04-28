from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Alliance:
    """A negotiated coalition between agents."""

    alliance_id: str
    members: list[str]  # agent_ids
    terms: dict[str, Any]  # negotiated terms (resource sharing, mutual defense, etc.)
    defection_penalty: float = 0.3
    trust_pool: float = 0.5
    active: bool = True
    violations: list[str] = field(default_factory=list)


class CoalitionNegotiator:
    """Tier 3: Coalition negotiation protocol.

    Agents form explicit alliances with negotiated terms,
    detect defection, and maintain trust pools.
    """

    MIN_TRUST_FOR_NEGOTIATION = 0.4
    DEFECTION_DETECTION_THRESHOLD = 0.25

    def __init__(self):
        self.alliances: dict[str, Alliance] = {}
        self._negotiation_history: dict[str, list[dict]] = {}  # agent_id -> history

    def propose_alliance(
        self,
        proposer_id: str,
        target_id: str,
        terms: dict[str, Any],
        trust: float,
    ) -> Alliance | None:
        """Propose an alliance if trust is sufficient."""
        if trust < self.MIN_TRUST_FOR_NEGOTIATION:
            return None
        aid = f"alliance_{proposer_id}_{target_id}"
        alliance = Alliance(
            alliance_id=aid,
            members=[proposer_id, target_id],
            terms=terms,
            trust_pool=trust,
        )
        self.alliances[aid] = alliance
        self._record_negotiation(proposer_id, target_id, "proposed", terms)
        return alliance

    def evaluate_defection(
        self,
        alliance: Alliance,
        agent_id: str,
        action: str,
        context: dict[str, Any],
    ) -> bool:
        """Check if an action violates alliance terms."""
        if not alliance.active:
            return False

        # Simple term checks
        terms = alliance.terms
        if terms.get("no_attack_members") and "attack" in action.lower():
            target = context.get("target_agent_id")
            if target in alliance.members and target != agent_id:
                alliance.violations.append(f"{agent_id} attacked member {target}")
                alliance.trust_pool -= 0.2
                if alliance.trust_pool < self.DEFECTION_DETECTION_THRESHOLD:
                    alliance.active = False
                return True

        if terms.get("share_food") and action == "eat" and context.get("food") == 0:
            # Agent ate when ally had no food — minor violation
            alliance.trust_pool -= 0.05

        if alliance.trust_pool < self.DEFECTION_DETECTION_THRESHOLD:
            alliance.active = False

        return False

    def distribute_benefits(
        self,
        alliance: Alliance,
        benefit: dict[str, Any],
    ) -> dict[str, Any]:
        """Distribute a benefit (e.g., food, knowledge) among members."""
        if not alliance.active:
            return {}
        n = len(alliance.members)
        if n == 0:
            return {}
        share = {k: v / n for k, v in benefit.items() if isinstance(v, (int, float))}
        return {member: dict(share) for member in alliance.members}

    def _record_negotiation(self, a: str, b: str, outcome: str, terms: dict) -> None:
        entry = {"with": b, "outcome": outcome, "terms": terms}
        self._negotiation_history.setdefault(a, []).append(entry)
        self._negotiation_history.setdefault(b, []).append(entry)

    def get_active_alliances_for(self, agent_id: str) -> list[Alliance]:
        return [
            a for a in self.alliances.values() if agent_id in a.members and a.active
        ]

    def state_dict(self) -> dict:
        return {
            "alliances": [
                {
                    "id": a.alliance_id,
                    "members": a.members,
                    "terms": a.terms,
                    "trust_pool": a.trust_pool,
                    "active": a.active,
                    "violations": a.violations,
                }
                for a in self.alliances.values()
            ]
        }

    def load_state_dict(self, state: dict) -> None:
        self.alliances = {}
        for a_data in state.get("alliances", []):
            a = Alliance(
                alliance_id=a_data["id"],
                members=a_data["members"],
                terms=a_data["terms"],
                trust_pool=a_data.get("trust_pool", 0.5),
                active=a_data.get("active", True),
                violations=a_data.get("violations", []),
            )
            self.alliances[a.alliance_id] = a

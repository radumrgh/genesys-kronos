from __future__ import annotations

from typing import Any

from village_sim.cognition import ActionProposal


class RecursiveTheoryOfMind:
    """Recursive Theory of Mind with mental simulation depth 2–3.

    Agents maintain models of what others believe about them, and can
    run short "mental simulations" to evaluate strategic options like
    negotiation, deception, or alliance formation.
    """

    MAX_DEPTH = 3

    @staticmethod
    def simulate_negotiation(
        agent,
        target_id: str,
        offer: dict[str, Any],
        depth: int = 2,
    ) -> dict[str, Any]:
        """Simulate a negotiation offer and predict target's response.

        Returns a dict with predicted acceptance probability and
        counter-offer terms.
        """
        if depth <= 0:
            return {"accept_prob": 0.5, "counter": None}

        target_mm = agent.mental_models.get(target_id, {})
        target_trust = target_mm.get("perceived_reliability", 0.5)
        target_goal = target_mm.get("apparent_goal", "unknown")

        # Heuristic: acceptance scales with trust and offer value match
        offer_value = offer.get("value", 0.0)
        target_need = offer.get("target_need", "unknown")

        # Goal alignment boost
        goal_boost = 0.2 if target_goal == target_need else 0.0

        # Trust penalty/bonus
        trust_factor = target_trust

        accept_prob = _clamp01(
            0.3 + offer_value * 0.4 + goal_boost + trust_factor * 0.3
        )

        # Counter-offer simulation (depth-1 recursion)
        counter = None
        if accept_prob < 0.6 and depth > 1:
            counter = {
                "item": offer.get("item", "food"),
                "quantity": int(offer.get("quantity", 1) * 1.5),
                "reason": f"{target_id} wants more due to low trust",
            }

        return {
            "accept_prob": accept_prob,
            "counter": counter,
            "depth": depth,
            "basis": f"trust={target_trust:.2f}, goal={target_goal}",
        }

    @staticmethod
    def simulate_deception(
        agent,
        target_id: str,
        lie: str,
        depth: int = 2,
    ) -> dict[str, Any]:
        """Simulate whether a deception will succeed.

        Returns predicted belief adoption probability and risk of detection.
        """
        if depth <= 0:
            return {"adopt_prob": 0.5, "detect_prob": 0.5}

        target_mm = agent.mental_models.get(target_id, {})
        target_trust = target_mm.get("perceived_reliability", 0.5)
        target_suspicion = target_mm.get("suspicion", 0.0)

        # Higher trust → more likely to believe
        # Higher suspicion → more likely to detect
        adopt_prob = _clamp01(target_trust * 0.7 + 0.2 - target_suspicion * 0.5)
        detect_prob = _clamp01(target_suspicion * 0.6 + (1 - target_trust) * 0.3)

        # Depth-2: what does the target think *we* think?
        if depth >= 2:
            # If target thinks we are untrustworthy, detection rises
            target_model_of_us = target_mm.get("model_of_us", {})
            their_trust_in_us = target_model_of_us.get("trust", 0.5)
            if their_trust_in_us < 0.3:
                detect_prob = min(1.0, detect_prob + 0.2)
                adopt_prob = max(0.0, adopt_prob - 0.2)

        return {
            "adopt_prob": adopt_prob,
            "detect_prob": detect_prob,
            "depth": depth,
            "basis": f"trust={target_trust:.2f}, suspicion={target_suspicion:.2f}",
        }

    @staticmethod
    def simulate_alliance_formation(
        agent,
        target_id: str,
        depth: int = 2,
    ) -> dict[str, Any]:
        """Simulate whether forming an alliance with target is beneficial."""
        if depth <= 0:
            return {"alliance_value": 0.5, "risk": 0.5}

        target_mm = agent.mental_models.get(target_id, {})
        target_trust = target_mm.get("perceived_reliability", 0.5)
        target_power = target_mm.get("perceived_power", 0.5)

        # Value: high trust + complementary power
        alliance_value = _clamp01(target_trust * 0.5 + target_power * 0.3 + 0.2)

        # Risk: resentment + low trust
        resentment = agent.resentment.get(target_id, 0.0)
        risk = _clamp01(resentment * 0.6 + (1 - target_trust) * 0.4)

        # Depth-2: does target see us as a good ally?
        if depth >= 2:
            target_model_of_us = target_mm.get("model_of_us", {})
            their_interest = target_model_of_us.get("alliance_interest", 0.5)
            if their_interest < 0.3:
                alliance_value *= 0.5  # They don't want us

        # Phase 39: Fallback to learned ToM predictor if warm
        if hasattr(agent, "tom_manager") and agent.tom_manager is not None:
            pred = agent.tom_manager.get(target_id)
            if pred is not None and pred.is_warm:
                my_state = {
                    "energy": getattr(agent, "energy", 0.5),
                    "hunger": getattr(agent, "hunger", 0.5),
                    "fear": getattr(agent, "fear", 0.1),
                }
                other_state = {
                    "energy": target_mm.get("perceived_energy", 0.5),
                    "hunger": target_mm.get("perceived_hunger", 0.5),
                    "fear": target_mm.get("perceived_fear", 0.1),
                }
                rel = {
                    "trust": agent.trust_of(target_id),
                    "familiarity": agent.familiarity_of(target_id),
                    "resentment": agent.resentment_of(target_id),
                    "attachment": agent.attachment_of(target_id),
                }
                ctx = {"is_night": False, "resource_scarcity": 0.5}
                probs = pred.predict(my_state, other_state, rel, ctx)
                if probs.get("cooperate", 0.0) > 0.5:
                    alliance_value = min(1.0, alliance_value + 0.1)
                elif probs.get("deceive", 0.0) > 0.3:
                    alliance_value = max(0.0, alliance_value - 0.15)
                    risk = min(1.0, risk + 0.1)

        return {
            "alliance_value": alliance_value,
            "risk": risk,
            "net_value": alliance_value - risk,
            "depth": depth,
        }

    @staticmethod
    def update_recursive_model(
        agent,
        target_id: str,
        observed_action: str,
        observed_outcome: str,
    ) -> None:
        """Update the agent's model of what the target believes about the agent.

        This is the core recursive step: 'I believe that you believe that I...'
        """
        mm = agent.mental_models.setdefault(target_id, {})
        # Initialize nested model if absent
        model_of_us = mm.setdefault("model_of_us", {})

        # If target saw us cooperate, their trust in us rises
        if observed_action in ("trade", "talk", "welfare"):
            model_of_us["trust"] = _clamp01(model_of_us.get("trust", 0.5) + 0.05)
            model_of_us["alliance_interest"] = _clamp01(
                model_of_us.get("alliance_interest", 0.5) + 0.03
            )
        # If target saw us defect / attack, their trust drops
        elif observed_action in ("enforce", "insult"):
            model_of_us["trust"] = _clamp01(model_of_us.get("trust", 0.5) - 0.08)
            model_of_us["suspicion"] = _clamp01(
                model_of_us.get("suspicion", 0.0) + 0.05
            )

        # Track what they likely think our goal is
        if observed_outcome == "success":
            model_of_us["apparent_goal"] = "cooperative"
        elif observed_outcome == "failure":
            model_of_us["apparent_goal"] = "struggling"

        mm["model_of_us"] = model_of_us


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))

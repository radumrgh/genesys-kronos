from __future__ import annotations

from typing import Any


class SelfModifier:
    """Allows agents to introspect and adjust their own cognitive hyperparameters.

    Adjustments are small, bounded changes to genetic_weights and strategy
    that accumulate over time based on recent performance.
    """

    LEARNING_RATE = 0.02
    MAX_ADJUSTMENT = 0.15

    @staticmethod
    def evaluate_recent_performance(agent) -> dict[str, float]:
        """Compute performance metrics from the agent's recent history."""
        # Efficiency from last 20 actions
        eff_history = getattr(agent, "efficiency_history", [])
        recent_eff = sum(eff_history[-20:]) / max(1, len(eff_history[-20:]))

        # Plan success rate
        plan_sr = getattr(agent, "plan_success_rate", 0.5)

        # Survival quality
        survival = (
            (1 - agent.hunger) + (1 - agent.fatigue) + agent.energy + agent.health
        ) / 4.0

        return {
            "efficiency": recent_eff,
            "plan_success": plan_sr,
            "survival": survival,
        }

    @classmethod
    def adjust_cognitive_weights(cls, agent) -> dict[str, float] | None:
        """Propose small adjustments to genetic_weights based on performance.

        Returns the adjustments applied, or None if none were needed.
        """
        perf = cls.evaluate_recent_performance(agent)

        adjustments: dict[str, float] = {}

        # If plan success is low, increase curiosity and reduce fear
        if perf["plan_success"] < 0.4:
            adjustments["curiosity"] = cls.LEARNING_RATE
            adjustments["fear"] = -cls.LEARNING_RATE

        # If survival is low, increase hunger/fatigue weights
        if perf["survival"] < 0.5:
            adjustments["hunger"] = cls.LEARNING_RATE
            adjustments["fatigue"] = cls.LEARNING_RATE

        # If efficiency is high, increase social/altruism
        if perf["efficiency"] > 0.7:
            adjustments["social"] = cls.LEARNING_RATE
            adjustments["altruism"] = cls.LEARNING_RATE * 0.5

        # Apply adjustments with bounds
        applied = {}
        for trait, delta in adjustments.items():
            old = agent.genetic_weights.get(trait, 1.0)
            new = max(0.1, min(2.0, old + delta))
            agent.genetic_weights[trait] = new
            applied[trait] = new - old

        return applied if applied else None

    @classmethod
    def propose_rule_change(cls, agent, world_tick: int) -> dict[str, Any] | None:
        """Propose a modification to village rules based on the agent's experience.

        Simple democratic proposal system: agents propose rules when they
        detect systematic negative outcomes.
        """
        # Only propose if agent has high enough reputation / age
        if agent.age < 100 or getattr(agent, "plan_success_rate", 0.5) < 0.3:
            return None

        # Detect pattern: repeated failures of a certain action type
        recent_fails = getattr(agent, "experiences", [])[-20:]
        fail_counts: dict[str, int] = {}
        for exp in recent_fails:
            if exp.get("outcome") == "failure":
                action = exp.get("action", "unknown")
                fail_counts[action] = fail_counts.get(action, 0) + 1

        if not fail_counts:
            return None

        worst_action = max(fail_counts.items(), key=lambda x: x[1])
        if worst_action[1] >= 5:
            return {
                "type": "proposed_rule",
                "proposer": agent.agent_id,
                "action": worst_action[0],
                "proposal": f"restrict_{worst_action[0]}",
                "reason": f"repeated failures ({worst_action[1]})",
                "tick": world_tick,
            }

        return None

    @staticmethod
    def vote_on_proposals(
        proposals: list[dict[str, Any]],
        agents: list[Any],
    ) -> list[dict[str, Any]]:
        """Simple majority vote on proposed rule changes.

        Returns the list of passed proposals.
        """
        if not proposals:
            return []

        passed = []
        for prop in proposals:
            votes_for = 0
            votes_against = 0
            for agent in agents:
                if not agent.is_alive:
                    continue
                # Vote based on whether the agent also had failures with this action
                agent_fails = sum(
                    1
                    for exp in getattr(agent, "experiences", [])[-50:]
                    if exp.get("outcome") == "failure"
                    and exp.get("action") == prop["action"]
                )
                if agent_fails >= 2:
                    votes_for += 1
                else:
                    votes_against += 1

            if votes_for > votes_against:
                prop["votes_for"] = votes_for
                prop["votes_against"] = votes_against
                prop["status"] = "passed"
                passed.append(prop)

        return passed

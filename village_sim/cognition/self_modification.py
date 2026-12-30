from __future__ import annotations

from typing import Any

from village_sim.agents.models import nudge_weight
from village_sim.rng import stable_seed


class SelfModificationSafety:
    """Tier 2: Safety constraints on self-modification.

    - Bounds on modification rate per window
    - Rollback on performance degradation
    - Constitutional rules that cannot be self-modified
    """

    MAX_MODS_PER_WINDOW = 3
    WINDOW_TICKS = 100
    DEGRADATION_ROLLBACK_THRESHOLD = -0.15
    CONSTITUTIONAL_RULES = {
        "hunger",
        "health",
        "survival",
    }  # Never self-mod below these

    def __init__(self):
        self._modification_counts: dict[
            str, list[int]
        ] = {}  # agent_id -> list of tick counts
        self._rollback_snapshots: dict[
            str, dict[str, float]
        ] = {}  # agent_id -> snapshot of weights
        self._last_perf: dict[str, float] = {}

    def can_modify(self, agent_id: str, tick: int, trait: str) -> bool:
        if trait in self.CONSTITUTIONAL_RULES:
            return False
        ticks = self._modification_counts.get(agent_id, [])
        recent = [t for t in ticks if tick - t < self.WINDOW_TICKS]
        return len(recent) < self.MAX_MODS_PER_WINDOW

    def record_modification(
        self, agent_id: str, tick: int, trait: str, weights_before: dict[str, float]
    ) -> None:
        if agent_id not in self._modification_counts:
            self._modification_counts[agent_id] = []
        self._modification_counts[agent_id].append(tick)
        # Save snapshot for rollback
        self._rollback_snapshots[agent_id] = dict(weights_before)

    def check_rollback(
        self, agent_id: str, current_perf: float
    ) -> dict[str, float] | None:
        last = self._last_perf.get(agent_id)
        self._last_perf[agent_id] = current_perf
        if (
            last is not None
            and (current_perf - last) < self.DEGRADATION_ROLLBACK_THRESHOLD
        ):
            # Performance degraded too much — suggest rollback
            snapshot = self._rollback_snapshots.get(agent_id)
            if snapshot:
                return snapshot
        return None


class SelfModifier:
    """Adjusts an agent's weights by fixed rules, and lets agents vote on norms.

    Nothing here is learned. A safety layer limits the rate of changes, leaves the
    hunger drive alone and undoes the last change after plans start failing.
    """

    LEARNING_RATE = 0.02

    def __init__(self):
        self._safety = SelfModificationSafety()

    @staticmethod
    def evaluate_recent_performance(agent) -> dict[str, float]:
        """Compute performance metrics from the agent's recent history."""
        eff_history = getattr(agent, "efficiency_history", [])
        recent_eff = sum(eff_history[-20:]) / max(1, len(eff_history[-20:]))

        plan_sr = getattr(agent, "plan_success_rate", 0.5)

        survival = (
            (1 - agent.hunger) + (1 - agent.fatigue) + agent.energy + agent.health
        ) / 4.0

        return {
            "efficiency": recent_eff,
            "plan_success": plan_sr,
            "survival": survival,
        }

    def adjust_cognitive_weights(self, agent, tick: int = 0) -> dict[str, float] | None:
        """Nudge the weights by rule; returns what changed, or None."""
        perf = self.evaluate_recent_performance(agent)
        rollback = self._safety.check_rollback(agent.agent_id, perf["plan_success"])
        if rollback is not None:
            agent.genetic_weights.update(rollback)
            return {"__rollback__": True, **rollback}

        adjustments = {
            trait: delta
            for trait, delta in self._heuristic_adjustments(agent, perf).items()
            if self._safety.can_modify(agent.agent_id, tick, trait)
        }
        if not adjustments:
            return None
        self._safety.record_modification(
            agent.agent_id, tick, next(iter(adjustments)), dict(agent.genetic_weights)
        )
        return self._apply_adjustments(agent, adjustments)

    @classmethod
    def _heuristic_adjustments(cls, agent, perf: dict[str, float]) -> dict[str, float]:
        """Generate candidate adjustments from hardcoded rules."""
        adjustments: dict[str, float] = {}

        if perf["plan_success"] < 0.4:
            adjustments["curiosity"] = cls.LEARNING_RATE
            adjustments["fear"] = -cls.LEARNING_RATE

        if perf["survival"] < 0.5:
            adjustments["hunger"] = cls.LEARNING_RATE
            adjustments["fatigue"] = cls.LEARNING_RATE

        if perf["efficiency"] > 0.7:
            adjustments["social"] = cls.LEARNING_RATE
            adjustments["altruism"] = cls.LEARNING_RATE * 0.5

        return adjustments

    @staticmethod
    def _apply_adjustments(agent, adjustments: dict[str, float]) -> dict[str, float]:
        """Apply adjustments with bounds and return what was actually applied."""
        applied = {}
        for trait, delta in adjustments.items():
            old = agent.genetic_weights.get(trait, 1.0)
            new = nudge_weight(old, delta)
            agent.genetic_weights[trait] = new
            applied[trait] = new - old
        return applied

    # ------------------------------------------------------------------
    # Phase 34: Causal + diverse rule proposals
    # ------------------------------------------------------------------

    @classmethod
    def propose_rule_change(
        cls,
        agent,
        world_tick: int,
        causal_engine=None,
    ) -> dict[str, Any] | None:
        """Propose a modification to village rules based on experience.

        Phase 34: Uses CausalEngine to identify failure causes, generates
        diverse proposal types (restrict, encourage, conditional, temporal).
        """
        if agent.age < 100 or getattr(agent, "plan_success_rate", 0.5) < 0.3:
            return None

        # Gather recent failures
        recent_fails = getattr(agent, "experiences", [])[-20:]
        fail_counts: dict[str, int] = {}
        for exp in recent_fails:
            if exp.get("outcome") == "failure":
                action = exp.get("action", "unknown")
                fail_counts[action] = fail_counts.get(action, 0) + 1

        if not fail_counts:
            return None

        worst_action, worst_count = max(fail_counts.items(), key=lambda x: x[1])
        if worst_count < 5:
            return None

        # Phase 34: Use causal engine to find underlying cause
        cause = None
        if causal_engine is not None:
            # Ask causal engine for probable causes of failure
            causes = causal_engine.infer_probable_cause(f"failure_{worst_action}")
            if causes:
                cause = causes[0][0]  # Top cause

        # Phase 34: Diverse proposal types
        proposal_type = cls._rng_proposal_type(agent)

        if proposal_type == "restrict":
            return {
                "type": "proposed_rule",
                "proposer": agent.agent_id,
                "action": worst_action,
                "proposal": f"restrict_{worst_action}",
                "reason": f"repeated failures ({worst_count})"
                + (f", caused by {cause}" if cause else ""),
                "tick": world_tick,
            }
        elif proposal_type == "encourage":
            # Encourage an alternative action
            alt = cls._suggest_alternative(agent, worst_action)
            return {
                "type": "proposed_rule",
                "proposer": agent.agent_id,
                "action": alt,
                "proposal": f"encourage_{alt}",
                "reason": f"alternative to failing action {worst_action}",
                "tick": world_tick,
            }
        elif proposal_type == "conditional":
            condition = cause if cause else "danger"
            return {
                "type": "proposed_rule",
                "proposer": agent.agent_id,
                "action": worst_action,
                "proposal": f"avoid_{worst_action}_when_{condition}",
                "reason": f"conditional restriction based on {condition}",
                "tick": world_tick,
            }
        elif proposal_type == "temporal":
            return {
                "type": "proposed_rule",
                "proposer": agent.agent_id,
                "action": worst_action,
                "proposal": f"delay_{worst_action}",
                "reason": f"temporal restriction after {worst_count} failures",
                "tick": world_tick,
            }

        return None

    @staticmethod
    def _rng_proposal_type(agent) -> str:
        """Select proposal type based on agent characteristics."""
        # Deterministic but varied per agent
        types = ["restrict", "encourage", "conditional", "temporal"]
        idx = stable_seed(agent.agent_id) % len(types)
        return types[idx]

    @staticmethod
    def _suggest_alternative(agent, bad_action: str) -> str:
        """Suggest an alternative action to one that keeps failing."""
        alternatives = {
            "fight": "flee",
            "flee": "hide",
            "steal": "trade",
            "attack": "talk",
            "explore": "rest",
            "gather": "craft",
        }
        return alternatives.get(bad_action, "rest")

    @classmethod
    def vote_on_proposals(
        cls,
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

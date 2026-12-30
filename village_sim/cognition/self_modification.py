from __future__ import annotations

from typing import Any
import numpy as np

from village_sim.rng import stable_seed


class SelfModificationHistory:
    """Tracks self-modification attempts and their outcomes for meta-learning.

    Phase 34: Each adjustment is recorded with the state metrics before
    adjustment, the adjustment deltas, and the observed outcome delta.
    """

    def __init__(self, min_samples: int = 5, max_samples: int = 100):
        self.min_samples = min_samples
        self.max_samples = max_samples
        self.entries: list[dict[str, Any]] = []

    def record(
        self,
        metrics: dict[str, float],
        adjustments: dict[str, float],
        outcome_delta: float,
    ) -> None:
        """Record one self-modification attempt."""
        entry = {
            "metrics": dict(metrics),
            "adjustments": dict(adjustments),
            "outcome_delta": outcome_delta,
        }
        self.entries.append(entry)
        if len(self.entries) > self.max_samples:
            self.entries.pop(0)

    def is_warm(self) -> bool:
        return len(self.entries) >= self.min_samples

    def get_features_and_targets(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Return (X, y) for linear regression.

        X: [metrics..., adjustments...] per entry
        y: outcome_delta
        """
        if not self.is_warm():
            return None

        metric_keys = sorted(self.entries[0]["metrics"].keys())
        adj_keys = sorted(self.entries[0]["adjustments"].keys())

        X = []
        y = []
        for entry in self.entries:
            row = [entry["metrics"].get(k, 0.0) for k in metric_keys]
            row += [entry["adjustments"].get(k, 0.0) for k in adj_keys]
            X.append(row)
            y.append(entry["outcome_delta"])

        return np.array(X, dtype=float), np.array(y, dtype=float)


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
        if (
            last is not None
            and (current_perf - last) < self.DEGRADATION_ROLLBACK_THRESHOLD
        ):
            # Performance degraded too much — suggest rollback
            snapshot = self._rollback_snapshots.get(agent_id)
            if snapshot:
                return snapshot
        self._last_perf[agent_id] = current_perf
        return None


class SelfModifier:
    """Allows agents to introspect and adjust their own cognitive hyperparameters.

    Phase 34 upgrades:
    - Meta-gradient: linear model fit on SelfModificationHistory predicts
      which adjustments improve outcomes
    - Counterfactual self-mod: NFM predicts outcome with new weights before
      applying; rejected if predicted worse
    - Causal rule proposals: uses CausalEngine to identify failure causes,
      not just failure counts
    - Diverse proposal types: restrict, encourage, conditional, temporal
    - Tier 2: Safety constraints with rate limiting, rollback, constitutional rules
    """

    LEARNING_RATE = 0.02
    MAX_ADJUSTMENT = 0.15
    META_MODEL_MIN_SAMPLES = 5

    def __init__(self):
        # Phase 34: per-agent modification history
        self._histories: dict[str, SelfModificationHistory] = {}
        self._meta_weights: dict[str, np.ndarray | None] = {}
        # Tier 2: Safety layer
        self._safety = SelfModificationSafety()

    @classmethod
    def _default_instance(cls) -> "SelfModifier":
        """Return a shared default instance for legacy static calls."""
        if not hasattr(cls, "_default"):
            cls._default = cls()
        return cls._default

    def _get_history(self, agent_id: str) -> SelfModificationHistory:
        if agent_id not in self._histories:
            self._histories[agent_id] = SelfModificationHistory(
                min_samples=self.META_MODEL_MIN_SAMPLES
            )
            self._meta_weights[agent_id] = None
        return self._histories[agent_id]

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

    # ------------------------------------------------------------------
    # Phase 34: Meta-gradient learning
    # ------------------------------------------------------------------

    def _fit_meta_model(self, agent_id: str) -> np.ndarray | None:
        """Fit a linear model on modification history via least-squares."""
        history = self._get_history(agent_id)
        data = history.get_features_and_targets()
        if data is None:
            return None

        X, y = data
        # Add bias column
        Xb = np.hstack([X, np.ones((X.shape[0], 1))])
        # Least-squares: w = (X^T X)^-1 X^T y
        try:
            w = np.linalg.lstsq(Xb, y, rcond=None)[0]
            self._meta_weights[agent_id] = w
            return w
        except np.linalg.LinAlgError:
            return None

    def _predict_outcome_delta(
        self,
        agent_id: str,
        metrics: dict[str, float],
        adjustments: dict[str, float],
    ) -> float | None:
        """Predict outcome delta for a proposed adjustment using meta-model."""
        w = self._meta_weights.get(agent_id)
        if w is None:
            return None

        history = self._get_history(agent_id)
        if not history.entries:
            return None

        # Build feature vector consistent with training
        metric_keys = sorted(history.entries[0]["metrics"].keys())
        adj_keys = sorted(history.entries[0]["adjustments"].keys())
        row = [metrics.get(k, 0.0) for k in metric_keys]
        row += [adjustments.get(k, 0.0) for k in adj_keys]
        x = np.array(row + [1.0], dtype=float)  # +1 for bias

        return float(np.dot(x, w))

    def _counterfactual_check(
        self,
        agent,
        adjustments: dict[str, float],
        nfm=None,
        location: str = "unknown",
    ) -> bool:
        """Phase 34: Use NFM to predict outcome with new weights.

        Returns True if adjustment should proceed, False if predicted worse.
        """
        if nfm is None or not getattr(nfm, "is_warm", False):
            return True  # No NFM available, proceed

        # Snapshot current state
        state = {
            "hunger": agent.hunger,
            "fatigue": agent.fatigue,
            "energy": agent.energy,
            "health": agent.health,
            "fear": agent.fear,
            "calm": agent.calm,
            "curiosity": agent.curiosity,
        }

        # Predict with current weights (baseline)
        baseline = nfm.predict(state, agent.last_action or "move", location)
        baseline_score = (
            -baseline.get("delta_hunger", 0.0)
            - baseline.get("delta_fatigue", 0.0)
            - baseline.get("delta_fear", 0.0)
            + baseline.get("delta_energy", 0.0)
            + baseline.get("delta_health", 0.0)
            + baseline.get("delta_calm", 0.0)
        )

        # Temporarily apply adjustments
        original = {k: agent.genetic_weights.get(k, 1.0) for k in adjustments}
        for trait, delta in adjustments.items():
            agent.genetic_weights[trait] = max(
                0.1, min(2.0, agent.genetic_weights.get(trait, 1.0) + delta)
            )

        # Predict with adjusted weights
        adjusted = nfm.predict(state, agent.last_action or "move", location)
        adjusted_score = (
            -adjusted.get("delta_hunger", 0.0)
            - adjusted.get("delta_fatigue", 0.0)
            - adjusted.get("delta_fear", 0.0)
            + adjusted.get("delta_energy", 0.0)
            + adjusted.get("delta_health", 0.0)
            + adjusted.get("delta_calm", 0.0)
        )

        # Restore original weights
        for trait, val in original.items():
            agent.genetic_weights[trait] = val

        # Proceed only if predicted outcome is better or equal
        return adjusted_score >= baseline_score - 0.01

    @classmethod
    def adjust_cognitive_weights(
        cls,
        agent,
        nfm=None,
        location: str = "unknown",
        tick: int = 0,
    ) -> dict[str, float] | None:
        """Propose small adjustments to genetic_weights based on performance.

        Phase 34: Uses meta-gradient predictions when warm, falls back to
        hardcoded heuristics. Applies counterfactual NFM check before
        committing adjustments.
        Tier 2: Enforces safety constraints (rate limits, constitutional rules,
        rollback on degradation).
        """
        self = cls._default_instance()
        perf = cls.evaluate_recent_performance(agent)
        agent_id = getattr(agent, "agent_id", "unknown")
        history = self._get_history(agent_id)

        # Tier 2: Check rollback first
        rollback = self._safety.check_rollback(agent_id, perf["plan_success"])
        if rollback is not None:
            agent.genetic_weights.update(rollback)
            return {"__rollback__": True, **rollback}

        # --- Phase 34: Try meta-gradient if warm ---
        if history.is_warm():
            self._fit_meta_model(agent_id)
            # Generate candidate adjustments from heuristics
            candidate = cls._heuristic_adjustments(agent, perf)
            # Tier 2: Filter constitutional traits and rate limits
            candidate = {
                k: v
                for k, v in candidate.items()
                if self._safety.can_modify(agent_id, tick, k)
            }
            if candidate:
                predicted_delta = self._predict_outcome_delta(agent_id, perf, candidate)
                if predicted_delta is not None and predicted_delta > 0:
                    # Meta-model predicts improvement — use it
                    if self._counterfactual_check(agent, candidate, nfm, location):
                        self._safety.record_modification(
                            agent_id,
                            tick,
                            list(candidate.keys())[0],
                            dict(agent.genetic_weights),
                        )
                        return cls._apply_adjustments(agent, candidate)

        # --- Fallback: hardcoded heuristics ---
        adjustments = cls._heuristic_adjustments(agent, perf)
        # Tier 2: Safety filter
        adjustments = {
            k: v
            for k, v in adjustments.items()
            if self._safety.can_modify(agent_id, tick, k)
        }
        if not adjustments:
            return None

        # Phase 34: counterfactual check even for heuristic adjustments
        if not self._counterfactual_check(agent, adjustments, nfm, location):
            return None

        self._safety.record_modification(
            agent_id, tick, list(adjustments.keys())[0], dict(agent.genetic_weights)
        )
        applied = cls._apply_adjustments(agent, adjustments)

        # Phase 34: record outcome for future meta-learning
        # We don't know the true outcome yet; we'll update later
        # For now, record with placeholder outcome_delta=0
        history.record(perf, applied, 0.0)

        return applied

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
            new = max(0.1, min(2.0, old + delta))
            agent.genetic_weights[trait] = new
            applied[trait] = new - old
        return applied

    def update_outcome(self, agent_id: str, outcome_delta: float) -> None:
        """Phase 34: Update the last recorded entry with the actual outcome.

        Call this after some ticks have passed since the adjustment.
        """
        history = self._histories.get(agent_id)
        if history and history.entries:
            history.entries[-1]["outcome_delta"] = outcome_delta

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

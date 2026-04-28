from __future__ import annotations
from typing import TYPE_CHECKING, Any, Optional
from collections import defaultdict
import random

if TYPE_CHECKING:
    from village_sim.agents import AgentState
    from village_sim.cognition.forward_model import NeuralForwardModel


class CounterfactualEngine:
    """Counterfactual thinking - simulate 'what if' scenarios to learn from regret."""

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.scenarios: list[dict[str, Any]] = []
        self.max_scenarios = 50

    def _predicted_score_from_deltas(self, predicted: dict[str, float]) -> float:
        """Convert NFM predicted deltas into a single outcome score.

        Positive deltas for energy/health/calm are good;
        positive deltas for hunger/fatigue/fear are bad.
        """
        return (
            -predicted.get("delta_hunger", 0.0)
            - predicted.get("delta_fatigue", 0.0)
            - predicted.get("delta_fear", 0.0)
            + predicted.get("delta_energy", 0.0)
            + predicted.get("delta_health", 0.0)
            + predicted.get("delta_calm", 0.0)
        )

    def evaluate_agency(
        self,
        agent: "AgentState",
        actual_action: str,
        actual_deltas: dict[str, float],
        state_before: dict[str, float],
        nfm: Any = None,
        location: str = "unknown",
        causal_engine: Any = None,
    ) -> dict[str, float]:
        """Phase 44: Evaluate the agent's agency by comparing actual outcome with 'do nothing'.

        Returns attribution scores:
        - agency: how much the agent's action caused the outcome.
        - luck: how much external 'noise' influenced the outcome.
        """
        if nfm is None or not getattr(nfm, "is_warm", False):
            return {"agency": 0.5, "luck": 0.5}

        # 1. Predict baseline (if agent had done 'idle' or nothing)
        baseline_deltas = nfm.predict(state_before, "idle", location)
        baseline_score = self._predicted_score_from_deltas(baseline_deltas)

        # 2. Predict expected outcome of the chosen action (NFM expectation)
        expected_deltas = nfm.predict(state_before, actual_action, location)
        expected_score = self._predicted_score_from_deltas(expected_deltas)

        # 3. Calculate actual score from deltas
        actual_score = self._predicted_score_from_deltas(actual_deltas)

        # Agency = expected improvement over baseline
        agency_potential = expected_score - baseline_score

        # Realized Agency = how much of the actual result matches expectations vs noise
        noise = actual_score - expected_score

        # Normalise to 0-1 range (simplified)
        agency = max(0.0, min(1.0, 0.5 + agency_potential))
        luck = max(0.0, min(1.0, 0.5 + noise))

        return {
            "agency_potential": agency_potential,
            "noise": noise,
            "agency": agency,
            "luck": luck,
            "actual_vs_expected": actual_score - expected_score,
        }

    def analyze_failure(
        self,
        agent: "AgentState",
        actual_action: str,
        actual_score: float,
        state_before: dict[str, float],
        alternatives: list[dict[str, Any]],
        nfm: Any = None,
        location: str = "unknown",
        causal_engine=None,
        actual_deltas: dict[str, float] | None = None,
    ) -> Optional[str]:
        """Analyze a failure and suggest what might have been better.

        Phase 28: When a NeuralForwardModel is available and warm,
        counterfactual evaluation is driven by simulated outcomes.

        Phase 37: When a CausalEngine and actual deltas are available,
        uses abductive counterfactual (Pearl's rung 3) for deep regret.
        """
        if actual_score >= 0.05:
            return None  # Not a failure

        nfm_available = nfm is not None and getattr(nfm, "is_warm", False)

        # Phase 37: Try abductive counterfactual first if causal_engine + deltas available
        if causal_engine is not None and actual_deltas is not None and nfm_available:
            best_alt = None
            best_deep_regret = -999.0
            for alt in alternatives:
                if alt["action_type"] == actual_action:
                    continue
                # Build actual history dict for deep_regret
                history = dict(state_before)
                history.update(actual_deltas)
                history["action_type"] = actual_action
                deep_regret = causal_engine.deep_regret(
                    history, alt["action_type"], nfm, location
                )
                if deep_regret is not None and deep_regret > best_deep_regret:
                    best_deep_regret = deep_regret
                    best_alt = alt

            if best_alt and best_deep_regret > 0.15:
                alt_action = best_alt["action_type"]
                scenario = {
                    "tick": agent.world.tick
                    if hasattr(agent, "world") and hasattr(agent.world, "tick")
                    else 0,
                    "actual": actual_action,
                    "better_alt": alt_action,
                    "regret": best_deep_regret,
                    "dominant_need": agent.dominant_need(),
                    "state_before": dict(state_before) if state_before else {},
                    "nfm_based": True,
                    "abductive": True,
                }
                self.scenarios.append(scenario)
                if len(self.scenarios) > self.max_scenarios:
                    self.scenarios.pop(0)

                thought = (
                    f"If I had chosen {alt_action} instead of {actual_action}, "
                    f"my situation might be better. (deep regret: {best_deep_regret:.2f})"
                )
                return thought

        # Fallback to Phase 28 NFM-based or utility-based counterfactual
        best_alt = None
        best_alt_score = -999.0

        for alt in alternatives:
            if alt["action_type"] == actual_action:
                continue

            if nfm_available and state_before:
                predicted = nfm.predict(state_before, alt["action_type"], location)
                predicted_score = self._predicted_score_from_deltas(predicted)
            else:
                predicted_score = alt.get("score", 0.0)

            if predicted_score > best_alt_score:
                best_alt_score = predicted_score
                best_alt = alt

        if not best_alt:
            return None

        # Compute regret in a consistent currency
        if nfm_available and state_before:
            predicted_actual = nfm.predict(state_before, actual_action, location)
            actual_predicted_score = self._predicted_score_from_deltas(predicted_actual)
            regret = best_alt_score - actual_predicted_score
        else:
            regret = best_alt_score - actual_score

        if regret > 0.15:
            alt_action = best_alt["action_type"]

            scenario = {
                "tick": agent.world.tick
                if hasattr(agent, "world") and hasattr(agent.world, "tick")
                else 0,
                "actual": actual_action,
                "better_alt": alt_action,
                "regret": regret,
                "dominant_need": agent.dominant_need(),
                "state_before": dict(state_before) if state_before else {},
                "nfm_based": nfm_available,
            }
            self.scenarios.append(scenario)
            if len(self.scenarios) > self.max_scenarios:
                self.scenarios.pop(0)

            source = "NFM" if nfm_available else "utility"
            thought = (
                f"If I had chosen {alt_action} instead of {actual_action}, "
                f"my situation might be better. ({source} regret: {regret:.2f})"
            )
            return thought

        return None

    def get_bias_for_action(self, agent: "AgentState", action_type: str) -> float:
        """Returns a bias based on learned counterfactuals."""
        # Level 10: Learn from past regret
        recent = [
            s for s in self.scenarios if s.get("dominant_need") == agent.dominant_need()
        ]
        if not recent:
            return 0.0

        bias = 0.0
        for s in recent[-10:]:
            # NFM-based counterfactuals receive higher weight because they
            # are grounded in a learned world model rather than utility proxies.
            weight = 0.08 if s.get("nfm_based") else 0.05
            if s["better_alt"] == action_type:
                bias += weight * s["regret"]
            if s["actual"] == action_type:
                bias -= weight * 0.6 * s["regret"]

        return round(bias, 4)

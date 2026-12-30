from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional


# Controllers that old saves may still name but that no longer exist.
RETIRED_CONTROLLERS = frozenset({"mbrl"})


@dataclass
class CognitiveStrategy:
    """A cognitive strategy with performance tracking."""

    name: str  # cognitive, random, greedy, oracle
    success_count: int = 0
    failure_count: int = 0
    avg_reward: float = 0.0
    last_used_tick: int = 0

    @property
    def success_rate(self) -> float:
        total = self.success_count + self.failure_count
        if total == 0:
            return 0.5
        return self.success_count / total

    @property
    def confidence(self) -> float:
        """Fix 3: Laplace-smoothed confidence."""
        total = self.success_count + self.failure_count
        if total == 0:
            return 0.5
        # Laplace smoothing: (successes + 1) / (total + 2)
        return min(1.0, (self.success_count + 1) / (total + 2))


class MetacognitiveMonitor:
    """Self-monitoring system for agents.

    Tracks:
    - Plan success/failure rates per strategy
    - Prediction accuracy of forward models
    - When to switch strategies
    - Confidence calibration (knowing what you don't know)
    """

    STRATEGY_SWITCH_THRESHOLD = 0.3
    MIN_TRIALS_BEFORE_SWITCH = 5
    EXPLORATION_CHANCE = 0.1

    def __init__(self):
        self.strategies: Dict[str, CognitiveStrategy] = {}
        self.current_strategy: str = "cognitive"
        self.prediction_errors: List[float] = []
        self.confidence_history: List[float] = []
        self._switch_cooldown: int = 0

    def record_outcome(
        self,
        strategy_name: str,
        success: bool,
        reward: float = 0.0,
        tick: int = 0,
    ) -> None:
        """Record the outcome of a decision."""
        if strategy_name not in self.strategies:
            self.strategies[strategy_name] = CognitiveStrategy(name=strategy_name)

        strat = self.strategies[strategy_name]
        if success:
            strat.success_count += 1
        else:
            strat.failure_count += 1
        # Running average reward
        total = strat.success_count + strat.failure_count
        strat.avg_reward = (strat.avg_reward * (total - 1) + reward) / total
        strat.last_used_tick = tick

    def record_prediction_error(self, error: float) -> None:
        """Track forward model prediction error."""
        self.prediction_errors.append(error)
        if len(self.prediction_errors) > 100:
            self.prediction_errors.pop(0)

    @property
    def avg_prediction_error(self) -> float:
        if not self.prediction_errors:
            return 0.0
        return sum(self.prediction_errors) / len(self.prediction_errors)

    @property
    def is_well_calibrated(self) -> bool:
        """Fix 3: True if agent has enough experience and reasonable success."""
        if self.current_strategy not in self.strategies:
            return False
        strat = self.strategies[self.current_strategy]
        total = strat.success_count + strat.failure_count
        # Need at least 5 trials and success rate >= 0.15 (lenient for harsh scenarios)
        if total < 5:
            return False
        return strat.success_rate >= 0.15

    def should_switch_strategy(
        self,
        ego_strength: float = 0.5,
        rng_seed: int | None = None,
        rng: random.Random | None = None,
    ) -> Optional[str]:
        """Phase 48: Check if we should pivot to a different controller.

        High ego_strength increases the threshold for switching (blind persistence/denial).
        Low ego_strength makes the agent more prone to 'panic switching'.
        """
        if self._switch_cooldown > 0:
            self._switch_cooldown -= 1
            return None

        if self.current_strategy not in self.strategies:
            return None

        strat = self.strategies[self.current_strategy]
        total_trials = strat.success_count + strat.failure_count

        # Phase 48: Adjust trial requirements based on Ego
        # High Ego (0.8) needs 8 trials, Low Ego (0.2) needs only 3
        min_trials = max(3, int(self.MIN_TRIALS_BEFORE_SWITCH * (0.5 + ego_strength)))

        if total_trials < min_trials:
            return None

        # Phase 48: Adjust success threshold based on Ego
        # High Ego is more 'denying' failure (lower threshold to admit failure)
        # Wait! Actually High Ego should be STICKIER to their choice.
        # So we decrease the threshold at which they CONSIDER switching.
        dynamic_threshold = self.STRATEGY_SWITCH_THRESHOLD * (1.5 - ego_strength)

        if strat.success_rate < dynamic_threshold:
            # Underperforming: find better alternative
            best_alt = None
            best_rate = -1.0
            for name, other in self.strategies.items():
                if name != self.current_strategy and other.success_rate > best_rate:
                    best_rate = other.success_rate
                    best_alt = name

            # If an alternative is clearly better, recommend it
            if best_alt and best_rate > strat.success_rate + 0.15:
                self._switch_cooldown = 5
                return best_alt

        # Occasionally explore random strategy
        if rng is None:
            rng = random.Random(rng_seed)
        if rng.random() < self.EXPLORATION_CHANCE:
            alternatives = [n for n in self.strategies if n != self.current_strategy]
            if alternatives:
                self._switch_cooldown = 5
                return rng.choice(alternatives)

        return None

    def get_confidence(self, strategy_name: str) -> float:
        if strategy_name not in self.strategies:
            return 0.5
        return self.strategies[strategy_name].confidence

    def uncertainty_report(self) -> str:
        """Generate a self-assessment string."""
        lines = ["Metacognitive self-assessment:"]
        for name, strat in self.strategies.items():
            lines.append(
                f"  {name}: success={strat.success_rate:.2f} "
                f"conf={strat.confidence:.2f} n={strat.success_count + strat.failure_count}"
            )
        lines.append(f"  avg_prediction_error={self.avg_prediction_error:.4f}")
        lines.append(f"  well_calibrated={self.is_well_calibrated}")
        return "\n".join(lines)

    def state_dict(self) -> dict:
        return {
            "strategies": {
                name: {
                    "success_count": s.success_count,
                    "failure_count": s.failure_count,
                    "avg_reward": s.avg_reward,
                }
                for name, s in self.strategies.items()
            },
            "current_strategy": self.current_strategy,
        }

    def load_state_dict(self, state: dict) -> None:
        self.strategies = {}
        for name, s in state.get("strategies", {}).items():
            if name in RETIRED_CONTROLLERS:
                continue
            self.strategies[name] = CognitiveStrategy(
                name=name,
                success_count=s["success_count"],
                failure_count=s["failure_count"],
                avg_reward=s["avg_reward"],
            )
        self.current_strategy = state.get("current_strategy", "cognitive")
        if self.current_strategy in RETIRED_CONTROLLERS:
            self.current_strategy = "cognitive"


class StrategySwitcher:
    """Applies metacognitive strategy recommendations to agents."""

    @staticmethod
    def apply(
        agent, monitor: MetacognitiveMonitor, rng: random.Random | None = None
    ) -> Optional[str]:
        """Switch agent's controller_type if monitor recommends it."""
        # Phase 48: Fetch Ego Strength for metacognitive bias
        ego = 0.5
        if hasattr(agent, "narrative_self") and agent.narrative_self is not None:
            ego = agent.narrative_self.identity_traits.get("ego_strength", 0.5)

        recommendation = monitor.should_switch_strategy(ego_strength=ego, rng=rng)
        if recommendation is not None:
            agent.controller_type = recommendation
            monitor.current_strategy = recommendation
            return recommendation
        return None


__all__ = ["MetacognitiveMonitor", "StrategySwitcher", "CognitiveStrategy"]

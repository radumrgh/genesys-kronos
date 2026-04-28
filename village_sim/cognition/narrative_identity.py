from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class NarrativeEvent:
    tick: int
    event_type: str
    interpretation: str
    emotional_valence: float  # -1 (bad) to +1 (good)
    resonance: float = 1.0  # Subjective intensity multiplier


class NarrativeSelf:
    """Phase 43: Narrative identity with Ego Inflation & Resonance.

    The agent's story of itself, biased by its internal ego state.
    """

    def __init__(self, max_events: int = 100) -> None:
        self.events: list[NarrativeEvent] = []
        self.max_events = max_events
        self.identity_traits: dict[str, float] = {
            "optimism": 0.0,
            "explorer": 0.0,
            "ego_strength": 0.5,  # Baseline self-worth
            "agency": 0.5,  # Belief in internal control
            "is_in_crisis": 0.0,
            "narrative_death": 0.0,
        }
        # Phase 49: Goal Locking (Self-Fulfilling Prophecy)
        self.locked_goal: str | None = None
        self.locked_at_tick: int = 0
        self.lock_duration: int = 50  # ticks

    def add_event(
        self,
        tick: int,
        event_type: str,
        interpretation: str,
        emotional_valence: float,
        attribution: dict[str, float] | None = None,
    ) -> None:
        # Phase 43/44: Apply Resonance Filter with Self-Serving Bias
        # If we have attribution, we can bias the resonance
        effective_valence = emotional_valence
        if attribution:
            agency = attribution.get("agency", 0.5)
            luck = attribution.get("luck", 0.5)
            ego = self.identity_traits["ego_strength"]

            # Self-Serving Bias:
            # High Ego -> Internalize success (boost valence if agency is high)
            if emotional_valence > 0 and agency > 0.6:
                effective_valence *= 1.0 + ego * 0.4
            # High Ego -> Externalize failure (dampen valence if luck is low/bad luck)
            elif emotional_valence < 0 and luck < 0.4:
                effective_valence *= 1.0 - ego * 0.6

        res_valence = self._resonance_filter(effective_valence, event_type)

        # Calculate resonance intensity
        resonance = 1.0 + (abs(res_valence) * self.identity_traits["ego_strength"])

        ev = NarrativeEvent(tick, event_type, interpretation, res_valence, resonance)
        # Store attribution in metadata for trait updates
        ev.__dict__["attribution"] = attribution

        self.events.append(ev)

        if len(self.events) > self.max_events:
            self.events.pop(0)

        self._update_traits()

    def _resonance_filter(self, valence: float, event_type: str | None = None) -> float:
        """Bias valence based on ego_strength.
        Positive resonance: successes are magnified.
        Negative resonance: failures are externalized/dampened.

        For bullying/gaslighting events, low-ego victims internalize the
        negative message (inverse bias) instead of dampening it.
        """
        ego = self.identity_traits.get("ego_strength", 0.5)
        is_psychological_attack = event_type in ("bullying", "gaslighting")

        if is_psychological_attack and ego < 0.3:
            # Victim internalizes the attack: negative valence magnified
            return max(-1.2, valence * (1.0 + (0.3 - ego) * 1.5))

        if valence > 0:
            # Positive events resonate more with high ego
            return min(1.2, valence * (1.0 + ego * 0.5))
        else:
            # Negative events are dampened by high ego (denial/resilience)
            return max(-1.2, valence * (1.0 - ego * 0.4))

    def _update_traits(self) -> None:
        """Derive identity traits from recent narrative."""
        if not self.events:
            return

        recent = self.events[-20:]
        avg_valence = sum(e.emotional_valence for e in recent) / len(recent)

        # Trait: optimist vs pessimist
        self.identity_traits["optimism"] = max(-1.0, min(1.0, avg_valence))

        # Trait: explorer (diversity of event types)
        types = {e.event_type for e in recent}
        self.identity_traits["explorer"] = min(1.0, len(types) / 5.0)

        # Phase 44: Agency & Ego Dynamics
        total_agency = 0.0
        agency_count = 0
        for e in recent:
            attr = getattr(e, "attribution", None)
            if attr:
                total_agency += attr.get("agency", 0.5)
                agency_count += 1

        if agency_count > 0:
            self.identity_traits["agency"] = 0.8 * self.identity_traits[
                "agency"
            ] + 0.2 * (total_agency / agency_count)

        # Phase 43/50: Ego Dynamics
        # Ego grows with successful resonance, shrinks with sustained failure
        pos_resonance = sum(e.resonance for e in recent if e.emotional_valence > 0)
        neg_resonance = sum(e.resonance for e in recent if e.emotional_valence < 0)

        target_ego = 0.5 + (pos_resonance * 0.05) - (neg_resonance * 0.03)
        current_ego = self.identity_traits["ego_strength"]
        new_ego = 0.9 * current_ego + 0.1 * max(0.0, min(1.0, target_ego))
        self.identity_traits["ego_strength"] = new_ego

        # Phase 50: Existential Crisis Detection
        # If ego drops below 0.15 and recent valence is very negative
        if new_ego < 0.15 and avg_valence < -0.3:
            self.identity_traits["is_in_crisis"] = 1.0
        elif new_ego > 0.3:
            self.identity_traits["is_in_crisis"] = 0.0

        # Phase 50: Narrative Death (Permanent loss of agency)
        if new_ego < 0.05 and self.identity_traits["is_in_crisis"] > 0.5:
            self.identity_traits["narrative_death"] = 1.0
            self.identity_traits["agency"] = 0.0
            self.identity_traits["optimism"] = -1.0

    def lock_goal(self, goal_name: str, tick: int, myth_resonant: bool = False) -> bool:
        """Phase 49: Lock a goal if ego is high enough.

        High-ego agents with myth resonance lock their goals and ignore
        minor survival signals to persist in their mission.
        """
        ego = self.identity_traits.get("ego_strength", 0.5)
        if ego < 0.6:
            return False
        # Require higher ego if no myth resonance
        threshold = 0.65 if myth_resonant else 0.75
        if ego >= threshold:
            self.locked_goal = goal_name
            self.locked_at_tick = tick
            return True
        return False

    def unlock_goal(self) -> None:
        """Release the locked goal."""
        self.locked_goal = None
        self.locked_at_tick = 0

    def is_goal_locked(self, current_tick: int) -> bool:
        """Check if a goal is currently locked and not expired."""
        if self.locked_goal is None:
            return False
        elapsed = current_tick - self.locked_at_tick
        if elapsed > self.lock_duration:
            self.unlock_goal()
            return False
        return True

    def get_identity_summary(self) -> str:
        if not self.events:
            return "No story yet."

        parts = []
        ego = self.identity_traits.get("ego_strength", 0.5)
        opt = self.identity_traits.get("optimism", 0)

        if ego > 0.8:
            parts.append("confident and self-assured")
        elif ego < 0.3:
            parts.append("hesitant and doubtful")

        if opt > 0.3:
            parts.append("an optimist")
        elif opt < -0.3:
            parts.append("a pessimist")

        if self.identity_traits.get("explorer", 0) > 0.5:
            parts.append("an explorer")

        return (
            f"I see myself as {' and '.join(parts)}."
            if parts
            else "Still finding myself."
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "events": [
                {
                    "tick": e.tick,
                    "type": e.event_type,
                    "interp": e.interpretation,
                    "val": e.emotional_valence,
                    "res": e.resonance,
                }
                for e in self.events
            ],
            "traits": dict(self.identity_traits),
            "locked_goal": self.locked_goal,
            "locked_at_tick": self.locked_at_tick,
            "lock_duration": self.lock_duration,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.events = [
            NarrativeEvent(
                e["tick"], e["type"], e["interp"], e["val"], e.get("res", 1.0)
            )
            for e in state.get("events", [])
        ]
        self.identity_traits = dict(
            state.get(
                "traits",
                {
                    "optimism": 0.0,
                    "explorer": 0.0,
                    "ego_strength": 0.5,
                    "agency": 0.5,
                    "is_in_crisis": 0.0,
                    "narrative_death": 0.0,
                },
            )
        )
        self.locked_goal = state.get("locked_goal")
        self.locked_at_tick = state.get("locked_at_tick", 0)
        self.lock_duration = state.get("lock_duration", 50)


class IdentityInfluence:
    """Apply narrative identity to agent decision-making."""

    @staticmethod
    def apply(agent) -> dict[str, float]:
        """Return bias modifiers based on narrative identity."""
        narrative = getattr(agent, "narrative_self", None)
        if narrative is None:
            return {}

        biases = {}
        traits = narrative.identity_traits

        # Phase 43/44/50: Ego-driven biases
        ego = traits.get("ego_strength", 0.5)

        # High ego reduces fear and increases curiosity (confidence)
        # We return modifiers that will be added to the base values
        biases["fear"] = -0.3 * (ego - 0.5)
        biases["curiosity"] = 0.2 * (ego - 0.5)

        # Phase 50: Crisis/Death modifiers
        if traits.get("is_in_crisis", 0.0) > 0.5:
            biases["fear"] += 0.4  # Panic/Stress
            biases["curiosity"] -= 0.3  # Withdrawal

        if traits.get("narrative_death", 0.0) > 0.5:
            biases["fear"] = 0.8  # Total paralysis
            biases["curiosity"] = -0.5

        if traits.get("explorer", 0) > 0.5:
            biases["curiosity"] += 0.05

        if traits.get("optimism", 0) > 0.3:
            biases["fear"] -= 0.03

        return biases

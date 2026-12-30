from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class Ritual:
    """A learned ritual passed between generations."""

    ritual_id: str
    name: str
    steps: List[str]
    origin_generation: int = 0
    transmission_count: int = 0
    mutation_count: int = 0
    linked_myth_id: str | None = None
    myth_resonance: float = 0.0

    def mutate(self, rng: random.Random) -> bool:
        if not self.steps or rng.random() > 0.1:
            return False
        idx = rng.randint(0, len(self.steps) - 1)
        mutations = ["pray", "dance", "chant", "build", "gather"]
        self.steps[idx] = rng.choice(mutations)
        self.mutation_count += 1
        return True


class LanguageDrift:
    """Tracks token usage and introduces gradual language drift."""

    DRIFT_RATE = 0.05

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.token_frequency: Dict[str, int] = defaultdict(int)
        self.token_meanings: Dict[str, str] = {}
        self.drifted_tokens: Dict[str, str] = {}
        self.generation = 0

    def record_utterance(self, tokens: List[str]) -> None:
        for tok in tokens:
            self.token_frequency[tok] += 1

    def advance_generation(self) -> List[str]:
        self.generation += 1
        changed = []
        total = sum(self.token_frequency.values())
        if total == 0:
            return changed
        for tok, count in list(self.token_frequency.items()):
            freq = count / total
            if freq < self.DRIFT_RATE and self.rng.random() < 0.2:
                new_tok = f"{tok}_gen{self.generation}"
                self.drifted_tokens[tok] = new_tok
                changed.append(f"{tok} -> {new_tok}")
        self.token_frequency.clear()
        return changed

    def translate(self, token: str) -> str:
        return self.drifted_tokens.get(token, token)

    def state_dict(self) -> dict:
        return {
            "drifted_tokens": dict(self.drifted_tokens),
            "generation": self.generation,
        }

    def load_state_dict(self, state: dict) -> None:
        self.drifted_tokens = dict(state.get("drifted_tokens", {}))
        self.generation = state.get("generation", 0)


class EmergentNorm:
    """What the village concluded about an act, and how much speaks for it.

    ``observed_count`` counts the outcomes that support the rule and
    ``violation_count`` those that contradict it. ``action`` is empty for rules
    that are not about a single act.
    """

    def __init__(
        self, rule: str, observed_count: int = 1, action: str = "", forbids: bool = False
    ):
        self.rule = rule
        self.action = action
        self.forbids = forbids
        self.observed_count = observed_count
        self.violation_count = 0
        self.enforcement_count = 0

    @property
    def strength(self) -> float:
        total = self.observed_count + self.violation_count
        if total == 0:
            return 0.0
        return self.observed_count / total

    def is_broken_by(self, action: str | None) -> bool:
        return self.forbids and self.action == action


def _norm_about(action: str, forbids: bool) -> EmergentNorm:
    rule = f"Don't {action}" if forbids else f"Do {action} for positive outcomes"
    return EmergentNorm(rule, observed_count=0, action=action, forbids=forbids)


class EmergentNormsEngine:
    # how far good outcomes must outnumber bad ones, or the reverse
    NORM_THRESHOLD = 2

    def __init__(self):
        self.outcomes: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
        self.crystallized_norms: Dict[str, EmergentNorm] = {}

    def observe_interaction(
        self, action_type: str, outcome: str, participants: List[str]
    ) -> Optional[str]:
        """Count one outcome; returns a line when it settles or turns a norm."""
        counts = self.outcomes[action_type]
        counts[outcome == "conflict"] += 1
        good, bad = counts

        norm = self.crystallized_norms.get(action_type)
        news = None
        if abs(good - bad) >= self.NORM_THRESHOLD:
            forbids = bad > good
            if norm is None or norm.forbids != forbids:
                norm = _norm_about(action_type, forbids)
                self.crystallized_norms[action_type] = norm
                news = f"Norm crystallized: {norm.rule}"
        if norm is not None:
            norm.observed_count = bad if norm.forbids else good
            norm.violation_count = good if norm.forbids else bad
        return news

    def get_active_norms(self) -> List[EmergentNorm]:
        return [n for n in self.crystallized_norms.values() if n.strength > 0.5]

    def state_dict(self) -> dict:
        return {
            "outcomes": {action: list(n) for action, n in self.outcomes.items()},
            "crystallized": [
                {
                    "rule": n.rule,
                    "action": n.action,
                    "forbids": n.forbids,
                    "observed": n.observed_count,
                    "violations": n.violation_count,
                }
                for n in self.crystallized_norms.values()
            ],
        }

    def load_state_dict(self, state: dict) -> None:
        self.outcomes.clear()
        self.outcomes.update({a: list(n) for a, n in state.get("outcomes", {}).items()})
        self.crystallized_norms = {}
        for n in state.get("crystallized", []):
            words = n["rule"].split()
            # older saves only hold the sentence "Do <action> for positive outcomes"
            action = n.get("action", words[1] if words[0] == "Do" else "")
            norm = EmergentNorm(n["rule"], n["observed"], action, n.get("forbids", False))
            norm.violation_count = n.get("violations", 0)
            self.crystallized_norms[action or norm.rule] = norm
            if action and action not in self.outcomes:
                self.outcomes[action] = [norm.observed_count, norm.violation_count]


class RitualTransmission:
    def __init__(self, rng: random.Random):
        self.rng = rng
        self.rituals: Dict[str, Ritual] = {}

    def create_ritual(self, name: str, steps: List[str], generation: int = 0) -> Ritual:
        rid = f"ritual_{len(self.rituals)}_{name}"
        ritual = Ritual(
            ritual_id=rid, name=name, steps=steps, origin_generation=generation
        )
        self.rituals[rid] = ritual
        return ritual

    def transmit(self, parent_id: str, child_id: str) -> List[str]:
        transmitted = []
        for rid, ritual in list(self.rituals.items()):
            if self.rng.random() < 0.5:
                ritual.transmission_count += 1
                if self.rng.random() < 0.1:
                    ritual.mutate(self.rng)
                transmitted.append(ritual.ritual_id)
        return transmitted

    def synchronize_ritual(self, ritual_id: str, participant_ids: List[str]) -> float:
        """Phase 46: Synchronize a ritual among multiple agents.

        Boosts the myth_resonance of the ritual based on the number of participants.
        Returns the resonance boost value.
        """
        if ritual_id not in self.rituals:
            return 0.0

        ritual = self.rituals[ritual_id]
        boost = len(participant_ids) * 0.05
        ritual.myth_resonance = min(1.0, ritual.myth_resonance + boost)
        ritual.transmission_count += len(participant_ids)

        return boost

    def state_dict(self) -> dict:
        return {
            "rituals": [
                {
                    "id": r.ritual_id,
                    "name": r.name,
                    "steps": r.steps,
                    "origin": r.origin_generation,
                    "transmissions": r.transmission_count,
                    "mutations": r.mutation_count,
                }
                for r in self.rituals.values()
            ]
        }

    def load_state_dict(self, state: dict) -> None:
        self.rituals = {}
        for r in state.get("rituals", []):
            ritual = Ritual(
                ritual_id=r["id"],
                name=r["name"],
                steps=r["steps"],
                origin_generation=r.get("origin", 0),
                transmission_count=r.get("transmissions", 0),
                mutation_count=r.get("mutations", 0),
            )
            self.rituals[ritual.ritual_id] = ritual


class CulturalRevolutionEngine:
    """Tier 3: Cultural revolution dynamics.

    Detects norm conflicts, triggers social upheaval periods,
    and synthesizes new norms from the ashes of old ones.
    """

    CONFLICT_THRESHOLD = 0.4  # strength difference that triggers conflict
    UPHEAVAL_DURATION = 50  # ticks

    def __init__(self, rng=None):
        self.rng = rng or random.Random()
        self.upheaval_active = False
        self.upheaval_tick_start = 0
        self.upheaval_location = None
        self.conflict_log: list[dict[str, Any]] = []
        self.synthesized_norms: list[str] = []

    def detect_norm_conflict(self, norms: list[EmergentNorm]) -> dict[str, Any] | None:
        """Detect conflicting norms (e.g., 'do X' vs 'don't X')."""
        for i, n1 in enumerate(norms):
            for n2 in norms[i + 1 :]:
                if self._norms_conflict(n1, n2):
                    return {
                        "norm_a": n1.rule,
                        "norm_b": n2.rule,
                        "strength_a": n1.strength,
                        "strength_b": n2.strength,
                    }
        return None

    @staticmethod
    def _norms_conflict(n1: EmergentNorm, n2: EmergentNorm) -> bool:
        """Simple heuristic: one norm contains 'don't' and the other the same action."""
        r1, r2 = n1.rule.lower(), n2.rule.lower()
        # Extract action keywords
        words1 = set(r1.split()) - {"do", "don't", "for", "positive", "outcomes"}
        words2 = set(r2.split()) - {"do", "don't", "for", "positive", "outcomes"}
        overlap = words1 & words2
        has_negation1 = "don't" in r1 or "avoid" in r1 or "restrict" in r1
        has_negation2 = "don't" in r2 or "avoid" in r2 or "restrict" in r2
        return bool(overlap) and (has_negation1 != has_negation2)

    def trigger_upheaval(
        self, conflict: dict[str, Any], tick: int, location: str | None = None
    ) -> str:
        """Begin a cultural upheaval period."""
        self.upheaval_active = True
        self.upheaval_tick_start = tick
        self.upheaval_location = location
        self.conflict_log.append(
            {
                "tick": tick,
                "conflict": conflict,
                "location": location,
            }
        )
        return (
            f"Cultural upheaval begins at {location or 'the village'}: "
            f"'{conflict['norm_a']}' vs '{conflict['norm_b']}'"
        )

    def tick_upheaval(self, tick: int, norms_engine: EmergentNormsEngine) -> str | None:
        """Advance upheaval state; if duration elapsed, synthesize new norm."""
        if not self.upheaval_active:
            return None
        elapsed = tick - self.upheaval_tick_start
        if elapsed >= self.UPHEAVAL_DURATION:
            return self._resolve_upheaval(norms_engine)
        return None

    def _resolve_upheaval(self, norms_engine: EmergentNormsEngine) -> str:
        """Synthesize a new norm from conflicting old norms."""
        self.upheaval_active = False
        if not self.conflict_log:
            return "Upheaval fizzled out."

        last_conflict = self.conflict_log[-1]
        na, nb = (
            last_conflict["conflict"]["norm_a"],
            last_conflict["conflict"]["norm_b"],
        )

        # Synthesis: conditional norm combining both
        nb_clean = nb.replace("don't ", "").replace("avoid ", "")
        new_rule = f"Conditional: {na} unless {nb_clean} is unsafe"

        # Add to norms engine as a high-strength crystallized norm
        key = f"synthesized->{new_rule}"
        new_norm = EmergentNorm(rule=new_rule, observed_count=10)
        new_norm.violation_count = 0
        norms_engine.crystallized_norms[key] = new_norm
        self.synthesized_norms.append(new_rule)

        return f"Revolution resolved: new norm '{new_rule}'"


__all__ = [
    "LanguageDrift",
    "EmergentNormsEngine",
    "EmergentNorm",
    "RitualTransmission",
    "Ritual",
    "CulturalRevolutionEngine",
]

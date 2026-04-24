from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional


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
    def __init__(self, rule: str, observed_count: int = 1):
        self.rule = rule
        self.observed_count = observed_count
        self.violation_count = 0
        self.enforcement_count = 0

    @property
    def strength(self) -> float:
        total = self.observed_count + self.violation_count
        if total == 0:
            return 0.0
        return self.observed_count / total


class EmergentNormsEngine:
    NORM_THRESHOLD = 2  # Fix 2: Reduced from 5 for faster crystallization

    def __init__(self):
        self.potential_norms: Dict[str, int] = defaultdict(int)
        self.crystallized_norms: Dict[str, EmergentNorm] = {}

    def observe_interaction(
        self, action_type: str, outcome: str, participants: List[str]
    ) -> Optional[str]:
        key = f"{action_type}->{outcome}"
        if outcome == "success":
            self.potential_norms[key] += 1
        elif outcome == "conflict":
            self.potential_norms[key] -= 1
            # Conflicts violate the norm for this action_type
            success_key = f"{action_type}->success"
            if success_key in self.crystallized_norms:
                self.crystallized_norms[success_key].violation_count += 1
        if (
            key not in self.crystallized_norms
            and self.potential_norms[key] >= self.NORM_THRESHOLD
        ):
            norm = EmergentNorm(
                rule=f"Do {action_type} for positive outcomes",
                observed_count=self.potential_norms[key],
            )
            self.crystallized_norms[key] = norm
            return f"Norm crystallized: {norm.rule}"
        return None

    def get_active_norms(self) -> List[EmergentNorm]:
        return [n for n in self.crystallized_norms.values() if n.strength > 0.5]

    def state_dict(self) -> dict:
        return {
            "crystallized": [
                {
                    "rule": n.rule,
                    "observed": n.observed_count,
                    "violations": n.violation_count,
                }
                for n in self.crystallized_norms.values()
            ]
        }

    def load_state_dict(self, state: dict) -> None:
        self.crystallized_norms = {}
        for n in state.get("crystallized", []):
            norm = EmergentNorm(rule=n["rule"], observed_count=n["observed"])
            norm.violation_count = n.get("violations", 0)
            key = f"{n['rule']}"
            self.crystallized_norms[key] = norm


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
        for ritual in self.rituals.values():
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


__all__ = [
    "LanguageDrift",
    "EmergentNormsEngine",
    "EmergentNorm",
    "RitualTransmission",
    "Ritual",
]

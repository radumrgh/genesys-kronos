from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from village_sim.cognition.evolutionary_pressure import FitnessSnapshot


@dataclass
class EvolvedStrategy:
    """A strategy extracted from a high-fitness agent.

    Stored in evolutionary memory and can be reactivated in offspring.
    """

    strategy_id: str
    description: str  # e.g., "gather_stone_then_craft_pickaxe"
    components: List[str]  # ["gather", "stone", "craft", "pickaxe"]
    avg_fitness: float
    generation: int
    observed_count: int = 1
    confidence: float = 0.5


class EvolutionaryMemory:
    """Cross-generational memory for high-fitness strategies.

    Bridges EvolutionaryPressure with HierarchicalMemory by extracting
    successful behavioral patterns from top-performing agents and making
    them available to future generations.

    Key mechanisms:
    1. Hall of Fame: stores top strategies with fitness > threshold
    2. Strategy extraction: analyzes agent behavior to find patterns
    3. Reactivation: offspring inherit/adopt strategies from ancestors
    4. Confidence decay: old strategies lose relevance unless reinforced
    """

    FITNESS_THRESHOLD = 80.0
    HALL_OF_FAME_SIZE = 20
    CONFIDENCE_DECAY = 0.02
    CONFIDENCE_REINFORCE = 0.05

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.hall_of_fame: List[EvolvedStrategy] = []
        self._strategy_index: Dict[str, EvolvedStrategy] = {}
        self._generation = 0

    def archive_generation(
        self, fitness_snapshots: Dict[str, FitnessSnapshot], agents: list
    ) -> List[str]:
        """Archive top strategies from the current generation.

        Returns list of archived strategy descriptions.
        """
        self._generation += 1
        archived: List[str] = []

        # Sort by fitness
        sorted_snaps = sorted(
            fitness_snapshots.items(),
            key=lambda x: x[1].total_fitness,
            reverse=True,
        )

        # Extract strategies from top 20%
        top_count = max(1, len(sorted_snaps) // 5)
        for agent_id, snap in sorted_snaps[:top_count]:
            strategy = self._extract_strategy(agent_id, snap, agents)
            if strategy is None:
                continue

            existing = self._strategy_index.get(strategy.strategy_id)
            if existing is not None:
                # Reinforce existing strategy
                existing.observed_count += 1
                existing.avg_fitness = (
                    existing.avg_fitness * existing.observed_count + snap.total_fitness
                ) / (existing.observed_count + 1)
                existing.confidence = min(
                    1.0, existing.confidence + self.CONFIDENCE_REINFORCE
                )
                existing.generation = self._generation
                archived.append(
                    f"Reinforced {strategy.strategy_id} (fitness={snap.total_fitness:.1f})"
                )
            elif snap.total_fitness >= self.FITNESS_THRESHOLD:
                # New strategy entering Hall of Fame
                strategy.generation = self._generation
                self._add_to_hall_of_fame(strategy)
                archived.append(
                    f"Archived {strategy.strategy_id} (fitness={snap.total_fitness:.1f})"
                )

        # Decay confidence of old strategies
        self._decay_confidence()

        return archived

    def _extract_strategy(
        self,
        agent_id: str,
        snap: FitnessSnapshot,
        agents: list,
    ) -> Optional[EvolvedStrategy]:
        """Extract a strategy description from an agent's behavior."""
        agent = None
        for a in agents:
            if a.agent_id == agent_id:
                agent = a
                break
        if agent is None:
            return None

        # Build strategy description from agent state
        components = []
        if snap.resources_gathered > 10:
            components.append("gather")
        if snap.structures_built > 0:
            components.append("build")
        if snap.tools_crafted > 0:
            components.append("craft")
        if snap.social_connections > 2:
            components.append("socialize")
        if snap.offspring_count > 0:
            components.append("reproduce")

        if len(components) < 2:
            return None

        strategy_id = "_".join(components)
        description = f"{' then '.join(components)}"

        return EvolvedStrategy(
            strategy_id=strategy_id,
            description=description,
            components=components,
            avg_fitness=snap.total_fitness,
            generation=self._generation,
        )

    def _add_to_hall_of_fame(self, strategy: EvolvedStrategy) -> None:
        """Add strategy to Hall of Fame, evicting weakest if full."""
        self.hall_of_fame.append(strategy)
        self._strategy_index[strategy.strategy_id] = strategy

        if len(self.hall_of_fame) > self.HALL_OF_FAME_SIZE:
            # Evict weakest (lowest confidence × fitness)
            self.hall_of_fame.sort(key=lambda s: s.confidence * s.avg_fitness)
            evicted = self.hall_of_fame.pop(0)
            self._strategy_index.pop(evicted.strategy_id, None)

    def _decay_confidence(self) -> None:
        """Decay confidence of all strategies not reinforced this generation."""
        for strategy in self.hall_of_fame:
            if strategy.generation < self._generation:
                strategy.confidence = max(
                    0.0, strategy.confidence - self.CONFIDENCE_DECAY
                )

        # Remove strategies with zero confidence
        self.hall_of_fame = [s for s in self.hall_of_fame if s.confidence > 0.0]
        self._strategy_index = {s.strategy_id: s for s in self.hall_of_fame}

    def suggest_strategy(
        self,
        current_fitness: float,
        n_suggestions: int = 3,
    ) -> List[EvolvedStrategy]:
        """Suggest strategies for an agent based on current fitness.

        If fitness is low, suggest high-confidence strategies.
        If fitness is high, explore less common strategies.
        """
        if not self.hall_of_fame:
            return []

        if current_fitness < self.FITNESS_THRESHOLD:
            # Low fitness: copy the best
            candidates = sorted(
                self.hall_of_fame,
                key=lambda s: s.confidence * s.avg_fitness,
                reverse=True,
            )
        else:
            # High fitness: try diverse strategies
            candidates = sorted(
                self.hall_of_fame,
                key=lambda s: s.observed_count,
            )

        return candidates[:n_suggestions]

    def apply_strategy_to_agent(self, agent, strategy: EvolvedStrategy) -> bool:
        """Apply a learned strategy to an agent (e.g., adjust weights).

        Returns True if the agent successfully adopted the strategy.
        """
        if not hasattr(agent, "genetic_weights"):
            return False

        # Adjust genetic weights towards the strategy's implied behavior
        if "gather" in strategy.components:
            agent.genetic_weights["hunger"] = min(
                2.0, agent.genetic_weights.get("hunger", 0.5) + 0.1
            )
        if "socialize" in strategy.components:
            agent.genetic_weights["social"] = min(
                2.0, agent.genetic_weights.get("social", 0.5) + 0.1
            )
        if "build" in strategy.components:
            agent.genetic_weights["calm"] = min(
                2.0, agent.genetic_weights.get("calm", 0.5) + 0.05
            )

        # Mark strategy adoption
        if not hasattr(agent, "active_strategies"):
            agent.active_strategies = []
        agent.active_strategies.append(strategy.strategy_id)

        return True

    def get_hall_of_fame(self) -> List[EvolvedStrategy]:
        """Return current Hall of Fame sorted by confidence × fitness."""
        return sorted(
            self.hall_of_fame,
            key=lambda s: s.confidence * s.avg_fitness,
            reverse=True,
        )

    def generational_summary(self) -> str:
        """Return summary of evolutionary memory state."""
        if not self.hall_of_fame:
            return "Hall of Fame is empty."
        top = self.get_hall_of_fame()[0]
        return (
            f"Gen {self._generation}: Hall of Fame has {len(self.hall_of_fame)} strategies, "
            f"best='{top.strategy_id}' (fitness={top.avg_fitness:.1f}, conf={top.confidence:.2f})"
        )

    def state_dict(self) -> dict:
        return {
            "generation": self._generation,
            "strategies": [
                {
                    "strategy_id": s.strategy_id,
                    "description": s.description,
                    "components": s.components,
                    "avg_fitness": s.avg_fitness,
                    "generation": s.generation,
                    "observed_count": s.observed_count,
                    "confidence": s.confidence,
                }
                for s in self.hall_of_fame
            ],
        }

    def load_state_dict(self, state: dict) -> None:
        self._generation = state.get("generation", 0)
        self.hall_of_fame = []
        self._strategy_index = {}
        for s in state.get("strategies", []):
            strategy = EvolvedStrategy(
                strategy_id=s["strategy_id"],
                description=s["description"],
                components=s["components"],
                avg_fitness=s["avg_fitness"],
                generation=s["generation"],
                observed_count=s["observed_count"],
                confidence=s["confidence"],
            )
            self.hall_of_fame.append(strategy)
            self._strategy_index[strategy.strategy_id] = strategy


__all__ = ["EvolutionaryMemory", "EvolvedStrategy"]

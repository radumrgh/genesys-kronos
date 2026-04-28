from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from village_sim.world.models import GridPosition


@dataclass
class FitnessSnapshot:
    """Fitness metrics for an agent at a point in time."""

    agent_id: str
    survival_ticks: int = 0
    resources_gathered: int = 0
    structures_built: int = 0
    social_connections: int = 0
    tools_crafted: int = 0
    recipes_discovered: int = 0
    combat_wins: int = 0
    offspring_count: int = 0

    @property
    def total_fitness(self) -> float:
        """Composite fitness score."""
        return (
            self.survival_ticks * 0.3
            + self.resources_gathered * 2.0
            + self.structures_built * 10.0
            + self.social_connections * 5.0
            + self.tools_crafted * 3.0
            + self.recipes_discovered * 5.0
            + self.combat_wins * 2.0
            + self.offspring_count * 15.0
        )


class EvolutionaryPressure:
    """Self-play and evolutionary pressure system.

    Key mechanisms:
    1. Finite resources — blocks do not regenerate infinitely
    2. Fitness-based selection — agents with higher fitness reproduce more
    3. Genetic mutation — offspring get slightly mutated genetic_weights
    4. Competitive pressure — limited carrying capacity forces competition

    This creates an open-ended evolutionary process where successful
    strategies (cooperation, exploration, tool use) emerge naturally.
    """

    MAX_POPULATION = 20
    MUTATION_RATE = 0.15
    MUTATION_STRENGTH = 0.1
    REPRODUCTION_FITNESS_THRESHOLD = 50.0
    CARRYING_CAPACITY_PENALTY = 0.02

    def __init__(self, rng: random.Random):
        self.rng = rng
        self._fitness_history: Dict[str, List[FitnessSnapshot]] = {}
        self._current_fitness: Dict[str, FitnessSnapshot] = {}
        self._generation = 0

    def evaluate_agent(self, agent) -> FitnessSnapshot:
        """Compute fitness snapshot for an agent."""
        snap = FitnessSnapshot(
            agent_id=agent.agent_id,
            survival_ticks=agent.age,
            resources_gathered=sum(agent.inventory.values()),
            structures_built=getattr(agent, "structures_built", 0),
            social_connections=len(agent.trust),
            tools_crafted=len(getattr(agent, "artifacts", [])),
            recipes_discovered=len(getattr(agent, "discovered_macros", [])),
            offspring_count=getattr(agent, "offspring_count", 0),
            combat_wins=getattr(agent, "combat_wins", 0),
        )
        self._current_fitness[agent.agent_id] = snap
        if agent.agent_id not in self._fitness_history:
            self._fitness_history[agent.agent_id] = []
        self._fitness_history[agent.agent_id].append(snap)
        return snap

    def evaluate_population(self, agents: list) -> Dict[str, FitnessSnapshot]:
        """Evaluate fitness for all living agents."""
        for agent in agents:
            if getattr(agent, "is_alive", True):
                self.evaluate_agent(agent)
        return dict(self._current_fitness)

    def select_for_reproduction(self, agents: list) -> List[tuple]:
        """Select agent pairs for reproduction based on fitness.

        Returns list of (parent1, parent2) tuples.
        """
        living = [a for a in agents if getattr(a, "is_alive", True)]
        if len(living) < 2:
            return []

        # Check carrying capacity
        over_capacity = max(0, len(living) - self.MAX_POPULATION)
        if over_capacity > 0:
            # Above capacity — reduce reproduction chance
            if self.rng.random() > 0.3:
                return []

        # Compute fitness scores
        fitness_scores = []
        for agent in living:
            snap = self._current_fitness.get(agent.agent_id)
            if snap is None:
                snap = self.evaluate_agent(agent)
            fitness_scores.append((agent, snap.total_fitness))

        # Sort by fitness
        fitness_scores.sort(key=lambda x: x[1], reverse=True)

        # Top 50% are eligible
        eligible = fitness_scores[: max(1, len(fitness_scores) // 2)]
        if not eligible:
            return []

        # Pair up randomly from eligible
        pairs = []
        agents_list = [a for a, _ in eligible]
        self.rng.shuffle(agents_list)

        for i in range(0, len(agents_list) - 1, 2):
            a1 = agents_list[i]
            a2 = agents_list[i + 1]
            # Both must meet threshold
            f1 = self._current_fitness.get(a1.agent_id, FitnessSnapshot(a1.agent_id))
            f2 = self._current_fitness.get(a2.agent_id, FitnessSnapshot(a2.agent_id))
            if (
                f1.total_fitness >= self.REPRODUCTION_FITNESS_THRESHOLD
                and f2.total_fitness >= self.REPRODUCTION_FITNESS_THRESHOLD
            ):
                if a1.can_reproduce(0) and a2.can_reproduce(0):  # Simplified tick check
                    pairs.append((a1, a2))

        return pairs

    def mutate_offspring(self, child_agent) -> None:
        """Apply genetic mutation to a newborn agent's weights."""
        if not hasattr(child_agent, "genetic_weights"):
            return

        weights = child_agent.genetic_weights
        for key in weights:
            if self.rng.random() < self.MUTATION_RATE:
                delta = self.rng.gauss(0, self.MUTATION_STRENGTH)
                weights[key] = max(0.0, min(2.0, weights[key] + delta))

    def apply_environmental_pressure(self, agents: list) -> List[str]:
        """Apply carrying-capacity penalties when population is high."""
        living = [a for a in agents if getattr(a, "is_alive", True)]
        logs = []

        if len(living) > self.MAX_POPULATION:
            # Resource scarcity: increase hunger/fatigue faster
            penalty = self.CARRYING_CAPACITY_PENALTY * (
                len(living) - self.MAX_POPULATION
            )
            for agent in living:
                agent.hunger = min(1.0, agent.hunger + penalty)
                agent.fatigue = min(1.0, agent.fatigue + penalty)
            logs.append(
                f"evolution  -> carrying capacity exceeded ({len(living)}/{self.MAX_POPULATION}), "
                f"hunger/fatigue penalty +{penalty:.3f}"
            )

        return logs

    def get_leaderboard(self, top_k: int = 5) -> List[tuple]:
        """Return top-k agents by fitness."""
        scored = [
            (agent_id, snap.total_fitness)
            for agent_id, snap in self._current_fitness.items()
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def generational_summary(self) -> str:
        """Return a summary string of the current generation."""
        if not self._current_fitness:
            return "No fitness data yet."

        fitnesses = [s.total_fitness for s in self._current_fitness.values()]
        avg_fit = sum(fitnesses) / len(fitnesses)
        max_fit = max(fitnesses)
        top = self.get_leaderboard(1)
        top_id = top[0][0] if top else "none"

        return (
            f"Gen {self._generation}: pop={len(fitnesses)}, "
            f"avg_fitness={avg_fit:.1f}, max={max_fit:.1f}, leader={top_id}"
        )

    def advance_generation(self) -> None:
        """Advance generation counter and archive current fitness."""
        self._generation += 1
        self._current_fitness.clear()

    def state_dict(self) -> dict:
        return {
            "generation": self._generation,
            "fitness_history": {
                aid: [
                    {
                        "survival_ticks": s.survival_ticks,
                        "resources_gathered": s.resources_gathered,
                        "total_fitness": s.total_fitness,
                    }
                    for s in snaps[-10:]  # Keep last 10 snapshots
                ]
                for aid, snaps in self._fitness_history.items()
            },
        }

    def load_state_dict(self, state: dict) -> None:
        self._generation = state.get("generation", 0)
        # Fitness history is best-effort restored
        self._fitness_history = {}
        for aid, snaps in state.get("fitness_history", {}).items():
            self._fitness_history[aid] = [
                FitnessSnapshot(
                    agent_id=aid,
                    survival_ticks=s.get("survival_ticks", 0),
                    resources_gathered=s.get("resources_gathered", 0),
                )
                for s in snaps
            ]


class ResourceDepletion:
    """Manages finite resources in the voxel world."""

    def __init__(self, world, regen_rate: float = 0.001):
        self.world = world
        self.regen_rate = regen_rate
        self._depleted_blocks: set = set()

    def on_harvest(self, position: GridPosition) -> None:
        """Mark a block as depleted when harvested."""
        self._depleted_blocks.add((position.x, position.y, position.z))

    def tick_regeneration(self) -> int:
        """Attempt to regenerate some depleted blocks. Returns count regenerated."""
        if self.world.voxel_world is None:
            return 0

        regenerated = 0
        to_remove = []

        for x, y, z in list(self._depleted_blocks):
            if self.rng.random() < self.regen_rate:
                # Regenerate with original block type (simplified: dirt/grass)
                from village_sim.voxel import BlockType

                self.world.voxel_world.set_block(x, y, z, BlockType.GRASS)
                to_remove.append((x, y, z))
                regenerated += 1

        for coord in to_remove:
            self._depleted_blocks.discard(coord)

        return regenerated

    @property
    def rng(self):
        return random.Random(42)


__all__ = [
    "EvolutionaryPressure",
    "FitnessSnapshot",
    "ResourceDepletion",
]

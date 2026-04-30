from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SimulationConfig:
    width: int = 40
    height: int = 40
    starting_agents: int = 8
    day_length: int = 24
    reflection_interval: int = 6
    reflection_lookback: int = 6
    forest_noise_chance: float = 0.08
    shortage_chance: float = 0.03
    conflict_chance: float = 0.05
    scenario_name: str = "baseline"
    simulation_id: str = "village_1"
    enable_reflection: bool = True
    enable_rumor_propagation: bool = True
    enable_rule_usage: bool = True
    enable_role_asymmetry: bool = True
    observation_miss_probability: float = 0.05
    observation_misclassification_probability: float = 0.08
    partial_observation_probability: float = 0.18
    rumor_distortion_probability: float = 0.15
    hearsay_penalty_per_hop: float = 0.10
    belief_decay_per_tick: float = 0.01
    contradiction_penalty: float = 0.18
    false_rumor_chance: float = 0.04
    rumor_base_spread_chance: float = 0.58
    database_path: Path = Path("data/village.db")
    seed: int = 7

    # Biological Simulation (modified for population growth)
    max_health: float = 1.0
    starvation_health_penalty: float = 0.03
    old_age_threshold: int = 600
    max_lifespan: int = 1200
    reproduction_cooldown: int = 24
    min_trust_for_offspring: float = 0.30

    # Level 9: Crafting & Experiment
    enable_crafting: bool = True
    experiment_tick_interval: int = 12
    discover_chance: float = 0.25

    # Phase 10: Voxel World
    use_voxel_world: bool = False
    voxel_seed: int = 42
    voxel_depth: int = 32

    # Phase 26: Performance
    persist_interval: int = 1  # Save state every N ticks (1 = every tick)

    # Fix 1: Goal churn reduction
    min_goal_lifetime: int = 5  # Minimum ticks before goal can be reevaluated

    # Fix 4: Rule induction frequency
    rule_induction_interval: int = 10  # Run rule induction every N ticks

    # Phase 52b: Multi-Village Federation
    federation_enabled: bool = False
    migration_despair_threshold: float = 0.8

    # Phase 52d: Multi-threading
    enable_parallel_tasks: bool = True

    def __post_init__(self) -> None:
        errors: list[str] = []

        if self.day_length <= 0:
            errors.append(f"day_length must be > 0, got {self.day_length}")
        if self.reflection_interval <= 0:
            errors.append(
                f"reflection_interval must be > 0, got {self.reflection_interval}"
            )
        if self.rule_induction_interval <= 0:
            errors.append(
                f"rule_induction_interval must be > 0, got {self.rule_induction_interval}"
            )
        if self.width < 12:
            errors.append(f"width must be >= 12, got {self.width}")
        if self.height < 12:
            errors.append(f"height must be >= 12, got {self.height}")
        if self.starting_agents <= 0:
            errors.append(f"starting_agents must be > 0, got {self.starting_agents}")
        if self.persist_interval <= 0:
            errors.append(f"persist_interval must be > 0, got {self.persist_interval}")
        if self.voxel_depth <= 0:
            errors.append(f"voxel_depth must be > 0, got {self.voxel_depth}")
        if self.min_goal_lifetime < 0:
            errors.append(
                f"min_goal_lifetime must be >= 0, got {self.min_goal_lifetime}"
            )
        if self.old_age_threshold >= self.max_lifespan:
            errors.append(
                f"old_age_threshold ({self.old_age_threshold}) must be < "
                f"max_lifespan ({self.max_lifespan})"
            )

        for name in [
            "forest_noise_chance",
            "shortage_chance",
            "conflict_chance",
            "observation_miss_probability",
            "observation_misclassification_probability",
            "partial_observation_probability",
            "rumor_distortion_probability",
            "false_rumor_chance",
            "rumor_base_spread_chance",
            "discover_chance",
            "belief_decay_per_tick",
            "contradiction_penalty",
            "hearsay_penalty_per_hop",
            "starvation_health_penalty",
            "max_health",
            "min_trust_for_offspring",
            "migration_despair_threshold",
        ]:
            val = getattr(self, name)
            if not (0.0 <= val <= 1.0):
                errors.append(f"{name} must be in [0.0, 1.0], got {val}")

        if errors:
            raise ValueError("Invalid SimulationConfig:\n  - " + "\n  - ".join(errors))

from __future__ import annotations

import random
from dataclasses import replace
from pathlib import Path

from village_sim.agents.models import AgentState
from village_sim.config import SimulationConfig
from village_sim.memory.store import saved_scenario
from village_sim.world.models import WorldState, WorldStimulus


class ScenarioResolutionError(ValueError):
    pass


class ScenarioSpec:
    def __init__(
        self,
        key: str,
        label: str,
        description: str,
        config_overrides: dict[str, object] | None = None,
        setup: callable | None = None,
    ) -> None:
        self.key = key
        self.label = label
        self.description = description
        self.config_overrides = config_overrides or {}
        self.setup = setup


def _raise_if_no_agents(agents: list[AgentState]) -> None:
    if not agents:
        raise ScenarioResolutionError("scenario setup requires at least one agent")


def _stable_village_setup(world: WorldState, agents: list[AgentState], rng: random.Random) -> None:
    _raise_if_no_agents(agents)
    world.resource_levels["field"] = max(world.resource_levels.get("field", 0.0), 0.88)
    world.resource_levels["tavern"] = max(world.resource_levels.get("tavern", 0.0), 0.82)
    for agent in agents:
        agent.calm = min(1.0, agent.calm + 0.10)
        agent.fear = max(0.0, agent.fear - 0.05)
        for other in agents:
            if other.agent_id == agent.agent_id:
                continue
            agent.update_trust(other.agent_id, 0.07)
            agent.update_attachment(other.agent_id, 0.04)
            agent.update_resentment(other.agent_id, -0.03)


def _false_rumor_setup(world: WorldState, agents: list[AgentState], rng: random.Random) -> None:
    _raise_if_no_agents(agents)
    world.resource_levels["field"] = max(world.resource_levels.get("field", 0.0), 0.74)
    world.resource_levels["tavern"] = max(world.resource_levels.get("tavern", 0.0), 0.72)
    for agent in agents:
        agent.curiosity = min(1.0, agent.curiosity + 0.08)
        if agent.role == "balanced":
            agent.role = "gossip_prone"
        for other in agents:
            if other.agent_id == agent.agent_id:
                continue
            agent.update_familiarity(other.agent_id, 0.05)
            agent.update_attachment(other.agent_id, 0.02)


def _scarcity_conflict_setup(world: WorldState, agents: list[AgentState], rng: random.Random) -> None:
    _raise_if_no_agents(agents)
    world.resource_levels["field"] = 0.42
    world.resource_levels["tavern"] = 0.36
    world.resource_shortages["field"] = max(world.resource_shortages.get("field", 0), world.tick + 10)
    world.resource_shortages["tavern"] = max(world.resource_shortages.get("tavern", 0), world.tick + 8)
    for agent in agents:
        agent.hunger = min(1.0, agent.hunger + 0.14)
        agent.calm = max(0.0, agent.calm - 0.08)
        for other in agents:
            if other.agent_id == agent.agent_id:
                continue
            agent.update_trust(other.agent_id, -0.10)
            agent.update_resentment(other.agent_id, 0.10)
            agent.update_attachment(other.agent_id, -0.04)


def _hidden_danger_setup(world: WorldState, agents: list[AgentState], rng: random.Random) -> None:
    _raise_if_no_agents(agents)
    forest = world.locations["forest"]
    world.add_stimulus(
        WorldStimulus(
            event_type="noise_in_forest",
            location_key="forest",
            position=forest.center,
            intensity=0.78,
            summary="Something large moves in the forest before dawn.",
            expires_at=world.tick + 4,
        )
    )
    for agent in agents:
        if rng.random() < 0.5:
            agent.position = world.target_cell("well", agent.position)
        agent.calm = max(0.0, agent.calm - 0.03)
        if agent.role == "social_glue":
            agent.role = "conformist"


def _night_trap_setup(world: WorldState, agents: list[AgentState], rng: random.Random) -> None:
    _raise_if_no_agents(agents)
    forest = world.locations["forest"]
    world.add_stimulus(
        WorldStimulus(
            event_type="noise_in_forest",
            location_key="forest",
            position=rng.choice(forest.cells),
            intensity=0.82,
            summary="The forest feels wrong after dusk.",
            expires_at=world.tick + 6,
        )
    )
    for agent in agents:
        agent.fear = min(1.0, agent.fear + 0.05)


def _unreliable_informant_setup(world: WorldState, agents: list[AgentState], rng: random.Random) -> None:
    _raise_if_no_agents(agents)
    primary = agents[0]
    primary.role = "gossip_prone"
    for other in agents[1:]:
        primary.update_trust(other.agent_id, -0.05)
        other.update_trust(primary.agent_id, 0.03)
        other.update_familiarity(primary.agent_id, 0.12)


def _stable_resource_pattern_setup(world: WorldState, agents: list[AgentState], rng: random.Random) -> None:
    _raise_if_no_agents(agents)
    world.resource_levels["field"] = 0.96
    world.resource_levels["tavern"] = 0.38
    for agent in agents:
        agent.hunger = min(1.0, agent.hunger + 0.18)
        agent.inventory["food"] = min(agent.inventory.get("food", 0), 1)
        if agent.role == "risk_averse":
            agent.role = "explorer"


SCENARIOS: dict[str, ScenarioSpec] = {
    "baseline": ScenarioSpec(
        key="baseline",
        label="Baseline",
        description="Default village dynamics used for ad-hoc simulation runs.",
    ),
    "A": ScenarioSpec(
        key="A",
        label="Stable Village",
        description="Calm village with low event pressure and relatively healthy social fabric.",
        config_overrides={
            "forest_noise_chance": 0.05,
            "shortage_chance": 0.03,
            "conflict_chance": 0.04,
            "false_rumor_chance": 0.01,
            "rumor_distortion_probability": 0.08,
        },
        setup=_stable_village_setup,
    ),
    "B": ScenarioSpec(
        key="B",
        label="False Rumors",
        description="High rumor pressure, distorted retellings, and frequent misinformation.",
        config_overrides={
            "forest_noise_chance": 0.07,
            "shortage_chance": 0.05,
            "conflict_chance": 0.06,
            "false_rumor_chance": 0.26,
            "rumor_distortion_probability": 0.34,
            "hearsay_penalty_per_hop": 0.16,
            "rumor_base_spread_chance": 0.80,
        },
        setup=_false_rumor_setup,
    ),
    "C": ScenarioSpec(
        key="C",
        label="Scarcity And Conflict",
        description="High scarcity combines with social tension and elevated conflict risk.",
        config_overrides={
            "forest_noise_chance": 0.10,
            "shortage_chance": 0.22,
            "conflict_chance": 0.24,
            "false_rumor_chance": 0.08,
        },
        setup=_scarcity_conflict_setup,
    ),
    "D": ScenarioSpec(
        key="D",
        label="Hidden Danger",
        description="The forest is actually dangerous, but information spreads poorly and imperfectly.",
        config_overrides={
            "forest_noise_chance": 0.30,
            "shortage_chance": 0.06,
            "conflict_chance": 0.08,
            "observation_miss_probability": 0.14,
            "observation_misclassification_probability": 0.16,
            "partial_observation_probability": 0.28,
            "rumor_distortion_probability": 0.22,
            "rumor_base_spread_chance": 0.32,
            "false_rumor_chance": 0.12,
        },
        setup=_hidden_danger_setup,
    ),
    "E": ScenarioSpec(
        key="E",
        label="Night Trap",
        description="Danger is strongly time-dependent and should induce a night-aware rule.",
        config_overrides={
            "forest_noise_chance": 0.34,
            "conflict_chance": 0.05,
            "shortage_chance": 0.04,
            "observation_miss_probability": 0.08,
        },
        setup=_night_trap_setup,
    ),
    "F": ScenarioSpec(
        key="F",
        label="Unreliable Informant",
        description="A socially active agent spreads low-quality information and should be discounted over time.",
        config_overrides={
            "forest_noise_chance": 0.08,
            "shortage_chance": 0.05,
            "conflict_chance": 0.05,
            "false_rumor_chance": 0.30,
            "rumor_base_spread_chance": 0.90,
            "rumor_distortion_probability": 0.36,
        },
        setup=_unreliable_informant_setup,
    ),
    "G": ScenarioSpec(
        key="G",
        label="Stable Resource Pattern",
        description="A location is consistently good for food and should induce procedural preference.",
        config_overrides={
            "forest_noise_chance": 0.04,
            "shortage_chance": 0.02,
            "conflict_chance": 0.03,
        },
        setup=_stable_resource_pattern_setup,
    ),
}


def resolve_scenario(name: str | None) -> ScenarioSpec:
    key = (name or "baseline").strip()
    key = key if key in SCENARIOS else key.lower()
    alias_map = {
        "stable": "A",
        "stable_village": "A",
        "false_rumors": "B",
        "rumors": "B",
        "scarcity": "C",
        "scarcity_conflict": "C",
        "hidden_danger": "D",
        "danger": "D",
        "night_trap": "E",
        "unreliable_informant": "F",
        "stable_resource_pattern": "G",
        "DEFAULT": "baseline",
        "default": "baseline",
    }
    key = alias_map.get(key, key)
    if key not in SCENARIOS:
        raise ScenarioResolutionError(f"unknown scenario '{name}'")
    return SCENARIOS[key]


def scenario_to_run(database_path: Path, requested: str | None, reset: bool) -> str:
    """The scenario of the saved village, or the requested one for a new village.

    A saved village keeps the scenario it was started with, so asking for
    another one is an error unless ``reset`` starts a new village.
    """
    wanted = resolve_scenario(requested).key
    saved = None if reset else saved_scenario(database_path)
    if saved is None:
        return wanted
    if requested is not None and wanted != saved:
        raise ScenarioResolutionError(
            f"the saved village runs scenario {saved}; reset it to start a new one with {wanted}"
        )
    return saved


def list_benchmark_scenarios() -> list[ScenarioSpec]:
    return [SCENARIOS[key] for key in ("A", "B", "C", "D", "E", "F", "G")]


def apply_scenario_config(config: SimulationConfig, scenario_name: str | None) -> SimulationConfig:
    scenario = resolve_scenario(scenario_name)
    if not scenario.config_overrides:
        return replace(config, scenario_name=scenario.key)
    return replace(config, scenario_name=scenario.key, **scenario.config_overrides)


def apply_scenario_setup(
    scenario_name: str | None,
    world: WorldState,
    agents: list[AgentState],
    rng: random.Random,
) -> None:
    scenario = resolve_scenario(scenario_name)
    if scenario.setup is not None:
        scenario.setup(world, agents, rng)

"""Genesys Kronos — Public SDK Surface.

This module provides a stable, versioned API for interacting with the
simulation.  All external consumers (CLI, TUI, Web UI, benchmarks,
tests) should import from here rather than reaching into internal
modules directly.

Example::

    from village_sim.sdk import Simulation, ConfigBuilder

    sim = Simulation.create(ConfigBuilder().agents(10).seed(42).build())
    sim.run(ticks=100)
    for handle in sim.agents.list():
        print(handle.name, handle.controller_type)
    sim.close()
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from village_sim.config import SimulationConfig
from village_sim.simulation import (
    SimulationEngine,
    build_snapshot,
    compute_metrics,
    run_benchmarks,
    write_snapshot,
)
from village_sim.simulation.baselines import validate_controller

logger = logging.getLogger("genesys_kronos.sdk")

# ---------------------------------------------------------------------------
# Config Builder
# ---------------------------------------------------------------------------


class ConfigBuilder:
    """Fluent builder for ``SimulationConfig``."""

    def __init__(self) -> None:
        self._kwargs: dict[str, Any] = {}

    def width(self, value: int) -> ConfigBuilder:
        self._kwargs["width"] = value
        return self

    def height(self, value: int) -> ConfigBuilder:
        self._kwargs["height"] = value
        return self

    def agents(self, count: int) -> ConfigBuilder:
        self._kwargs["starting_agents"] = count
        return self

    def seed(self, value: int) -> ConfigBuilder:
        self._kwargs["seed"] = value
        return self

    def scenario(self, name: str) -> ConfigBuilder:
        self._kwargs["scenario_name"] = name
        return self

    def database(self, path: Path | str) -> ConfigBuilder:
        self._kwargs["database_path"] = Path(path)
        return self

    def persist_interval(self, ticks: int) -> ConfigBuilder:
        self._kwargs["persist_interval"] = ticks
        return self

    def voxel_world(self, enabled: bool = True, depth: int = 32) -> ConfigBuilder:
        self._kwargs["use_voxel_world"] = enabled
        self._kwargs["voxel_depth"] = depth
        return self

    def build(self) -> SimulationConfig:
        return SimulationConfig(**self._kwargs)


# ---------------------------------------------------------------------------
# Event hooks
# ---------------------------------------------------------------------------

TickCallback = Callable[["Simulation", int], None]
AgentDeathCallback = Callable[["Simulation", str, str], None]
EventCallback = Callable[["Simulation", str, dict[str, Any]], None]


@dataclass
class _HookRegistry:
    on_tick: list[TickCallback] = field(default_factory=list)
    on_agent_death: list[AgentDeathCallback] = field(default_factory=list)
    on_event: list[EventCallback] = field(default_factory=list)


# ---------------------------------------------------------------------------
# AgentHandle — read-only(ish) view of an agent
# ---------------------------------------------------------------------------


class AgentHandle:
    """Stable handle to an agent inside a running simulation.

    Consumers must **not** mutate the internal ``AgentState`` directly;
    use the provided mutation methods so that the SDK can maintain
    invariants and emit events.
    """

    def __init__(self, simulation: Simulation, agent_id: str) -> None:
        self._sim = simulation
        self._agent_id = agent_id

    # --- internal helper --------------------------------------------------

    def _state(self):
        agent = self._sim._engine.agent_map.get(self._agent_id)
        if agent is None:
            raise KeyError(f"Agent {self._agent_id!r} not found")
        return agent

    # --- read-only properties ---------------------------------------------

    @property
    def agent_id(self) -> str:
        return self._agent_id

    @property
    def name(self) -> str:
        return self._state().name

    @property
    def is_alive(self) -> bool:
        return self._state().is_alive

    @property
    def role(self) -> str:
        return self._state().role

    @property
    def position(self) -> dict[str, int]:
        p = self._state().position
        return {"x": p.x, "y": p.y, "z": getattr(p, "z", 0)}

    @property
    def controller_type(self) -> str:
        return self._state().controller_type

    @property
    def hunger(self) -> float:
        return self._state().hunger

    @property
    def energy(self) -> float:
        return self._state().energy

    @property
    def health(self) -> float:
        return self._state().health

    @property
    def age(self) -> int:
        return self._state().age

    @property
    def inventory(self) -> dict[str, int]:
        return dict(self._state().inventory)

    @property
    def goal(self) -> str:
        return self._state().goal

    @property
    def goal_stack(self) -> list[dict[str, Any]]:
        return [g.to_dict() for g in self._state().goal_stack]

    @property
    def last_action(self) -> str:
        return getattr(self._state(), "last_action", "")

    @property
    def last_reproduction_tick(self) -> int:
        return getattr(self._state(), "last_reproduction_tick", 0)

    @property
    def beliefs(self) -> list[dict[str, Any]]:
        records = list(
            self._sim._engine.memory_store.load_beliefs(self._agent_id).values()
        )
        return [
            {
                "subject": r.subject,
                "predicate": r.predicate,
                "object": r.object,
                "confidence": r.confidence,
            }
            for r in records
        ]

    @property
    def narrative_traits(self) -> dict[str, float]:
        ns = getattr(self._state(), "narrative_self", None)
        if ns is None:
            return {}
        return dict(ns.identity_traits)

    # --- controlled mutations ---------------------------------------------

    def set_controller(self, controller_type: str) -> None:
        """Switch the agent's decision architecture."""
        validate_controller(controller_type)
        self._state().controller_type = controller_type

    def inspect_cognitive_state(self) -> dict[str, Any]:
        """Return a serialisable snapshot of the agent's cognitive state."""
        from village_sim.cognition.transfer import AgentCognitiveState

        return AgentCognitiveState.from_agent(
            self._state(), self._sim._engine
        ).to_dict()

    def __repr__(self) -> str:
        return f"AgentHandle({self._agent_id}, name={self.name}, alive={self.is_alive})"


# ---------------------------------------------------------------------------
# AgentCollection
# ---------------------------------------------------------------------------


class AgentCollection:
    def __init__(self, simulation: Simulation) -> None:
        self._sim = simulation

    def list(self, alive_only: bool = True) -> list[AgentHandle]:
        handles = []
        for agent in self._sim._engine.agents:
            if alive_only and not agent.is_alive:
                continue
            handles.append(AgentHandle(self._sim, agent.agent_id))
        return handles

    def get(self, agent_id: str) -> AgentHandle:
        if agent_id not in self._sim._engine.agent_map:
            raise KeyError(f"Agent {agent_id!r} not found")
        return AgentHandle(self._sim, agent_id)

    def count(self, alive_only: bool = True) -> int:
        if alive_only:
            return sum(1 for a in self._sim._engine.agents if a.is_alive)
        return len(self._sim._engine.agents)


# ---------------------------------------------------------------------------
# WorldView
# ---------------------------------------------------------------------------


class WorldView:
    def __init__(self, simulation: Simulation) -> None:
        self._sim = simulation

    @property
    def tick(self) -> int:
        return self._sim._engine.world.tick

    @property
    def hour_of_day(self) -> int:
        return self._sim._engine.world.hour_of_day

    @property
    def is_night(self) -> bool:
        return self._sim._engine.world.is_night

    @property
    def width(self) -> int:
        return self._sim._engine.world.width

    @property
    def height(self) -> int:
        return self._sim._engine.world.height

    def locations(self) -> list[dict[str, Any]]:
        return [
            {
                "key": k,
                "kind": v.kind.value if hasattr(v.kind, "value") else str(v.kind),
                "cells": v.cells,
            }
            for k, v in self._sim._engine.world.locations.items()
        ]

    def resources(self) -> dict[str, float]:
        return dict(self._sim._engine.world.resource_levels)

    def time_dict(self) -> dict[str, Any]:
        return {
            "tick": self.tick,
            "hour_of_day": self.hour_of_day,
            "is_night": self.is_night,
        }


# ---------------------------------------------------------------------------
# Metrics & Snapshots
# ---------------------------------------------------------------------------


class Metrics:
    def __init__(self, simulation: Simulation) -> None:
        self._sim = simulation

    def compute(self) -> dict[str, Any]:
        summary = compute_metrics(self._sim._engine)
        return {
            "survival_rate": summary.survival_rate,
            "wellbeing": summary.wellbeing,
            "births": summary.births,
            "stability_score": summary.stability_score,
            "conflict_rate": summary.conflict_rate,
            "average_plan_success_rate": summary.average_plan_success_rate,
            "active_rules": summary.active_rules,
            "goal_churn_rate": summary.goal_churn_rate,
            "belief_influence_rate": summary.belief_influence_rate,
            "rule_influence_rate": summary.rule_influence_rate,
        }


class Snapshot:
    def __init__(self, simulation: Simulation) -> None:
        self._sim = simulation

    def build(self, recent_event_limit: int = 20) -> dict[str, Any]:
        return build_snapshot(self._sim._engine, recent_event_limit=recent_event_limit)

    def write(self, path: Path | str, recent_event_limit: int = 20) -> Path:
        return write_snapshot(
            self._sim._engine,
            Path(path),
            recent_event_limit=recent_event_limit,
        )


# ---------------------------------------------------------------------------
# Simulation — public façade
# ---------------------------------------------------------------------------


class Simulation:
    """Stable public interface to a Genesys Kronos simulation.

    This class wraps ``SimulationEngine`` and provides:
    * lifecycle management (create, reset, step, run, close)
    * typed accessors for agents, world, metrics, snapshots
    * event hooks for external consumers
    * deterministic-by-default behaviour (seed is propagated)
    """

    def __init__(self, engine: SimulationEngine) -> None:
        self._engine = engine
        self._hooks = _HookRegistry()
        self._closed = False
        # Build an agent-id map for O(1) lookups
        self._refresh_agent_map()

    # --- constructors -----------------------------------------------------

    @classmethod
    def create(
        cls,
        config: SimulationConfig | None = None,
        *,
        reset: bool = False,
    ) -> Simulation:
        if config is None:
            config = SimulationConfig()
        engine = SimulationEngine(config=config, reset=reset)
        return cls(engine)

    # --- core lifecycle ---------------------------------------------------

    def step(self) -> list[str]:
        """Advance the simulation by one tick."""
        if self._closed:
            raise RuntimeError("Simulation has been closed")
        lines = self._engine.step()
        self._refresh_agent_map()
        self._emit_tick()
        return lines

    def run(self, ticks: int) -> list[str]:
        """Advance the simulation by *ticks* ticks."""
        if self._closed:
            raise RuntimeError("Simulation has been closed")
        all_lines: list[str] = []
        for _ in range(ticks):
            all_lines.extend(self.step())
        return all_lines

    def reset(self, scenario: str | None = None) -> None:
        """Reset the simulation (optionally with a new scenario)."""
        if self._closed:
            raise RuntimeError("Simulation has been closed")
        old_engine = self._engine
        if scenario is not None:
            from village_sim.simulation.scenarios import apply_scenario_config

            new_config = apply_scenario_config(old_engine.config, scenario)
            old_engine.close()
            self._engine = SimulationEngine(config=new_config, reset=True)
        else:
            old_engine.close()
            self._engine = SimulationEngine(config=old_engine.config, reset=True)
        self._refresh_agent_map()

    def close(self) -> None:
        """Persist state and release resources."""
        if not self._closed:
            self._engine.close()
            self._closed = True

    # --- typed accessors --------------------------------------------------

    @property
    def agents(self) -> AgentCollection:
        return AgentCollection(self)

    @property
    def world(self) -> WorldView:
        return WorldView(self)

    @property
    def metrics(self) -> Metrics:
        return Metrics(self)

    @property
    def snapshot(self) -> Snapshot:
        return Snapshot(self)

    @property
    def config(self) -> SimulationConfig:
        return self._engine.config

    # --- event hooks ------------------------------------------------------

    def on_tick(self, callback: TickCallback) -> None:
        self._hooks.on_tick.append(callback)

    def on_agent_death(self, callback: AgentDeathCallback) -> None:
        self._hooks.on_agent_death.append(callback)

    def on_event(self, callback: EventCallback) -> None:
        self._hooks.on_event.append(callback)

    # --- internal helpers -------------------------------------------------

    def _refresh_agent_map(self) -> None:
        self._engine.agent_map = {a.agent_id: a for a in self._engine.agents}

    def _emit_tick(self) -> None:
        tick = self._engine.world.tick
        for cb in self._hooks.on_tick:
            try:
                cb(self, tick)
            except Exception:
                logger.exception("Tick hook failed")

    def _emit_agent_death(self, agent_id: str, cause: str) -> None:
        for cb in self._hooks.on_agent_death:
            try:
                cb(self, agent_id, cause)
            except Exception:
                logger.exception("Agent death hook failed")

    def __enter__(self) -> Simulation:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __repr__(self) -> str:
        status = "closed" if self._closed else "running"
        return f"Simulation(tick={self.world.tick}, status={status})"


# ---------------------------------------------------------------------------
# Benchmark runner façade
# ---------------------------------------------------------------------------


class BenchmarkRunner:
    """High-level benchmark orchestration."""

    @staticmethod
    def run(
        config: SimulationConfig,
        ticks: int = 100,
        seeds: list[int] | None = None,
        scenarios: list[str] | None = None,
    ) -> dict[str, Any]:
        """Run benchmarks across seeds and/or scenarios."""
        return run_benchmarks(
            base_config=config,
            ticks=ticks,
            seeds=seeds if seeds is not None else [42],
            scenario_names=scenarios,
        )


__all__ = [
    "Simulation",
    "AgentHandle",
    "AgentCollection",
    "WorldView",
    "Metrics",
    "Snapshot",
    "ConfigBuilder",
    "BenchmarkRunner",
    "TickCallback",
    "AgentDeathCallback",
    "EventCallback",
]

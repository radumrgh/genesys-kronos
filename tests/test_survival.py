from __future__ import annotations

import gc
import shutil
import tempfile
from pathlib import Path

import pytest

from village_sim.config import SimulationConfig
from village_sim.simulation.engine import SimulationEngine


@pytest.mark.slow
def test_population_stability_long_run() -> None:
    """Long-run regression check for population stability."""
    temp_dir = tempfile.mkdtemp()
    try:
        config = SimulationConfig(
            database_path=Path(temp_dir) / "survival.db",
            seed=42,
            starting_agents=8,
            width=40,
            height=40,
        )
        engine = SimulationEngine(config, reset=True)
        try:
            population_history: list[int] = []

            for _ in range(500):
                engine.step()
                alive_count = len([agent for agent in engine.agents if agent.is_alive])
                population_history.append(alive_count)
                assert alive_count > 0, f"Population hit 0 at tick {engine.world.tick}"

            min_pop = min(population_history)
            max_pop = max(population_history)

            assert min_pop >= 3, f"Population dropped too low: {min_pop}"
            assert max_pop <= 30, f"Population spiked too high: {max_pop}"
        finally:
            engine.close()
            gc.collect()
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_immigration_recovery() -> None:
    """Migrants should arrive when the village becomes non-viable."""
    temp_dir = tempfile.mkdtemp()
    try:
        config = SimulationConfig(
            database_path=Path(temp_dir) / "survival.db",
            seed=7,
            starting_agents=2,
            width=40,
            height=40,
        )
        engine = SimulationEngine(config, reset=True)
        try:
            assert len([agent for agent in engine.agents if agent.is_alive]) == 2

            for _ in range(25):
                engine.step()

            alive_count = len([agent for agent in engine.agents if agent.is_alive])
            migrant_names = [
                agent.name for agent in engine.agents if "(Migrant)" in agent.name
            ]

            assert len(migrant_names) >= 2, f"No migrants found! Names: {migrant_names}"
            assert alive_count >= 4, f"Population didn't recover! Pop: {alive_count}"
        finally:
            engine.close()
            gc.collect()
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

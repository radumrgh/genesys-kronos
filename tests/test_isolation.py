"""The test suite must never touch the user's saved village."""

from pathlib import Path

from village_sim.config import SimulationConfig
from village_sim.simulation.engine import SimulationEngine

ROOT = Path(__file__).resolve().parents[1]


def test_default_database_is_outside_the_checkout():
    engine = SimulationEngine(SimulationConfig(), reset=True)
    engine.close()
    written = SimulationConfig().database_path.resolve()
    assert written.exists()
    assert ROOT not in written.parents

import sys
import tempfile
from pathlib import Path

import pytest

# Tests run from a temporary folder (see below), so make sure this checkout is
# importable by absolute path whichever way pytest was started.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from village_sim.config import SimulationConfig
from village_sim.simulation.engine import SimulationEngine


@pytest.fixture(autouse=True)
def _run_in_temporary_folder(tmp_path_factory, monkeypatch):
    """Keep relative paths such as ``data/village.db`` out of the checkout.

    ``SimulationConfig()`` points at the user's saved village by default, and
    many tests open it with ``reset=True``.
    """
    monkeypatch.chdir(tmp_path_factory.mktemp("cwd"))
    yield
    # Background checkpoint writers use the same relative paths; let them finish
    # before the working directory changes back.
    from village_sim.simulation.parallel import ParallelTaskExecutor

    ParallelTaskExecutor.shutdown()


@pytest.fixture
def mock_config():
    """Provides a basic SimulationConfig for testing."""
    with tempfile.TemporaryDirectory() as temp_dir:
        db_path = Path(temp_dir) / "test_memory.db"
        config = SimulationConfig(
            database_path=db_path,  # SQLite uses :memory: or a fast temp file
            seed=42,
            starting_agents=5,
            width=20,
            height=20,
            forest_noise_chance=0.0,
            shortage_chance=0.0,
            conflict_chance=0.0
        )
        yield config
        
        # Shutdown any background threads to release file handles before temp_dir cleanup
        from village_sim.simulation.parallel import ParallelTaskExecutor
        ParallelTaskExecutor.shutdown()

@pytest.fixture
def mock_engine(mock_config):
    """Provides a fresh, non-persisting SimulationEngine."""
    engine = SimulationEngine(mock_config, reset=True)
    yield engine
    engine.close()

import pytest
from pathlib import Path
import tempfile
from village_sim.config import SimulationConfig
from village_sim.simulation.engine import SimulationEngine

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

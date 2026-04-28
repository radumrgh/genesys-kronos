import pytest
from village_sim.simulation.federation import FederationBus
from village_sim.config import SimulationConfig
from village_sim.simulation.engine import SimulationEngine

from pathlib import Path

def test_federation_registration_and_migration():
    FederationBus.reset()
    bus = FederationBus.get_instance()
    
    # Create two engines
    config1 = SimulationConfig(federation_enabled=True, database_path=Path("data/test_fed1.db"), seed=42)
    engine1 = SimulationEngine(config1, reset=True, village_id="village_1")
    
    config2 = SimulationConfig(federation_enabled=True, database_path=Path("data/test_fed2.db"), seed=43)
    engine2 = SimulationEngine(config2, reset=True, village_id="village_2")
    
    assert len(bus.villages) == 2
    assert "village_1" in bus.get_peers("village_2")
    
    # Pick an agent to migrate
    agent = engine1.agents[0]
    agent_id = agent.agent_id
    agent.despair = 1.0 # High despair triggers migration eventually, but we force it here
    
    # Force migration
    success = bus.migrate_agent(agent_id, "village_1", "village_2")
    
    assert success is True
    
    # Check agent is gone from village 1
    assert not any(a.agent_id == agent_id for a in engine1.agents)
    
    # Check agent is in village 2
    migrated_agent = next((a for a in engine2.agents if a.agent_id == agent_id), None)
    assert migrated_agent is not None
    
    # Check states updated
    assert migrated_agent.despair < 1.0

def test_federation_step_all():
    FederationBus.reset()
    bus = FederationBus.get_instance()
    
    config1 = SimulationConfig(federation_enabled=True, database_path=Path("data/test_fed_step.db"), seed=42)
    engine1 = SimulationEngine(config1, reset=True, village_id="village_step")
    
    assert engine1.world.tick == 0
    
    bus.step_all()
    
    assert engine1.world.tick == 1

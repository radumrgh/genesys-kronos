import pytest
from village_sim.config import SimulationConfig
from village_sim.simulation.engine import SimulationEngine

def test_population_stability_long_run():
    """Verify that population remains within stable bounds over a medium-long run."""
    config = SimulationConfig(seed=42, starting_agents=8)
    engine = SimulationEngine(config, reset=True)
    
    population_history = []
    
    # Run for 500 ticks (enough to see oscillations and reproduction)
    for _ in range(500):
        engine.step()
        alive_count = len([a for a in engine.agents if a.is_alive])
        population_history.append(alive_count)
        
        # Check that we never hit 0
        assert alive_count > 0, f"Population hit 0 at tick {engine.world.tick}"
    
    # Check bounds
    min_pop = min(population_history)
    max_pop = max(population_history)
    avg_pop = sum(population_history) / len(population_history)
    
    print(f"\nPopulation Stats: Min={min_pop}, Max={max_pop}, Avg={avg_pop:.2f}")
    
    # We expect population to stay between 3 and 30 with the new sigmoidal logic
    assert min_pop >= 3, f"Population dropped too low: {min_pop}"
    assert max_pop <= 30, f"Population spiked too high: {max_pop}"
    
    engine.close()

def test_immigration_recovery():
    """Verify that migrants arrive when the population is critically low."""
    config = SimulationConfig(seed=7, starting_agents=2) # Start very low
    engine = SimulationEngine(config, reset=True)
    
    # Initially 2 agents
    assert len([a for a in engine.agents if a.is_alive]) == 2
    
    # Run until next immigration check (every 20 ticks)
    # At tick 20, it should trigger if pop < 3
    for _ in range(25):
        engine.step()
        
    alive_count = len([a for a in engine.agents if a.is_alive])
    
    # Migration should have occurred
    migrant_names = [a.name for a in engine.agents if "(Migrant)" in a.name]
    assert len(migrant_names) >= 2, f"No migrants found! Names: {migrant_names}"
    assert alive_count >= 4, f"Population didn't recover! Pop: {alive_count}"
    
    engine.close()

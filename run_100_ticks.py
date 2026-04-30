import os
import sys

# Add the project root to sys.path if needed
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from village_sim.simulation.engine import SimulationEngine
from village_sim.config import SimulationConfig

def main():
    print("Initializing SimulationConfig...")
    config = SimulationConfig(
        width=20, 
        height=20, 
        starting_agents=5,
        database_path="test_100_ticks.db"
    )
    
    print("Initializing SimulationEngine...")
    engine = SimulationEngine(config)
    
    print("Running for 100 ticks and saving logs to 100_ticks_log.txt...")
    all_logs = []
    for i in range(100):
        lines = engine.step()
        all_logs.extend(lines)
        if (i + 1) % 10 == 0:
            print(f"Tick {i + 1} completed. Agents alive: {len(engine.agents)}")
            
    with open("100_ticks_log.txt", "w", encoding="utf-8") as f:
        for line in all_logs:
            f.write(line + "\n")
            
    print("Simulation completed successfully. Check 100_ticks_log.txt for details.")

if __name__ == "__main__":
    main()

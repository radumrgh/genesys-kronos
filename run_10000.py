from village_sim.config import SimulationConfig
from village_sim.simulation import SimulationEngine
from dataclasses import replace
import json
import os

def run_long_sim(ticks=10000, agents=15):
    print(f"--- Starting Sustainable Simulation: {ticks} ticks, {agents} agents ---")
    
    # Configure simulation
    config = SimulationConfig(
        database_path="data/sustainable_run.db",
        seed=42,
        starting_agents=agents,
        width=40,
        height=40
    )
    
    # Initialize engine with reset
    engine = SimulationEngine(config=config, reset=True)
    
    report_interval = 500
    
    try:
        for t in range(ticks):
            engine.step()
            
            # Periodic report
            if (t + 1) % report_interval == 0:
                alive = [a for a in engine.agents if a.is_alive]
                total_food = sum(a.inventory.get("food", 0) for a in alive)
                avg_health = sum(a.health for a in alive) / len(alive) if alive else 0
                
                print(f"Tick {t+1:5} | Population: {len(alive):3} | Total Food: {total_food:4} | Avg Health: {avg_health:.2f}")
                
                if len(alive) == 0:
                    print("!!! Mass extinction occurred. Stopping.")
                    break
    except KeyboardInterrupt:
        print("\n[Interrupted by user] Saving state and exiting...")
    finally:
        print("\n--- Simulation Finished ---")
        final_alive = [a for a in engine.agents if a.is_alive]
        print(f"Final Population: {len(final_alive)}")
        
        engine.close()
        print("State persisted and connection closed.")

if __name__ == "__main__":
    if not os.path.exists("data"):
        os.makedirs("data")
    run_long_sim()

from village_sim.config import SimulationConfig
from village_sim.simulation import SimulationEngine
import os

def run_benchmark():
    print("--- Running Proto-AGI Level 6+ Benchmark ---")
    if not os.path.exists("data"):
        os.makedirs("data")
    config = SimulationConfig(
        database_path="data/benchmark.db",
        seed=42,
        starting_agents=10,
        width=40,
        height=40
    )
    engine = SimulationEngine(config=config, reset=True)
    try:
        for t in range(500):
            engine.step()
    except Exception as e:
        print(f"Error: {e}")
        raise
    finally:
        engine.close()
    print("Benchmark complete. No crashes.")

if __name__ == "__main__":
    run_benchmark()

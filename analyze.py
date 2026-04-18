from village_sim.config import SimulationConfig
from village_sim.simulation.engine import SimulationEngine

config = SimulationConfig()
engine = SimulationEngine(config, reset=True)

print("Starting simulation...")
for i in range(1000):
    engine.step()
    if (i + 1) % 500 == 0:
        alive = len([a for a in engine.agents if a.is_alive])
        print(f"Tick {i + 1}: {alive} alive")

alive = [a for a in engine.agents if a.is_alive]
dead = [a for a in engine.agents if not a.is_alive]

print()
print("=== 1000 TICKS ANALYSIS ===")
print(f"Alive: {len(alive)} | Dead: {len(dead)}")

if alive:
    avg_age = sum(a.age for a in alive) // len(alive)
    print(f"Avg age: {avg_age}")
    print(f"Avg health: {sum(a.health for a in alive) / len(alive):.0%}")
    print(f"Avg hunger: {sum(a.hunger for a in alive) / len(alive):.0%}")
    print(f"Avg fatigue: {sum(a.fatigue for a in alive) / len(alive):.0%}")
    print()
    print("=== RESOURCES ===")
    print(f"Food: {sum(a.inventory.get('food', 0) for a in alive)}")
    print(f"Wood: {sum(a.inventory.get('wood', 0) for a in alive)}")
    print(f"Coins: {sum(a.inventory.get('coins', 0) for a in alive)}")
    print(f"Stone: {sum(a.inventory.get('stone', 0) for a in alive)}")
    print(f"Herb: {sum(a.inventory.get('herb', 0) for a in alive)}")
    print()
    print("=== CULTURE ===")
    artifacts = sum(len(a.artifacts) for a in alive)
    print(f"Artifacts: {artifacts}")

    # Check for knowledge transfer
    with_knowledge = sum(1 for a in alive if a.artifacts)
    print(f"Agents with artifacts: {with_knowledge}")

print()
print("=== DEATHS ===")
print(f"Total dead: {len(dead)}")
age_deaths = sum(1 for a in dead if a.age > 800)
print(f"Age > 800: {age_deaths}")

reproduced = sum(1 for a in engine.agents if a.last_reproduction_tick > 0)
print(f"Total reproductions: {reproduced}")

engine.close()
print("\nDone!")

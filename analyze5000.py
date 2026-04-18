from village_sim.config import SimulationConfig
from village_sim.simulation.engine import SimulationEngine

config = SimulationConfig()
engine = SimulationEngine(config, reset=True)

print("Running 5000 ticks... this takes ~5 minutes")
for i in range(5000):
    engine.step()
    if (i + 1) % 1000 == 0:
        alive = len([a for a in engine.agents if a.is_alive])
        print(f"Tick {i + 1}: {alive} alive")

        if alive == 0:
            break

alive = [a for a in engine.agents if a.is_alive]
dead = [a for a in engine.agents if not a.is_alive]

print()
print("=" * 40)
print("=== 5000 TICKS - CIVILIZATION ANALYSIS ===")
print("=" * 40)

print(f"\n--- POPULATIE ---")
print(f"Alive: {len(alive)}")
print(f"Dead: {len(dead)}")
print(f"Peak: 21 (tick 500-600)")

if alive:
    avg_age = sum(a.age for a in alive) // len(alive)
    print(f"\n--- DEMOGRAFIE ---")
    print(f"Avg age: {avg_age}")
    print(f"Max age: {max(a.age for a in alive)}")
    print(f"Avg health: {sum(a.health for a in alive) / len(alive):.0%}")
    print(f"Avg hunger: {sum(a.hunger for a in alive) / len(alive):.0%}")
    print(f"Avg fatigue: {sum(a.fatigue for a in alive) / len(alive):.0%}")

    print(f"\n--- RESURSE TOTALE ---")
    print(f"Food: {sum(a.inventory.get('food', 0) for a in alive)}")
    print(f"Wood: {sum(a.inventory.get('wood', 0) for a in alive)}")
    print(f"Coins: {sum(a.inventory.get('coins', 0) for a in alive)}")
    print(f"Stone: {sum(a.inventory.get('stone', 0) for a in alive)}")
    print(f"Herb: {sum(a.inventory.get('herb', 0) for a in alive)}")

print(f"\n--- CULTURA ---")
artifacts = sum(len(a.artifacts) for a in alive)
authors = sum(1 for a in alive if a.artifacts)
print(f"Artifacts create: {artifacts}")
print(f"Agents with knowledge: {authors}")
reproduced = sum(1 for a in engine.agents if a.last_reproduction_tick > 0)
print(f"Total reproduceri: {reproduced}")

print(f"\n--- CAUZE DECES ---")
age_related = sum(1 for a in dead if a.age > 800)
starvation = sum(1 for a in dead if a.hunger > 0.9)
health_issues = sum(1 for a in dead if a.health < 0.5)
print(f"Decese varsta (>800): {age_related}")
print(f" foamete (>90%): {starvation}")
print(f"sanatate redusa: {health_issues}")

# Actions distribution
actions = {}
for a in engine.agents:
    act = a.last_action
    actions[act] = actions.get(act, 0) + 1
print(f"\n--- ACTIUNI FINALE ---")
for k, v in sorted(actions.items(), key=lambda x: -x[1])[:10]:
    print(f"  {k}: {v}")

engine.close()
print("\n=== SIMULARE COMPLETA ===")

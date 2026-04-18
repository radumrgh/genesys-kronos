from village_sim.config import SimulationConfig
from village_sim.simulation.engine import SimulationEngine

e = SimulationEngine(SimulationConfig(), reset=True)

for i in range(500):
    e.step()

alive = [a for a in e.agents if a.is_alive]

print("=== SUBJECTIVE VALUES ===")
for a in alive[:10]:
    food_val = a.calculate_subjective_value("food")
    wood_val = a.calculate_subjective_value("wood")
    fatigue = a.fatigue
    energy = a.energy

    print(a.name)
    print("  fatigue=" + str(fatigue) + ", energy=" + str(energy))
    print("  food_value=" + str(food_val) + ", wood_value=" + str(wood_val))
    print("  prefers WOOD" if wood_val > food_val else "  prefers FOOD")

e.close()

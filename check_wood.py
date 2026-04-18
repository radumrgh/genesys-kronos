from village_sim.config import SimulationConfig
from village_sim.simulation.engine import SimulationEngine

e = SimulationEngine(SimulationConfig(), reset=True)

for i in range(500):
    e.step()

alive = [a for a in e.agents if a.is_alive]
print("=== WHO GATHERS WOOD ===")
wood_gatherers = []
for a in alive:
    wood = a.inventory.get("wood", 0)
    role = a.role
    # wood_value = a.calculate_subjective_value("wood")
    print(a.name + " role=" + role + " wood=" + str(wood))
    if wood > 0:
        wood_gatherers.append(a.name + "(" + role + ")")

print()
print("Total with wood: " + str(len(wood_gatherers)))
if wood_gatherers:
    print(", ".join(wood_gatherers))

e.close()

from village_sim.config import SimulationConfig
from village_sim.simulation.engine import SimulationEngine

e = SimulationEngine(SimulationConfig(), reset=True)

for i in range(500):
    e.step()

alive = [a for a in e.agents if a.is_alive]

print("=== ROLURI ===")
roles = {}
for a in e.agents:
    roles[a.role] = roles.get(a.role, 0) + 1
for r, c in sorted(roles.items()):
    print("  " + str(r) + ": " + str(c))

print()
print("=== INVENTORY ===")
for a in alive[:10]:
    print(
        a.name
        + ": food="
        + str(a.inventory.get("food", 0))
        + ", wood="
        + str(a.inventory.get("wood", 0))
        + ", role="
        + a.role
    )

print()
wood_agents = [a for a in alive if a.inventory.get("wood", 0) > 0]
no_wood = [a for a in alive if a.inventory.get("wood", 0) == 0]
print("Has wood: " + str(len(wood_agents)))
print("No wood: " + str(len(no_wood)))

e.close()

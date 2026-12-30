from __future__ import annotations

import random

from village_sim.agents.models import AgentState
from village_sim.agents.roles import DEFAULT_ROLE_CYCLE
from village_sim.world.models import LocationType, WorldState


DEFAULT_NAMES = [
    "Ada",
    "Bram",
    "Cora",
    "Dain",
    "Esme",
    "Finn",
    "Gala",
    "Hale",
    "Iris",
    "Jory",
    "Kael",
    "Lana",
    "Milo",
    "Nora",
    "Odin",
    "Pia",
    "Quinn",
    "Rhea",
    "Silas",
    "Tara",
    "Uriel",
    "Veda",
    "Wren",
    "Xara",
    "Yuri",
    "Zion",
    "Arlo",
    "Baya",
    "Ciro",
    "Daya",
]


def create_initial_agents(
    world: WorldState, count: int, rng: random.Random, id_prefix: str = "agent_"
) -> list[AgentState]:
    """Create a group of adults who know each other: founders or migrants."""
    houses = [
        area for area in world.locations.values() if area.kind == LocationType.HOUSE
    ]

    if not houses:
        raise ValueError("No houses defined in world - cannot spawn agents")

    agents: list[AgentState] = []

    for index in range(count):
        home = houses[index % len(houses)]
        spawn_position = rng.choice(home.cells)
        name_base = DEFAULT_NAMES[index % len(DEFAULT_NAMES)]
        name_suffix = (
            "" if index < len(DEFAULT_NAMES) else f" {index // len(DEFAULT_NAMES) + 1}"
        )
        agent = AgentState(
            agent_id=f"{id_prefix}{index}",
            name=f"{name_base}{name_suffix}",
            home_key=home.key,
            role=DEFAULT_ROLE_CYCLE[index % len(DEFAULT_ROLE_CYCLE)],
            position=spawn_position,
            energy=rng.uniform(0.55, 0.85),
            hunger=rng.uniform(0.15, 0.40),
            fatigue=rng.uniform(0.10, 0.35),
            fear=rng.uniform(0.05, 0.25),
            curiosity=rng.uniform(0.35, 0.75),
            calm=rng.uniform(0.45, 0.80),
            age=rng.randint(20, 150),
            max_age=rng.randint(800, 1500),
            last_reproduction_tick=-rng.randint(0, 100),
            ambition=rng.choice(
                ["wealth", "power", "knowledge", "survive", "raise_family"]
            ),
            gender=rng.choice(["male", "female"]),
        )
        agents.append(agent)

    for agent in agents:
        for other in agents:
            if agent.agent_id == other.agent_id:
                continue
            agent.trust[other.agent_id] = rng.uniform(0.40, 0.60)
            agent.familiarity[other.agent_id] = rng.uniform(0.10, 0.35)
            agent.resentment[other.agent_id] = rng.uniform(0.00, 0.06)
            agent.attachment[other.agent_id] = rng.uniform(0.08, 0.22)

    return agents


def create_child_agent(
    parent1: AgentState,
    parent2: AgentState,
    world: WorldState,
    rng: random.Random,
    current_tick: int,
    agents: list[AgentState],
) -> AgentState:
    # Simple inheritance
    prefix = f"child_{current_tick}_"
    new_id = f"{prefix}{sum(a.agent_id.startswith(prefix) for a in agents)}"

    # Generate unique name
    p1_base = parent1.name.split(" ")[0]
    p2_base = parent2.name.split(" ")[0]

    # 20% chance for a completely new name to ensure diversity
    if rng.random() < 0.20:
        base_name = rng.choice(DEFAULT_NAMES)
    else:
        base_name = rng.choice([p1_base, p2_base])

    related_count = sum(
        1 for a in agents if a.name == base_name or a.name.startswith(base_name + " ")
    )

    suffixes = ["", "Jr.", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
    suffix = (
        suffixes[related_count]
        if related_count < len(suffixes)
        else str(related_count + 1)
    )
    new_name = f"{base_name} {suffix}".strip()

    # Inherit role from one parent or random
    role = rng.choice([parent1.role, parent2.role])
    if role == "elder":  # an elected office, not a trade
        role = "balanced"

    # Child starts at home of parent 1
    agent = AgentState(
        agent_id=new_id,
        name=new_name,
        home_key=parent1.home_key,
        role=role,
        position=parent1.position,
        energy=0.8,
        hunger=0.2,
        fatigue=0.1,
        fear=0.1,
        curiosity=(parent1.curiosity + parent2.curiosity) / 2,
        calm=(parent1.calm + parent2.calm) / 2,
        max_age=rng.randint(600, 1200),
        ambition=rng.choice([parent1.ambition, parent2.ambition, "survive"]),
        inventory={"food": 2, "wood": 0, "coins": 0, "stone": 0, "herb": 0},
        gender=rng.choice(["male", "female"]),
        combat_skill=(parent1.combat_skill + parent2.combat_skill) / 2,
        violence_tendency=(parent1.violence_tendency + parent2.violence_tendency) / 2,
        corruption_tendency=(parent1.corruption_tendency + parent2.corruption_tendency)
        / 2,
    )

    # Inheritance: parents gift coins if they have them
    for parent in [parent1, parent2]:
        gift_amount = min(5, parent.inventory.get("coins", 0))
        if gift_amount > 0:
            parent.inventory["coins"] -= gift_amount
            agent.inventory["coins"] += gift_amount

    # Genetic weights inheritance with higher mutation (Level 9)
    for trait in agent.genetic_weights:
        p_val = (
            parent1.genetic_weights.get(trait, 1.0)
            + parent2.genetic_weights.get(trait, 1.0)
        ) / 2
        agent.genetic_weights[trait] = p_val * rng.uniform(0.8, 1.2)

    # Mutate aggression and corruption tendencies
    agent.combat_skill = max(0.0, min(1.0, agent.combat_skill * rng.uniform(0.8, 1.2)))
    agent.violence_tendency = max(
        0.0, min(1.0, agent.violence_tendency * rng.uniform(0.7, 1.3))
    )
    agent.corruption_tendency = max(
        0.0, min(1.0, agent.corruption_tendency * rng.uniform(0.7, 1.3))
    )

    # Track offspring count on parents
    parent1.offspring_count += 1
    parent2.offspring_count += 1

    # Attachment propagation: children inherit some attachment to parents' friends
    all_attachments = {**parent1.attachment, **parent2.attachment}
    for other_id, attach_level in all_attachments.items():
        if other_id not in [parent1.agent_id, parent2.agent_id]:
            inherited = attach_level * 0.3
            if inherited > 0.05:
                agent.attachment[other_id] = inherited

    return agent

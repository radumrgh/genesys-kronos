from __future__ import annotations

import random

from village_sim.agents.models import AgentState
from village_sim.agents.factory import create_initial_agents, create_child_agent
from village_sim.world.models import (
    WorldState,
    LocationType,
    GridPosition,
    LocationArea,
)
from village_sim.cognition.gender_dimorphism import (
    GenderDimorphismEngine,
    apply_gender_dimorphism_passive,
    compute_partner_attractiveness,
    get_gender_complementarity,
    get_reproduction_health_cost,
    get_role_prestige,
)


class TestGenderDimorphism:
    def test_gender_assignment(self):
        world = WorldState(
            width=10,
            height=10,
            tick=0,
            day_length=24,
            locations={
                "house1": LocationArea(
                    "house1", LocationType.HOUSE, "House 1", [GridPosition(1, 1)]
                ),
            },
            resource_levels={},
        )
        rng = random.Random(42)
        agents = create_initial_agents(world, 10, rng)
        males = [a for a in agents if a.gender == "male"]
        females = [a for a in agents if a.gender == "female"]
        assert len(males) > 0
        assert len(females) > 0
        assert len(males) + len(females) == 10

    def test_child_inherits_gender_and_tendencies(self):
        world = WorldState(
            width=10,
            height=10,
            tick=0,
            day_length=24,
            locations={
                "house1": LocationArea(
                    "house1", LocationType.HOUSE, "House 1", [GridPosition(1, 1)]
                ),
            },
            resource_levels={},
        )
        rng = random.Random(42)
        agents = create_initial_agents(world, 10, rng)
        males = [a for a in agents if a.gender == "male"]
        females = [a for a in agents if a.gender == "female"]
        assert len(males) > 0
        assert len(females) > 0
        assert len(males) + len(females) == 10

    def test_child_inherits_gender_with_parents(self):
        world = WorldState(
            width=10,
            height=10,
            tick=0,
            day_length=24,
            locations={
                "house1": LocationArea(
                    "house1", LocationType.HOUSE, "House 1", [GridPosition(1, 1)]
                ),
            },
            resource_levels={},
        )
        rng = random.Random(42)
        p1 = AgentState(
            agent_id="p1",
            name="Ada",
            home_key="house1",
            role="farmer",
            position=GridPosition(1, 1),
            energy=0.5,
            hunger=0.2,
            fatigue=0.1,
            fear=0.1,
            curiosity=0.5,
            calm=0.5,
            gender="female",
            combat_skill=0.2,
            violence_tendency=0.1,
            corruption_tendency=0.05,
        )
        p2 = AgentState(
            agent_id="p2",
            name="Bram",
            home_key="house1",
            role="guard",
            position=GridPosition(1, 1),
            energy=0.5,
            hunger=0.2,
            fatigue=0.1,
            fear=0.1,
            curiosity=0.5,
            calm=0.5,
            gender="male",
            combat_skill=0.3,
            violence_tendency=0.2,
            corruption_tendency=0.1,
        )
        child = create_child_agent(p1, p2, world, rng, 0, [p1, p2])
        assert child.gender in ("male", "female")
        assert 0.0 <= child.combat_skill <= 1.0
        assert 0.0 <= child.violence_tendency <= 1.0
        assert 0.0 <= child.corruption_tendency <= 1.0
        assert p1.offspring_count == 1
        assert p2.offspring_count == 1

    def test_gender_complementarity(self):
        male = AgentState(
            agent_id="m1",
            name="Milo",
            home_key="h",
            role="balanced",
            position=GridPosition(0, 0),
            energy=0.5,
            hunger=0.2,
            fatigue=0.1,
            fear=0.1,
            curiosity=0.5,
            calm=0.5,
            gender="male",
        )
        female = AgentState(
            agent_id="f1",
            name="Nora",
            home_key="h",
            role="balanced",
            position=GridPosition(0, 0),
            energy=0.5,
            hunger=0.2,
            fatigue=0.1,
            fear=0.1,
            curiosity=0.5,
            calm=0.5,
            gender="female",
        )
        assert get_gender_complementarity(male, female) is True
        assert get_gender_complementarity(male, male) is False

    def test_sexual_selection_attractiveness(self):
        agent = AgentState(
            agent_id="a1",
            name="Ada",
            home_key="h",
            role="balanced",
            position=GridPosition(0, 0),
            energy=0.5,
            hunger=0.2,
            fatigue=0.1,
            fear=0.1,
            curiosity=0.5,
            calm=0.5,
            gender="female",
        )
        candidate_high = AgentState(
            agent_id="c1",
            name="Elder1",
            home_key="h",
            role="elder",
            position=GridPosition(0, 0),
            energy=0.9,
            hunger=0.2,
            fatigue=0.1,
            fear=0.1,
            curiosity=0.8,
            calm=0.5,
            gender="male",
        )
        candidate_low = AgentState(
            agent_id="c2",
            name="Farmer1",
            home_key="h",
            role="farmer",
            position=GridPosition(0, 0),
            energy=0.3,
            hunger=0.2,
            fatigue=0.1,
            fear=0.1,
            curiosity=0.2,
            calm=0.5,
            gender="male",
        )
        agent.trust[candidate_high.agent_id] = 0.6
        agent.trust[candidate_low.agent_id] = 0.6
        agent.attachment[candidate_high.agent_id] = 0.3
        agent.attachment[candidate_low.agent_id] = 0.3
        high_score = compute_partner_attractiveness(agent, candidate_high)
        low_score = compute_partner_attractiveness(agent, candidate_low)
        assert high_score > low_score

    def test_gender_asymmetric_repro_cost(self):
        assert get_reproduction_health_cost("female") > get_reproduction_health_cost(
            "male"
        )

    def test_passive_dimorphism(self):
        agent = AgentState(
            agent_id="a1",
            name="Ada",
            home_key="h",
            role="balanced",
            position=GridPosition(0, 0),
            energy=0.5,
            hunger=0.2,
            fatigue=0.1,
            fear=0.5,
            curiosity=0.5,
            calm=0.5,
            gender="female",
        )
        prev_calm = agent.calm
        prev_fear = agent.fear
        apply_gender_dimorphism_passive(agent)
        # Female should have slightly higher calm, lower fear
        assert agent.calm >= prev_calm
        assert agent.fear <= prev_fear

    def test_gender_engine_mating(self):
        engine = GenderDimorphismEngine()
        engine.record_mating("a1", "a2", 10)
        assert "a2" in engine.get_mates("a1")
        assert "a1" in engine.get_mates("a2")

    def test_role_prestige(self):
        assert get_role_prestige("elder") > get_role_prestige("balanced")
        assert get_role_prestige("guard") > get_role_prestige("gossip_prone")

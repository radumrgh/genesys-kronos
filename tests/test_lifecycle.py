"""Joining, leading and dying, checked on real engine runs."""

from __future__ import annotations

import pytest

from village_sim.config import SimulationConfig
from village_sim.cognition import ActionProposal
from village_sim.simulation.engine import SimulationEngine
from village_sim.simulation.population import AGENT_MODULES
from village_sim.world.models import GridPosition


@pytest.fixture
def engine(tmp_path):
    engine = SimulationEngine(
        SimulationConfig(
            database_path=tmp_path / "v.db",
            seed=7,
            starting_agents=6,
            forest_noise_chance=0.0,
            shortage_chance=0.0,
            conflict_chance=0.0,
        ),
        reset=True,
    )
    yield engine
    engine.close()


def _missing_modules(agent) -> list[str]:
    return [name for name in AGENT_MODULES if getattr(agent, name) is None]


def _deaths(engine, agent) -> list:
    return [
        event
        for event in engine.memory_store.list_events({"agent_death"})
        if event.agents_involved[0] == agent.agent_id
    ]


def _have_child(engine):
    """Two founders have a child through the normal action."""
    mother, father = engine.agents[:2]
    mother.gender, father.gender = "female", "male"
    for parent in (mother, father):
        parent.age, parent.energy, parent.last_reproduction_tick = 100, 0.9, -100
    father.position = mother.position
    engine._update_agent_grid()
    before = len(engine.agents)
    line = engine.action_handler.execute(
        mother,
        ActionProposal(action_type="reproduce", reason="test", predicted_outcome="child"),
    )
    assert len(engine.agents) == before + 1, line
    return engine.agents[-1]


# --- Joining ---------------------------------------------------------------


def test_everyone_gets_the_same_modules(engine):
    assert "narrative_self" in AGENT_MODULES
    child = _have_child(engine)
    assert _missing_modules(child) == []
    for agent in engine.agents[1:]:
        engine.population.kill(agent, "test")
    while engine.world.tick < 20:
        engine.agents[0].health = engine.agents[0].energy = 1.0
        engine.step()
    migrants = [a for a in engine.agents if a.agent_id.startswith("migrant_")]
    assert len(migrants) >= 2
    for agent in engine.agents:
        assert _missing_modules(agent) == [], agent.agent_id


def test_children_of_a_normal_run_are_equipped(tmp_path):
    engine = SimulationEngine(
        SimulationConfig(database_path=tmp_path / "v.db", seed=2), reset=True
    )
    try:
        for _ in range(30):
            engine.step()
        children = [a for a in engine.agents if a.agent_id.startswith("child_")]
        assert children, "seed 2 has a birth in its first 30 ticks"
        for child in children:
            assert _missing_modules(child) == []
            assert child.narrative_self.events, "the narrative records what the child does"
    finally:
        engine.close()


def test_migrants_know_each_other_and_not_the_villagers(engine):
    villagers = {a.agent_id for a in engine.agents}
    for agent in engine.agents:
        engine.population.kill(agent, "test")
    while engine.world.tick < 20:
        engine.step()
    migrants = {a.agent_id: a for a in engine.agents if a.agent_id not in villagers}
    assert len(migrants) >= 2
    for agent_id, migrant in migrants.items():
        for ties in (migrant.trust, migrant.familiarity, migrant.resentment, migrant.attachment):
            assert set(ties) == set(migrants) - {agent_id}


def test_an_id_cannot_join_twice(engine):
    with pytest.raises(ValueError, match="agent_0"):
        engine.population.add(engine.agents[0])


# --- Leading ---------------------------------------------------------------


def _living_elders(engine) -> list:
    return [a for a in engine.agents if a.is_alive and a.role == "elder"]


def test_a_village_has_an_elder_from_the_first_tick(engine):
    engine.step()
    assert len(_living_elders(engine)) == 1


def test_a_dead_elder_is_replaced_on_the_next_tick(engine):
    engine.step()
    (elder,) = _living_elders(engine)
    engine.population.kill(elder, "test")
    engine.step()
    (successor,) = _living_elders(engine)
    assert successor is not elder


def test_an_elder_who_steps_down_is_not_elected_again(engine):
    engine.step()
    (elder,) = _living_elders(engine)
    elder.age = int(elder.max_age * 0.95)  # past the age at which elders step down
    engine.step()
    engine.step()
    assert elder.is_alive
    (successor,) = _living_elders(engine)
    assert successor is not elder


def test_the_office_of_elder_is_not_inherited(engine):
    engine.step()
    (elder,) = _living_elders(engine)
    mother, father = engine.agents[:2]
    elder.role = "farmer"
    mother.role = father.role = "elder"  # whichever parent's role is drawn
    child = _have_child(engine)
    assert child.role != "elder"


def test_an_election_leaves_one_elder(engine):
    """Saves from before may hold several, because children inherited the office."""
    for agent in engine.agents[:3]:
        agent.role = "elder"
    engine._elect_leader()
    assert len(_living_elders(engine)) == 1


# --- Dying -----------------------------------------------------------------


def _bond(engine):
    victim, friend = engine.agents[:2]
    friend.attachment[victim.agent_id] = 1.0
    friend.grief = friend.despair = 0.0
    return victim, friend


def _die_of_hunger(engine, victim):
    victim.health, victim.hunger = 0.001, 1.0
    engine.step()


def _die_in_a_fight(engine, victim):
    killer = engine.agents[2]
    killer.position, victim.health = victim.position, 0.001
    engine._update_agent_grid()
    engine.action_handler.execute(
        killer,
        ActionProposal(
            action_type="attack",
            reason="test",
            predicted_outcome="kill",
            target_agent_id=victim.agent_id,
        ),
    )


def _die_by_suicide(engine, victim):
    victim.suicidal_ideation, victim.suicidal_ideation_start_tick = True, -10
    victim.position = GridPosition(0, 0)  # alone, so nobody can step in
    engine._update_agent_grid()
    engine.step()


@pytest.mark.parametrize(
    ("die", "cause"),
    [(_die_of_hunger, "starvation"), (_die_in_a_fight, "killed"), (_die_by_suicide, "suicide")],
)
def test_every_death_is_recorded_and_mourned(engine, die, cause):
    victim, friend = _bond(engine)
    die(engine, victim)
    assert not victim.is_alive
    (event,) = _deaths(engine, victim)
    assert event.metadata["cause"] == cause
    assert friend.grief > 0.5
    assert [e["name"] for e in friend.experiences if e["type"] == "death"] == [victim.name]
    # A corpse is not in anyone's surroundings for the rest of the tick.
    assert victim not in engine.agent_grid.query_radius(victim.position, 3)


def test_a_killing_names_the_killer(engine):
    victim, _ = _bond(engine)
    _die_in_a_fight(engine, victim)
    (event,) = _deaths(engine, victim)
    assert event.metadata["killer"] == engine.agents[2].agent_id
    assert engine.agents[2].combat_wins == 1


def test_nobody_dies_twice(engine):
    victim, _ = _bond(engine)
    engine.population.kill(victim, "test")
    engine.population.kill(victim, "test")
    assert len(_deaths(engine, victim)) == 1


def test_the_dead_do_not_argue(engine):
    first, second = engine.agents[:2]
    second.position = first.position
    first.trust[second.agent_id] = second.trust[first.agent_id] = 0.0
    argue = engine.event_orchestrator._agent_conflict
    engine.population.kill(first, "test")
    for offset, agent in enumerate(engine.agents[2:]):
        agent.position = GridPosition(0, offset * 5)
    assert argue(engine.world, engine.agents, engine.memory_store) is None


# --- Building --------------------------------------------------------------


def test_a_new_house_can_be_found(engine):
    elder = engine.agents[0]
    elder.role = "elder"
    engine.world.public_funds["wood"] = 20
    known = set(engine.world.locations)
    engine.world.target_cell("forest", elder.position)
    engine.action_handler.execute(
        elder, ActionProposal(action_type="build", reason="test", predicted_outcome="house")
    )
    (key,) = set(engine.world.locations) - known
    house = engine.world.locations[key]
    assert engine.world.location_key_at(house.cells[0]) == key
    assert house in engine.world.locations_by_kind(house.kind)

"""The controls must work in the real engine, or no comparison means anything."""

from collections import Counter

import pytest

from village_sim.config import SimulationConfig
from village_sim.sdk import Simulation
from village_sim.simulation.baselines import CONTROLLERS
from village_sim.simulation.engine import SimulationEngine
from village_sim.world.models import LocationType

ALL = ["cognitive", *CONTROLLERS]


@pytest.fixture
def make_engine(tmp_path):
    engines = []

    def make(controller=None, agents=4, seed=7, **overrides):
        config = SimulationConfig(
            database_path=tmp_path / f"v{len(engines)}.db",
            seed=seed,
            starting_agents=agents,
            width=20,
            height=20,
            enable_parallel_tasks=False,
            persist_interval=50,
            **overrides,
        )
        engine = SimulationEngine(config, reset=True)
        engines.append(engine)
        if controller is not None:
            engine.set_controller(controller)
        return engine

    yield make
    for engine in engines:
        engine.close()


def _run(engine, ticks):
    """Step the engine; return how often each founder action happened."""
    counts = Counter()
    for _ in range(ticks):
        engine.step()
        counts.update(a.last_action for a in engine.agents if a.is_alive)
    return counts


def test_the_expected_controls_exist():
    assert set(CONTROLLERS) == {"random", "greedy", "oracle", "homebody"}


@pytest.mark.parametrize("ticks", [30, pytest.param(200, marks=pytest.mark.slow)])
@pytest.mark.parametrize("controller", ALL)
def test_controller_makes_every_decision(make_engine, controller, ticks, monkeypatch):
    decisions = Counter()
    for name, cls in CONTROLLERS.items():

        def spy(self, agent, engine, _name=name, _choose=cls.choose_action):
            decisions[_name] += 1
            return _choose(self, agent, engine)

        monkeypatch.setattr(cls, "choose_action", spy)

    engine = make_engine(controller)
    acted = sum(_run(engine, ticks).values())
    assert engine.world.tick == ticks
    if controller == "cognitive":
        assert not decisions
    else:
        assert decisions == {controller: acted}


@pytest.mark.parametrize("controller", ["greedy", "oracle", "homebody"])
def test_controller_meets_basic_needs(make_engine, controller):
    engine = make_engine(controller)
    founders = list(engine.agents)
    counts = _run(engine, 100)
    assert all(agent.is_alive for agent in founders)
    assert counts["rest"] > 0 and counts["eat"] > 0 and counts["gather"] > 0
    assert max(agent.hunger for agent in founders) < 0.9
    assert max(agent.fatigue for agent in founders) < 0.95


@pytest.mark.parametrize("controller", ["greedy", "oracle"])
def test_tired_agent_rests_in_its_house_but_not_in_the_open(make_engine, controller):
    engine = make_engine(controller, agents=1)
    agent = engine.agents[0]
    assert agent.home_key.startswith("house_")

    agent.position = engine.world.locations[agent.home_key].cells[0]
    agent.hunger, agent.fatigue, agent.energy, agent.fear = 0.1, 0.9, 0.2, 0.0
    engine.step()
    assert agent.last_action == "rest"

    agent.position = _wilderness(engine)
    agent.hunger, agent.fatigue, agent.energy, agent.fear = 0.1, 0.9, 0.2, 0.0
    engine.step()
    assert agent.last_action == "move"


@pytest.mark.parametrize("controller", ["greedy", "oracle", "homebody"])
def test_starving_agent_standing_in_the_field_feeds_itself(make_engine, controller):
    engine = make_engine(controller, agents=1)
    agent = engine.agents[0]
    agent.position = engine.world.nearest_location(
        LocationType.FIELD, agent.position
    ).cells[0]
    agent.inventory["food"] = 0
    agent.hunger = 0.95
    _run(engine, 4)
    assert agent.hunger < 0.6


def test_homebody_stocks_up_and_then_stays_put(make_engine):
    engine = make_engine("homebody", agents=1)
    agent = engine.agents[0]
    agent.hunger, agent.fatigue, agent.energy = 0.1, 0.1, 0.9
    agent.inventory["food"] = 0
    agent.position = engine.world.locations["field"].cells[0]
    engine.step()
    assert agent.last_action == "gather"
    agent.inventory["food"] = 10
    engine.step()
    assert agent.last_action == "rest"


def test_migrants_follow_the_condition_under_test(make_engine):
    engine = make_engine("greedy")
    set_up = []
    engine.for_every_agent(lambda agent: set_up.append(agent.agent_id))
    for agent in engine.agents[1:]:
        agent.is_alive = False
    _run(engine, 20)
    migrants = [a for a in engine.agents if a.agent_id.startswith("migrant_")]
    assert migrants
    assert {a.controller_type for a in migrants} == {"greedy"}
    assert {a.agent_id for a in migrants} <= set(set_up)


def test_child_inherits_the_controller_of_its_parent(make_engine):
    from village_sim.cognition import ActionProposal

    engine = make_engine("homebody", agents=2)
    mother, father = engine.agents
    mother.gender, father.gender = "female", "male"
    engine.world.tick = 200
    for agent in (mother, father):
        agent.position = engine.world.locations["well"].cells[0]
        agent.energy, agent.hunger, agent.health = 1.0, 0.0, 1.0
        agent.age, agent.last_reproduction_tick = 200, -100
    engine._update_agent_grid()
    set_up = []
    engine.for_every_agent(lambda agent: set_up.append(agent.agent_id))
    assert len(set_up) == 2
    engine.action_handler.execute(
        mother, ActionProposal("reproduce", "test", "a child")
    )
    assert len(engine.agents) == 3
    assert engine.agents[-1].controller_type == "homebody"
    assert engine.agents[-1].agent_id in set_up


def test_mbrl_is_refused_when_selected(make_engine):
    engine = make_engine()
    with pytest.raises(ValueError, match="mbrl"):
        engine.set_controller("mbrl")
    assert {a.controller_type for a in engine.agents} == {"cognitive"}


def test_the_sdk_refuses_controllers_that_cannot_run(tmp_path):
    config = SimulationConfig(database_path=tmp_path / "s.db", starting_agents=2)
    sim = Simulation.create(config, reset=True)
    try:
        handle = sim.agents.list()[0]
        for name in ("mbrl", "genius"):
            with pytest.raises(ValueError, match=name):
                handle.set_controller(name)
        handle.set_controller("greedy")
        assert handle.controller_type == "greedy"
    finally:
        sim.close()


def _wilderness(engine):
    from village_sim.world.models import GridPosition

    world = engine.world
    return next(
        GridPosition(x=x, y=y)
        for x in range(world.width)
        for y in range(world.height)
        if world.location_key_at(GridPosition(x=x, y=y)) is None
    )

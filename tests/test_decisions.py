"""What a real engine run must show about drives, plans, food and talk."""

from __future__ import annotations

import pytest

from village_sim.config import SimulationConfig
from village_sim.simulation.engine import SimulationEngine


@pytest.fixture
def make_engine(tmp_path):
    engines = []

    def make(**overrides):
        settings = {
            "database_path": tmp_path / f"v{len(engines)}.db",
            "seed": 7,
            "persist_interval": 10_000,
            "enable_parallel_tasks": False,
        }
        engine = SimulationEngine(SimulationConfig(**{**settings, **overrides}), reset=True)
        engines.append(engine)
        return engine

    yield make
    for engine in engines:
        engine.close()


def test_a_run_leaves_the_survival_drives_alone(make_engine):
    """Walking scores badly every tick; that must not wear down hunger and fatigue."""
    engine = make_engine()
    before = {
        (a.agent_id, trait): a.genetic_weights[trait]
        for a in engine.agents
        for trait in ("hunger", "fatigue")
    }
    for _ in range(40):  # evolution, the one remaining slow drift, starts at tick 50
        engine.step()
    after = {
        (a.agent_id, trait): a.genetic_weights[trait]
        for a in engine.agents
        for trait in ("hunger", "fatigue")
        if (a.agent_id, trait) in before
    }
    assert after == pytest.approx(before, abs=0.2)


def _act(engine, agent, action_type, **kwargs):
    from village_sim.cognition import ActionProposal

    return engine.action_handler.execute(
        agent, ActionProposal(action_type, "test", "test", **kwargs)
    )


def test_a_failed_action_is_reported_as_failed(make_engine):
    """A failure used to leave the previous action's name and score in place."""
    engine = make_engine()
    handler = engine.action_handler
    agent = engine.agents[0]
    agent.fatigue = agent.hunger = 0.5
    _act(engine, agent, "rest")
    assert handler.last_success[agent.agent_id]
    assert handler.last_outcomes[agent.agent_id] > 0

    agent.inventory["wood"] = 0
    line = _act(engine, agent, "write")

    assert "failure" in line
    assert not handler.last_success[agent.agent_id]
    assert handler.last_outcomes[agent.agent_id] == 0
    assert agent.last_action == "write"


def test_an_attack_leaves_its_own_outcome(make_engine):
    engine = make_engine()
    attacker, victim = engine.agents[:2]
    victim.position = attacker.position
    attacker.energy = attacker.calm = 0.8
    attacker.fatigue = attacker.hunger = 0.5
    _act(engine, attacker, "rest")
    _act(engine, attacker, "attack", target_agent_id=victim.agent_id)
    assert engine.action_handler.last_success[attacker.agent_id]
    assert engine.action_handler.last_outcomes[attacker.agent_id] < 0


def test_metacognition_counts_failures_not_moods(make_engine):
    """'Success' meant a score above -0.2, which a failed action always reached."""
    engine = make_engine(starting_agents=2)
    agent = engine.agents[0]
    engine.planner.get_next_action = lambda *_a, **_k: {
        "action_type": "write",
        "metadata": {},
    }
    agent.inventory["wood"] = 0
    engine.step()
    stats = agent.metacognitive_monitor.strategies["cognitive"]
    assert (stats.success_count, stats.failure_count) == (0, 1)


def _stand_at(engine, agent, location_key):
    agent.position = engine.world.locations[location_key].center


def test_eating_takes_food_from_somewhere(make_engine):
    """Scavenging used to feed an agent at any named place, even an empty one."""
    engine = make_engine()
    world = engine.world
    agent = engine.agents[0]
    agent.inventory["food"] = 0

    def scavenge(location, level):
        _stand_at(engine, agent, location)
        world.resource_levels[location] = level
        agent.hunger = 0.9
        _act(engine, agent, "eat")
        return 0.9 - agent.hunger, level - world.resource_levels[location]

    full_meal, full_cost = scavenge("field", 1.0)
    assert full_meal > 0 and full_cost > 0
    half_meal, half_cost = scavenge("field", full_cost / 2)
    assert half_cost == pytest.approx(full_cost / 2)
    assert half_meal == pytest.approx(full_meal / 2)

    assert scavenge("field", 0.0) == (0, 0)
    assert not engine.action_handler.last_success[agent.agent_id]
    assert scavenge("well", 1.0) == (0, 0)  # water, not food


def test_a_harvest_is_no_larger_than_the_crop(make_engine):
    engine = make_engine()
    world = engine.world
    agent = engine.agents[0]
    _stand_at(engine, agent, "field")

    def harvest(level):
        world.resource_levels["field"] = level
        agent.inventory["food"] = 0
        _act(engine, agent, "gather")
        return agent.inventory["food"], level - world.resource_levels["field"]

    full, cost = harvest(1.0)
    some, taken = harvest(cost * 0.7)
    assert 0 < some < full
    assert taken == pytest.approx(cost * 0.7)
    assert harvest(0.0) == (0, 0)
    assert not engine.action_handler.last_success[agent.agent_id]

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


def _walk(goal):
    yield goal
    for sub in goal.subgoals:
        yield from _walk(sub)


def test_self_made_goals_reach_their_maker_and_get_acted_on(make_engine):
    """All agents shared one queue, and no method knew how to pursue the goals."""
    engine = make_engine()
    submitted, worked_on = {}, {}
    submit = engine.planner.submit_intrinsic_goal

    def record(agent_id, goal_data, weight):
        submitted.setdefault(agent_id, set()).add(goal_data["name"])
        submit(agent_id, goal_data, weight)

    engine.planner.submit_intrinsic_goal = record
    for _ in range(60):
        engine.step()
        for agent in engine.agents:
            for goal in _walk(agent.goal_stack[0]) if agent.goal_stack else ():
                if goal.metadata.get("intrinsic"):
                    assert goal.name in submitted[agent.agent_id]
                    if any(g.name.startswith("op_") for g in _walk(goal)):
                        worked_on.setdefault(agent.agent_id, set()).add(goal.name)
    assert worked_on

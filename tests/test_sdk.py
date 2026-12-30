"""Contract tests for village_sim.sdk, run against a real engine."""

import pytest

from village_sim.config import SimulationConfig
from village_sim.sdk import ConfigBuilder, Simulation
from village_sim.simulation.scenarios import SCENARIOS


@pytest.fixture
def sim(tmp_path):
    config = ConfigBuilder().database(tmp_path / "v.db").agents(5).seed(3).build()
    with Simulation.create(config, reset=True) as simulation:
        yield simulation


def test_on_tick_reports_each_tick(sim):
    ticks = []
    sim.on_tick(lambda s, tick: ticks.append(tick))
    sim.run(3)
    assert ticks == [1, 2, 3]


def test_on_event_delivers_every_stored_event_once(sim):
    seen = []
    sim.on_event(lambda s, kind, event: seen.append((event["tick"], kind, event["summary"])))
    sim.run(5)
    stored = sim._engine.memory_store.list_events()
    assert stored
    assert seen == [(e.tick, e.event_type, e.summary) for e in stored]


def test_on_agent_death_fires_once_per_death_with_cause(sim):
    deaths = []
    sim.on_agent_death(lambda s, agent_id, cause: deaths.append((agent_id, cause)))
    victim = sim.agents.list()[0]
    victim._state().health = 0.0
    sim.run(3)
    assert deaths == [(victim.agent_id, "poor_health")]


def test_on_agent_death_fires_for_deaths_that_leave_no_event(sim):
    deaths = []
    sim.on_agent_death(lambda s, agent_id, cause: deaths.append((agent_id, cause)))
    victim = sim.agents.list()[0]
    victim._state().is_alive = False
    sim.step()
    assert deaths == [(victim.agent_id, "unknown")]


def test_a_tick_that_was_undone_reports_no_events(sim, monkeypatch):
    seen = []
    sim.on_event(lambda s, kind, event: seen.append((kind, event["tick"])))
    phase = type(sim._engine.pipeline[-1])
    with monkeypatch.context() as patch:
        patch.setattr(phase, "run", lambda *args: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            sim.step()
    sim.reopen()
    sim.run(2)
    stored = sim._engine.memory_store.list_events()
    assert seen == [(e.event_type, e.tick) for e in stored]


def test_reopen_goes_back_to_the_last_save_after_a_failed_tick(sim, monkeypatch):
    ticks = []
    sim.on_tick(lambda s, tick: ticks.append(tick))
    sim.run(2)
    sim._engine.save()
    sim.run(1)
    phase = type(sim._engine.pipeline[-1])
    with monkeypatch.context() as patch:
        patch.setattr(phase, "run", lambda *args: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            sim.step()
    with pytest.raises(RuntimeError, match="cut short"):
        sim.step()
    sim.reopen()
    assert sim.world.tick == 2
    sim.step()
    assert ticks == [1, 2, 3, 3]


def test_a_village_that_is_never_saved_cannot_be_reopened(tmp_path):
    config = ConfigBuilder().database(tmp_path / "n.db").agents(3).persist_interval(0).build()
    with Simulation.create(config, reset=True) as sim:
        sim.run(2)
        with pytest.raises(RuntimeError, match="never saved"):
            sim.reopen()
        assert sim.world.tick == 2


def test_a_murder_reports_the_victim_with_its_cause(sim):
    deaths = []
    sim.on_agent_death(lambda s, agent_id, cause: deaths.append((agent_id, cause)))
    victim, killer = (a._state() for a in sim.agents.list()[:2])
    population = sim._engine.population
    population.kill(victim, "killed", killer)
    population.kill(killer, "suicide")
    sim.step()
    assert sorted(deaths) == sorted([(victim.agent_id, "killed"), (killer.agent_id, "suicide")])


def test_hooks_survive_reset(sim):
    seen, deaths = [], []
    sim.on_event(lambda s, kind, event: seen.append(event["tick"]))
    sim.on_agent_death(lambda s, agent_id, cause: deaths.append(agent_id))
    sim.agents.list()[0]._state().is_alive = False
    sim.reset()
    assert sim.world.tick == 0
    sim.run(3)
    assert seen
    assert deaths == []


def test_failing_hook_does_not_stop_the_simulation(sim):
    def broken(*args):
        raise RuntimeError("consumer bug")

    sim.on_tick(broken)
    sim.on_event(broken)
    sim.run(2)
    assert sim.world.tick == 2


def test_unknown_controller_is_rejected_before_it_can_crash_a_tick(sim):
    agent = sim.agents.list()[0]
    with pytest.raises(ValueError, match="bananas"):
        agent.set_controller("bananas")
    assert agent.controller_type == "cognitive"
    agent.set_controller("greedy")
    sim.step()
    assert agent.controller_type == "greedy"


def test_builder_scenario_applies_the_scenario_settings():
    config = ConfigBuilder().scenario("C").build()
    assert config.scenario_name == "C"
    assert config.shortage_chance == SCENARIOS["C"].config_overrides["shortage_chance"]


def test_reset_to_another_scenario_drops_the_previous_settings(sim):
    sim.reset("C")
    assert sim.config.shortage_chance == SCENARIOS["C"].config_overrides["shortage_chance"]
    sim.reset("baseline")
    assert sim.config.scenario_name == "baseline"
    assert sim.config.shortage_chance == SimulationConfig().shortage_chance
    assert sim.config.seed == 3
    assert sim.config.starting_agents == 5


def test_reset_to_unknown_scenario_keeps_the_current_simulation(sim):
    sim.run(2)
    with pytest.raises(ValueError):
        sim.reset("atlantis")
    sim.step()
    assert sim.world.tick == 3

"""Metrics must not be possible to game: each test here breaks a flattering one."""

import pytest

from village_sim.config import SimulationConfig
from village_sim.simulation.engine import SimulationEngine
from village_sim.simulation.evaluation import build_behaviour_checks
from village_sim.simulation.metrics import compute_metrics
from village_sim.simulation.snapshot import build_snapshot


@pytest.fixture
def config(tmp_path):
    return SimulationConfig(
        database_path=tmp_path / "v.db",
        seed=7,
        starting_agents=4,
        width=20,
        height=20,
        enable_parallel_tasks=False,
        persist_interval=50,
    )


@pytest.fixture
def engine(config):
    engine = SimulationEngine(config, reset=True)
    engine.set_controller("homebody")
    yield engine
    engine.close()


def _set_vitals(engine, good):
    value = 1.0 if good else 0.0
    for agent in engine.agents:
        agent.energy = value
        agent.hunger = agent.fatigue = 1.0 - value


def test_survival_is_zero_when_everyone_dies(engine):
    engine.step()
    assert compute_metrics(engine).survival_rate == 1.0
    for agent in engine.agents:
        agent.is_alive = False
    metrics = compute_metrics(engine)
    assert metrics.survival_rate == 0.0
    assert metrics.stability_score == 0.0


def test_newcomers_do_not_hide_dead_founders(engine):
    for agent in engine.agents[1:]:
        agent.is_alive = False
    while not any(a.agent_id.startswith("migrant_") for a in engine.agents):
        engine.step()
    metrics = compute_metrics(engine)
    assert metrics.survival_rate == 0.25
    assert metrics.immigrants >= 2
    assert metrics.births == 0


def test_births_are_reported_apart_from_survival(engine):
    from village_sim.agents.factory import create_child_agent

    mother, father = engine.agents[:2]
    child = create_child_agent(
        mother, father, engine.world, engine.rng, 0, engine.agents
    )
    engine.agents.append(child)
    engine.agents[3].is_alive = False
    metrics = compute_metrics(engine)
    assert metrics.births == 1
    assert metrics.survival_rate == 0.75


def test_dead_founders_count_as_zero_wellbeing(engine):
    for _ in range(5):
        engine.step()
    alive = compute_metrics(engine).wellbeing
    assert 0.5 < alive <= 1.0
    # They die in perfect condition: a frozen or skipped corpse would look healthy.
    _set_vitals(engine, good=True)
    for agent in engine.agents:
        agent.is_alive = False
    for _ in range(5):
        engine.step()
    assert compute_metrics(engine).wellbeing == pytest.approx(alive / 2)


def test_wellbeing_is_a_time_average_and_not_the_last_reading(engine):
    for _ in range(9):
        _set_vitals(engine, good=False)
        engine.step()
    _set_vitals(engine, good=True)
    engine.step()
    assert compute_metrics(engine).wellbeing < 0.6


def test_wellbeing_uses_all_four_vitals(engine):
    engine.step()
    expected = sum(
        (a.energy + 1 - a.hunger + 1 - a.fatigue + a.health) / 4 for a in engine.agents
    ) / len(engine.agents)
    assert compute_metrics(engine).wellbeing == pytest.approx(expected)


def test_wellbeing_parts_show_what_the_average_hides(engine):
    _set_vitals(engine, good=True)
    for agent in engine.agents:
        agent.hunger = 1.0
        agent.inventory["food"] = 0
    engine.step()
    metrics = compute_metrics(engine)
    assert metrics.wellbeing > 0.6
    assert metrics.wellbeing_parts["satiety"] < 0.1
    assert metrics.wellbeing == pytest.approx(sum(metrics.wellbeing_parts.values()) / 4)


def test_wellbeing_is_unknown_before_the_first_tick(engine):
    assert compute_metrics(engine).wellbeing is None


def test_a_run_without_switches_reports_none(engine):
    for _ in range(12):
        engine.step()
    metrics = compute_metrics(engine)
    # The old metric counted the entries of this dictionary.
    assert all(a.metacognitive_monitor.strategies for a in engine.agents)
    assert metrics.strategy_switches == 0
    assert metrics.strategy_switch_rate == 0.0


def test_real_switches_are_counted_once_each(engine):
    agent = engine.agents[0]
    monitor = agent.metacognitive_monitor
    monitor.current_strategy = "homebody"
    for tick in range(300):
        monitor.record_outcome("homebody", success=False, tick=tick)
        monitor.record_outcome("greedy", success=True, tick=tick)
    for _ in range(12):
        engine.step()
    assert agent.controller_type == "greedy"
    metrics = compute_metrics(engine)
    assert metrics.strategy_switches == 1
    assert metrics.strategy_switch_rate == pytest.approx(1 / (4 * 12))


def test_a_switch_made_by_the_experimenter_is_not_the_agents_own(engine):
    engine.step()
    engine.set_controller("greedy")
    engine.step()
    assert compute_metrics(engine).strategy_switches == 0


def test_statistics_survive_save_and_resume(config):
    engine = SimulationEngine(config, reset=True)
    engine.set_controller("homebody")
    for _ in range(4):
        engine.step()
    engine.agents[0].is_alive = False
    engine.step()
    before = compute_metrics(engine)
    engine.close()

    resumed = SimulationEngine(config, reset=False)
    try:
        after = compute_metrics(resumed)
        assert after.survival_rate == before.survival_rate == 0.75
        assert after.wellbeing == pytest.approx(before.wellbeing)
        assert resumed.newcomer_controller == "homebody"
    finally:
        resumed.close()


def test_only_rules_from_direct_experience_carry_that_name(engine):
    for origin, text in (("reflection", "a"), ("direct_experience", "b")):
        engine.memory_store.upsert_rule(
            agent_id=engine.agents[0].agent_id,
            rule_text=text,
            condition_json={},
            effect_json={},
            confidence=0.5,
            last_validated_at=0,
            origin_type=origin,
        )
    assert compute_metrics(engine).direct_experience_rules_created == 1


def test_an_unmeasured_behaviour_fails_its_check():
    checks = build_behaviour_checks({})
    assert checks["passed"] == 0
    assert checks["total"] == len(checks["checks"]) == len(checks["failing"])


def test_behaviour_checks_follow_their_targets():
    checks = build_behaviour_checks({"survival_rate": 0.95, "goal_churn_rate": 0.5})
    assert checks["checks"]["survival_rate"]["passed"] is True
    assert checks["checks"]["goal_churn_rate"]["passed"] is False
    assert checks["passed"] == 1


def test_snapshot_reports_measurements_and_no_agi_score(engine):
    for _ in range(3):
        engine.step()
    metrics = build_snapshot(engine)["metrics"]
    assert not [key for key in metrics if "agi" in key or "readiness" in key]
    assert metrics["wellbeing"] == pytest.approx(compute_metrics(engine).wellbeing)
    assert metrics["births"] == 0
    assert 0 <= metrics["behaviour_checks_passed"] <= metrics["behaviour_checks_total"]

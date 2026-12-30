"""The experiment runner must detect effects, and must not invent them."""

import json
from dataclasses import replace

import pytest

from village_sim.config import SimulationConfig
from village_sim.simulation import ablation
from village_sim.simulation.ablation import (
    CONDITIONS,
    bootstrap_ci,
    first_divergence,
    format_report,
    run_ablation,
)

SMALL = SimulationConfig(starting_agents=3, width=20, height=20)


def starve_at_tick_4(engine):
    step = engine.step

    def patched():
        if engine.world.tick == 3:
            for agent in engine.agents:
                agent.hunger = 1.0
        return step()

    engine.step = patched


def test_an_unchanged_copy_shows_no_divergence_and_no_difference():
    result = run_ablation(
        {"a": ablation.unchanged, "b": ablation.unchanged},
        reference="a",
        seeds=[7, 11],
        ticks=12,
        config=SMALL,
        workers=0,
    )
    copy = result["conditions"]["b"]
    assert copy["first_divergence"] is None
    for name, row in copy["metrics"].items():
        assert row["difference"]["values"] == [0.0, 0.0], name
        assert row["difference"]["ci95"] == (0.0, 0.0)
    report = format_report(result)
    assert "none within 12 ticks" in report
    assert "no effect" not in report


def test_an_effect_is_found_at_the_tick_it_starts():
    result = run_ablation(
        {"normal": ablation.unchanged, "starved": starve_at_tick_4},
        reference="normal",
        seeds=[7, 11],
        ticks=6,
        config=SMALL,
        workers=0,
    )
    starved = result["conditions"]["starved"]
    assert starved["first_divergence_by_seed"] == {7: 4, 11: 4}
    # Satiety and not wellbeing: a hungry villager eats, which also gives energy.
    satiety = starved["metrics"]["wellbeing_parts.satiety"]
    low, high = satiety["difference"]["ci95"]
    assert low <= high < 0
    # Seeds are paired: seed by seed, difference = condition - reference.
    pairs = zip(
        starved["metrics"]["wellbeing"]["values"],
        result["conditions"]["normal"]["metrics"]["wellbeing"]["values"],
        starved["metrics"]["wellbeing"]["difference"]["values"],
        strict=True,
    )
    assert all(a - b == d for a, b, d in pairs)


def test_a_run_does_not_inherit_state_from_an_earlier_run():
    """Agents of every run are called agent_0, agent_1, ..."""

    def run(seed, ticks):
        return ablation.run_condition(ablation.unchanged, replace(SMALL, seed=seed), ticks)

    clean = run(7, 26)["hashes"]
    run(11, 60)
    assert run(7, 26)["hashes"] == clean


def test_the_placebo_changes_luck_for_good():
    def draws(name):
        numbers = []

        def condition(engine):
            CONDITIONS[name](engine)
            numbers.append(engine)

        ablation.run_condition(condition, replace(SMALL, seed=13), 20)
        return numbers[0].rng.random()

    assert draws("cognitive") == draws("cognitive")
    assert draws("cognitive") != draws("placebo")


def test_parallel_processes_give_the_same_result():
    conditions = {name: CONDITIONS[name] for name in ("homebody", "random")}
    options = dict(reference="homebody", seeds=[7], ticks=5, config=SMALL)
    results = [run_ablation(conditions, workers=w, **options) for w in (0, 2)]
    for result in results:
        for data in result["conditions"].values():
            del data["seconds"]
    assert results[0] == results[1]


def test_controller_conditions_replace_the_cognitive_agent():
    result = run_ablation(
        {name: CONDITIONS[name] for name in ("cognitive", "random")},
        reference="cognitive",
        seeds=[7],
        ticks=5,
        config=SMALL,
        workers=0,
    )
    assert result["conditions"]["random"]["first_divergence"] is not None


def _engine_under(name, tmp_path, ticks):
    from village_sim.simulation.engine import SimulationEngine

    engine = SimulationEngine(
        replace(
            SMALL,
            starting_agents=6,
            database_path=tmp_path / f"{name}.db",
            persist_interval=0,
        ),
        reset=True,
    )
    CONDITIONS[name](engine)
    logs = [line for _ in range(ticks) for line in engine.step()]
    engine.close()
    return engine, logs


CULTURE_LINES = ("coalition ", "grammar ", "concept ", "revolution ", "dream ")


def test_culture_off_really_stops_culture(tmp_path):
    on, on_logs = _engine_under("cognitive", tmp_path, 30)
    off, off_logs = _engine_under("culture_off", tmp_path, 30)
    assert on.emergent_norms_engine.outcomes
    assert not off.emergent_norms_engine.outcomes
    assert on.language_drift.token_frequency
    assert not off.language_drift.token_frequency
    assert [line for line in on_logs if line.startswith(CULTURE_LINES)]
    assert not [line for line in off_logs if line.startswith(CULTURE_LINES)]


def test_culture_off_replaces_only_methods_that_a_run_uses(tmp_path, monkeypatch):
    """Switching off what nobody calls would look like evidence of no effect."""
    from village_sim.simulation.engine import SimulationEngine

    switched, called = set(), set()

    def watch(target, **results):
        for method in results:
            name = f"{type(target).__name__}.{method}"
            original = getattr(target, method)
            switched.add(name)

            def watched(*args, _name=name, _original=original, **kwargs):
                called.add(_name)
                return _original(*args, **kwargs)

            setattr(target, method, watched)

    monkeypatch.setattr(ablation, "_disable", watch)
    engine = SimulationEngine(
        replace(SMALL, starting_agents=6, database_path=tmp_path / "v.db", persist_interval=0),
        reset=True,
    )
    ablation.culture_off(engine)
    for _ in range(60):
        engine.step()
    engine.close()
    # Rituals have never appeared in an ordinary run: see ARCHITECTURE.md, known limits.
    assert switched - called == {"RitualTransmission.synchronize_ritual"}


def test_neural_training_off_really_stops_training(tmp_path):
    _, on_logs = _engine_under("cognitive", tmp_path, 30)
    _, off_logs = _engine_under("neural_training_off", tmp_path, 30)
    assert [line for line in on_logs if "_train" in line]
    assert not [line for line in off_logs if "_train" in line]


def test_disabling_a_method_that_does_not_exist_is_an_error():
    with pytest.raises(AttributeError):
        ablation._disable(object(), no_such_method=None)


def test_a_crash_names_the_condition_and_the_seed():
    def broken(engine):
        raise KeyError("home")

    with pytest.raises(RuntimeError, match="'broken' failed on seed 7.*home"):
        run_ablation(
            {"broken": broken}, reference="broken", seeds=[7], ticks=1, config=SMALL, workers=0
        )


def test_first_divergence_counts_ticks_from_one():
    assert first_divergence(["a", "b"], ["a", "b"]) is None
    assert first_divergence(["x", "b"], ["a", "b"]) == 1
    assert first_divergence(["a", "x"], ["a", "b"]) == 2


def test_bootstrap_interval():
    assert bootstrap_ci([0.1]) is None
    low, high = bootstrap_ci([0.1, 0.2, 0.3, 0.4])
    assert 0.1 <= low < 0.25 < high <= 0.4
    low, high = bootstrap_ci([-0.5, 0.5, -0.4, 0.4])
    assert low < 0 < high


def test_command_line(tmp_path, capsys):
    output = tmp_path / "out.json"
    ablation.main(
        ["--conditions", "homebody,greedy", "--seeds", "7", "--ticks", "3"]
        + ["--agents", "2", "--workers", "0", "--output", str(output)]
    )
    assert "| greedy |" in capsys.readouterr().out
    assert set(json.loads(output.read_text())["conditions"]) == {"homebody", "greedy"}

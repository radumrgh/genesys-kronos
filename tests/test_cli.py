"""The command line does what its flags say."""

import json
import os
import signal
import sqlite3
import sys

import pytest

import main
from village_sim import cli_app
from village_sim.config import SimulationConfig
from village_sim.interrupt import StopAfterTick
from village_sim.memory.store import saved_scenario
from village_sim.simulation.engine import SimulationEngine
from village_sim.simulation.pipeline import AgentCognitionPhase


@pytest.fixture
def cli(monkeypatch, tmp_path):
    monkeypatch.setattr(cli_app.time, "sleep", lambda seconds: None)

    def run(*args):
        out = tmp_path / "out.json"
        cli_app.main([*args, "--output", str(out)])
        return json.loads(out.read_text())

    return run


def test_ticks_counts_from_where_the_saved_village_stopped(cli):
    assert cli("--ticks", "4")["tick"] == 4
    assert cli("--ticks", "4")["tick"] == 8
    assert cli("--ticks", "2")["tick"] == 10


def test_zero_ticks_changes_nothing(cli):
    cli("--ticks", "2")
    assert cli("--ticks", "0")["tick"] == 2


def test_reset_starts_over(cli):
    cli("--ticks", "3")
    assert cli("--ticks", "2", "--reset")["tick"] == 2


def test_db_selects_the_village(cli, tmp_path):
    cli("--ticks", "3")
    assert cli("--ticks", "1", "--db", str(tmp_path / "other.db"))["tick"] == 1


def test_seed_changes_the_village(cli):
    first = cli("--ticks", "2", "--reset", "--seed", "1")
    again = cli("--ticks", "2", "--reset", "--seed", "1")
    other = cli("--ticks", "2", "--reset", "--seed", "2")
    assert first["agents"] == again["agents"]
    assert first["agents"] != other["agents"]


@pytest.mark.parametrize("front_end", ["cli", "main"])
def test_a_saved_village_goes_on_with_its_own_scenario(monkeypatch, front_end):
    def run(*args):
        command = ["main.py", "--quiet", "--ticks", "2", *args]
        monkeypatch.setattr(sys, "argv", command)
        main.main()

    seen = []
    step = SimulationEngine.step
    monkeypatch.setattr(
        SimulationEngine, "step", lambda self: seen.append(self.config) or step(self)
    )
    run("--reset", "--scenario", "C")
    if front_end == "main":
        run()
        run("--scenario", "scarcity")  # another name for C
        with pytest.raises(SystemExit, match="scenario C"):
            run("--scenario", "A")
    else:
        cli_app.main(["--ticks", "2"])
    assert {config.scenario_name for config in seen} == {"C"}
    assert len({(config.shortage_chance, config.conflict_chance) for config in seen}) == 1
    run("--reset")
    assert seen[-1].scenario_name == "baseline"


@pytest.fixture
def terminal():
    """Ctrl+C works as in a terminal, also if the tests run in the background."""
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    signal.signal(signal.SIGINT, before)


@pytest.mark.parametrize("command", [["main.py"], ["cli.py"]])
def test_ctrl_c_finishes_the_tick_and_saves(monkeypatch, tmp_path, terminal, command):
    """The signal arrives in the middle of tick 3, long before the next regular save."""
    phase_run = AgentCognitionPhase.run

    def interrupted(self, engine):
        if engine.world.tick == 3:
            os.kill(os.getpid(), signal.SIGINT)
        return phase_run(self, engine)

    monkeypatch.setattr(AgentCognitionPhase, "run", interrupted)
    arguments = ["--reset", "--ticks", "40", "--db", str(tmp_path / "v.db")]
    before = signal.getsignal(signal.SIGINT)
    if command == ["main.py"]:
        monkeypatch.setattr(sys, "argv", ["main.py", "--quiet", *arguments])
        main.main()
    else:
        cli_app.main(arguments)
    assert signal.getsignal(signal.SIGINT) is before
    monkeypatch.undo()
    engine = SimulationEngine(SimulationConfig(database_path=tmp_path / "v.db"))
    assert engine.world.tick == 3
    assert engine.memory_store.list_events()[-1].tick == 3
    engine.close()


def test_a_background_job_goes_on_ignoring_ctrl_c(terminal):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    with StopAfterTick() as stop:
        os.kill(os.getpid(), signal.SIGINT)
        assert not stop.requested


def test_a_second_ctrl_c_stops_at_once(terminal):
    with pytest.raises(KeyboardInterrupt):
        with StopAfterTick() as stop:
            os.kill(os.getpid(), signal.SIGINT)
            assert stop.requested
            os.kill(os.getpid(), signal.SIGINT)
            pytest.fail("the second Ctrl+C was ignored")


def test_reading_the_scenario_leaves_the_file_alone(tmp_path):
    assert saved_scenario(tmp_path / "none.db") is None
    assert not (tmp_path / "none.db").exists()
    old = sqlite3.connect(tmp_path / "old.db")
    old.execute("CREATE TABLE events (id INTEGER)")
    old.close()
    before = (tmp_path / "old.db").read_bytes()
    assert saved_scenario(tmp_path / "old.db") is None
    assert (tmp_path / "old.db").read_bytes() == before


def test_negative_ticks_are_refused(cli):
    with pytest.raises(SystemExit):
        cli("--ticks", "-1")


@pytest.mark.parametrize("front_end", ["cli", "main"])
def test_a_village_that_is_open_elsewhere_is_reported(tmp_path, monkeypatch, front_end):
    path = tmp_path / "v.db"
    engine = SimulationEngine(SimulationConfig(database_path=path), reset=True)
    monkeypatch.setattr(sys, "argv", ["main.py", "--ticks", "1", "--reset", "--db", str(path)])
    with pytest.raises(SystemExit, match="v.db is already open"):
        main.main() if front_end == "main" else cli_app.main(["--ticks", "1", "--db", str(path)])
    engine.step()  # and the program that has it goes on undisturbed
    engine.close()

"""The command line does what its flags say."""

import json
import sqlite3
import sys

import pytest

import main
from village_sim import cli_app
from village_sim.memory.store import saved_scenario
from village_sim.simulation.engine import SimulationEngine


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

"""The command line does what its flags say."""

import json

import pytest

from village_sim import cli_app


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


def test_negative_ticks_are_refused(cli):
    with pytest.raises(SystemExit):
        cli("--ticks", "-1")

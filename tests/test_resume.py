"""A village that is closed and reopened must go on as if it had never stopped."""

from __future__ import annotations

import logging
import os
import pickle
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from village_sim.config import SimulationConfig
from village_sim.simulation.checkpoint import dump_state, load_state
from village_sim.simulation.engine import SimulationEngine

ROOT = Path(__file__).resolve().parents[1]

RUN = """
import hashlib, logging, sys
from pathlib import Path
from village_sim.config import SimulationConfig
from village_sim.simulation.engine import SimulationEngine
from village_sim.simulation.fingerprint import state_fingerprint
logging.disable(logging.CRITICAL)
path, seed, ticks, reset = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4] == "new"
engine = SimulationEngine(SimulationConfig(database_path=path, seed=seed), reset=reset)
for _ in range(ticks):
    lines = "\\n".join(engine.step())
    print(state_fingerprint(engine), hashlib.md5(lines.encode()).hexdigest()[:12])
engine.close()
"""


def _run(database: Path, hash_seed: int, seed: int, ticks: int, start: str) -> list[str]:
    """Run some ticks in a new process; one line per tick: state hash and log hash."""
    env = {**os.environ, "PYTHONHASHSEED": str(hash_seed), "PYTHONPATH": str(ROOT)}
    out = subprocess.run(
        [sys.executable, "-c", RUN, str(database), str(seed), str(ticks), start],
        env=env, capture_output=True, text=True,
    )
    assert out.returncode == 0, out.stderr[-3000:]
    return out.stdout.splitlines()


def _assert_resume_is_exact(tmp_path: Path, seed: int, before: int, after: int) -> None:
    whole = _run(tmp_path / "whole.db", 1, seed, before + after, "new")
    first = _run(tmp_path / "split.db", 2, seed, before, "new")
    second = _run(tmp_path / "split.db", 3, seed, after, "resume")
    assert len(whole) == before + after
    for tick, (a, b) in enumerate(zip(whole, first + second, strict=True), start=1):
        assert a == b, f"diverged at tick {tick}, resumed after tick {before}"


def test_resume_equals_an_uninterrupted_run(tmp_path):
    # 43 is not a multiple of the save interval: closing has to save by itself.
    _assert_resume_is_exact(tmp_path, seed=7, before=43, after=37)


@pytest.mark.slow
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_long_resume_equals_an_uninterrupted_run(tmp_path, seed):
    _assert_resume_is_exact(tmp_path, seed=seed, before=217, after=183)


def _config(path: Path, **changes) -> SimulationConfig:
    return SimulationConfig(database_path=path, seed=7, starting_agents=4, **changes)


def _weights(engine: SimulationEngine) -> dict[str, torch.Tensor]:
    return {
        agent.agent_id: torch.cat(
            [
                p.detach().flatten().clone()
                for p in engine.forward_model_manager.get(agent.agent_id).model.parameters()
            ]
        )
        for agent in engine.agents
        if agent.is_alive
    }


def test_villages_in_one_folder_keep_their_own_networks(tmp_path):
    config_a = _config(tmp_path / "a.db")
    config_b = SimulationConfig(database_path=tmp_path / "b.db", seed=8, starting_agents=4)
    first = SimulationEngine(config_a, reset=True)
    for _ in range(12):
        first.step()
    first.close()
    expected = _weights(first)
    second = SimulationEngine(config_b, reset=True)  # reuses the ids agent_0, agent_1, ...
    for _ in range(12):
        second.step()
    second.close()

    reopened = SimulationEngine(config_a)
    try:
        actual = _weights(reopened)
        assert actual.keys() == expected.keys()
        for agent_id, weights in expected.items():
            assert torch.equal(actual[agent_id], weights), agent_id
    finally:
        reopened.close()


def test_reopening_with_another_scenario_is_not_silent(tmp_path, caplog):
    SimulationEngine(_config(tmp_path / "v.db", scenario_name="C"), reset=True).close()
    SimulationEngine(_config(tmp_path / "v.db", scenario_name="C")).close()
    assert "scenario" not in caplog.text
    SimulationEngine(_config(tmp_path / "v.db")).close()
    assert "ran scenario C and goes on with the settings of baseline" in caplog.text


def test_a_village_is_one_file_after_closing(tmp_path):
    engine = SimulationEngine(_config(tmp_path / "v.db"), reset=True)
    for _ in range(3):
        engine.step()
    engine.close()
    assert [p.name for p in tmp_path.iterdir()] == ["v.db"]
    db = sqlite3.connect(tmp_path / "v.db")
    assert db.execute("PRAGMA freelist_count").fetchone()[0] == 0  # no old copies inside
    db.close()


HOLD = """
import sys
from pathlib import Path
from village_sim.config import SimulationConfig
from village_sim.simulation.engine import SimulationEngine
engine = SimulationEngine(SimulationConfig(database_path=Path(sys.argv[1]), seed=7, starting_agents=4))
engine.step()
engine.save()
print("open", flush=True)
sys.stdin.read()
"""


def test_only_one_program_can_open_a_village(tmp_path):
    """Two would overwrite each other's ticks and mix their events."""
    from village_sim.memory import VillageInUse

    path = tmp_path / "v.db"
    holder = subprocess.Popen(
        [sys.executable, "-c", HOLD, str(path)], env={**os.environ, "PYTHONPATH": str(ROOT)},
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )
    try:
        assert holder.stdout.readline() == "open\n"
        for reset in (False, True):
            with pytest.raises(VillageInUse, match="v.db"):
                SimulationEngine(_config(path), reset=reset)
        reader = sqlite3.connect(path)  # looking at a running village stays possible
        assert reader.execute("SELECT tick FROM checkpoint").fetchone()[0] == 1
        reader.close()
    finally:
        holder.kill()  # a program that dies must not leave the village locked
        holder.communicate()

    engine = SimulationEngine(_config(path))
    assert engine.world.tick == 1
    with pytest.raises(VillageInUse):
        SimulationEngine(_config(path))  # nor twice in one program
    engine.close()
    assert [p.name for p in tmp_path.iterdir()] == ["v.db"]
    SimulationEngine(_config(path)).close()


def test_a_file_that_cannot_be_opened_is_not_left_locked(tmp_path):
    (tmp_path / "v.db").write_text("not a database, but long enough to be looked at" * 40)
    for _ in range(2):
        with pytest.raises(sqlite3.DatabaseError, match="not a database"):
            SimulationEngine(_config(tmp_path / "v.db"))
    assert [p.name for p in tmp_path.iterdir()] == ["v.db"]


def test_a_crash_goes_back_to_the_last_save(tmp_path):
    """Events, beliefs and state must come from the same tick, not a mixture."""
    config = _config(tmp_path / "v.db", persist_interval=5)
    engine = SimulationEngine(config, reset=True)
    for _ in range(8):
        engine.step()
    on_disk = sqlite3.connect(tmp_path / "v.db")  # what is left if the process dies now
    assert on_disk.execute("SELECT MAX(tick) FROM events").fetchone()[0] <= 5
    assert on_disk.execute("SELECT MAX(updated_at) FROM beliefs").fetchone()[0] <= 5
    assert on_disk.execute("SELECT tick FROM checkpoint").fetchone()[0] == 5
    on_disk.close()
    engine.close()


def test_a_failed_tick_leaves_no_trace_in_the_database(tmp_path, monkeypatch):
    engine = SimulationEngine(_config(tmp_path / "v.db", persist_interval=5), reset=True)
    for _ in range(3):
        engine.step()
    events = len(engine.memory_store.list_events())
    monkeypatch.setattr(
        type(engine.pipeline[-1]), "run", lambda *_: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    with pytest.raises(RuntimeError, match="boom"):
        engine.step()
    assert len(engine.memory_store.list_events()) == events
    assert max(e.tick for e in engine.memory_store.list_recent_events(500)) <= 3
    engine.memory_store.close()


@pytest.mark.parametrize("error", [KeyboardInterrupt, RuntimeError])
def test_a_tick_that_was_cut_short_is_not_saved_on_closing(tmp_path, monkeypatch, error):
    """Ctrl+C lands inside a tick, and every client then closes the village."""
    from village_sim.simulation.fingerprint import state_fingerprint

    config = _config(tmp_path / "v.db", persist_interval=5)
    engine = SimulationEngine(config, reset=True)
    fingerprints = {}
    for _ in range(8):
        engine.step()
        fingerprints[engine.world.tick] = state_fingerprint(engine)
    handler = type(engine.action_handler)
    execute, calls = handler.execute, []

    def interrupted(*args):
        calls.append(args)
        if len(calls) == 2:  # one agent has acted, the others have not
            raise error
        return execute(*args)

    monkeypatch.setattr(handler, "execute", interrupted)
    with pytest.raises(error):
        engine.step()
    monkeypatch.setattr(handler, "execute", execute)
    engine.close()

    resumed = SimulationEngine(config)
    try:
        assert resumed.world.tick == 5
        assert state_fingerprint(resumed) == fingerprints[5]
        assert max(e.tick for e in resumed.memory_store.list_events()) <= 5
        for tick in (6, 7, 8):
            resumed.step()
            assert state_fingerprint(resumed) == fingerprints[tick]
    finally:
        resumed.close()


def test_a_village_does_not_go_on_after_a_tick_that_was_cut_short(tmp_path):
    """The next tick would build on people who are half updated, and save them."""
    from village_sim.simulation.fingerprint import state_fingerprint

    config = _config(tmp_path / "v.db", persist_interval=5)
    engine = SimulationEngine(config, reset=True)
    for _ in range(5):
        engine.step()
    saved = state_fingerprint(engine)
    other = sqlite3.connect(tmp_path / "v.db", isolation_level=None)
    other.execute("BEGIN IMMEDIATE")  # another program writes to the file for a moment
    engine.memory_store.connection.execute("PRAGMA busy_timeout=0")
    with pytest.raises(sqlite3.OperationalError, match="locked"):
        engine.step()
    other.close()

    for go_on in (engine.step, engine.save):
        with pytest.raises(RuntimeError, match="tick 6 was cut short"):
            go_on()
    engine.close()
    resumed = SimulationEngine(config)
    try:
        assert resumed.world.tick == 5
        assert state_fingerprint(resumed) == saved
    finally:
        resumed.close()


def test_a_village_that_cannot_be_saved_keeps_its_last_good_save(tmp_path):
    config = _config(tmp_path / "v.db", persist_interval=5)
    engine = SimulationEngine(config, reset=True)
    for _ in range(5):
        engine.step()
    engine.myth_engine.evolve_myths = lambda tick: []
    for _ in range(3):
        engine.step()
    with pytest.raises((pickle.PicklingError, AttributeError, TypeError)):
        engine.close()
    assert engine.memory_store.is_closed
    db = sqlite3.connect(tmp_path / "v.db")
    assert db.execute("SELECT tick FROM checkpoint").fetchone()[0] == 5
    assert db.execute("SELECT MAX(tick) FROM events").fetchone()[0] <= 5
    db.close()


def test_closing_does_not_fail_when_the_file_cannot_be_shrunk(tmp_path):
    engine = SimulationEngine(_config(tmp_path / "v.db", persist_interval=0), reset=True)
    engine.memory_store.commit()
    engine.memory_store.connection.execute("PRAGMA busy_timeout=0")
    other = sqlite3.connect(tmp_path / "v.db", isolation_level=None)
    other.execute("BEGIN IMMEDIATE")
    engine.close()
    assert engine.memory_store.is_closed
    other.close()


def test_interval_zero_never_saves(tmp_path):
    """For experiments that nobody resumes, and that may hold unsaveable patches."""
    engine = SimulationEngine(_config(tmp_path / "v.db", persist_interval=0), reset=True)
    engine.myth_engine.evolve_myths = lambda tick: []
    for _ in range(3):
        engine.step()
    assert engine.metrics_summary().total_actions > 0
    engine.close()
    db = sqlite3.connect(tmp_path / "v.db")
    assert db.execute("SELECT COUNT(*) FROM checkpoint").fetchone()[0] == 0
    db.close()


def _change_the_code(database: Path) -> None:
    db = sqlite3.connect(database)
    db.execute("UPDATE checkpoint SET code = 'another version'")
    db.commit()
    db.close()


def test_other_code_resumes_without_learned_state_and_says_so(tmp_path, caplog):
    config = _config(tmp_path / "v.db")
    engine = SimulationEngine(config, reset=True)
    for _ in range(12):
        engine.step()
    engine.close()
    _change_the_code(tmp_path / "v.db")

    with caplog.at_level(logging.WARNING, logger="genesys_kronos"):
        resumed = SimulationEngine(config)
    try:
        assert "learned state" in caplog.text
        assert resumed.world.tick == 12
        assert {a.agent_id: a.position for a in resumed.agents} == {
            a.agent_id: a.position for a in engine.agents
        }
        resumed.step()
    finally:
        resumed.close()


def test_other_code_keeps_the_condition_and_the_statistics(tmp_path):
    """An experiment goes on under its controller, and its wellbeing covers every tick."""
    config = _config(tmp_path / "v.db")
    engine = SimulationEngine(config, reset=True)
    engine.set_controller("greedy")
    engine.agents[0].is_alive = False
    for _ in range(12):
        engine.step()
    engine.close()
    before = engine.run_stats
    _change_the_code(tmp_path / "v.db")

    resumed = SimulationEngine(config)
    try:
        after = resumed.run_stats
        assert after.ticks == before.ticks == 12
        assert after.wellbeing_parts == before.wellbeing_parts
        assert after.living_agent_ticks == before.living_agent_ticks
        assert after.founder_ids == before.founder_ids
        for agent in resumed.agents[1:]:
            agent.is_alive = False
        while resumed.world.tick < 20:
            resumed.step()
        migrants = [a for a in resumed.agents if a.agent_id.startswith("migrant_")]
        assert migrants
        assert {a.controller_type for a in migrants} == {"greedy"}
    finally:
        resumed.close()


def test_state_keeps_shared_objects_shared():
    shared = [1]
    outside = object()
    blob = dump_state({"a": shared, "b": shared, "c": outside}, {"outside": outside})
    state = load_state(blob, {"outside": outside})
    assert state["a"] is state["b"]
    assert state["c"] is outside


def test_a_database_from_someone_else_cannot_run_code():
    class Attack:
        def __reduce__(self):
            return os.system, ("true",)

    with pytest.raises(pickle.UnpicklingError, match="system"):
        load_state(pickle.dumps(Attack()), {})


def test_a_database_from_someone_else_cannot_touch_other_databases(tmp_path):
    """Making an engine or a store opens a file, and may empty it."""
    config = SimulationConfig(database_path=str(tmp_path / "other.db"))

    class Attack:
        def __reduce__(self):
            return SimulationEngine, (config, True)

    with pytest.raises(pickle.UnpicklingError, match="SimulationEngine"):
        load_state(pickle.dumps(Attack()), {})
    assert not (tmp_path / "other.db").exists()

"""Metrics must not cost more as the history grows."""

from __future__ import annotations

from village_sim.config import SimulationConfig
from village_sim.memory.event_tally import SIGNALS, EventTally
from village_sim.memory.models import MemoryEvent
from village_sim.simulation.engine import SimulationEngine
from village_sim.simulation.snapshot import build_snapshot


def _engine(tmp_path, reset=True):
    return SimulationEngine(
        SimulationConfig(
            database_path=tmp_path / "v.db", seed=7, starting_agents=5, conflict_chance=1.0
        ),
        reset=reset,
    )


def _metrics_the_long_way(engine) -> tuple[int, int]:
    """Investigations with and without a recent signal, compared pair by pair."""
    events = engine.memory_store.list_events()
    signals = [(e.location, e.tick) for e in events if e.event_type in SIGNALS]
    looked = [(e.location, e.tick) for e in events if e.event_type == "action_investigate"]
    confirmed = sum(
        any(place == where and 0 <= tick - when <= 3 for where, when in signals)
        for place, tick in looked
    )
    return confirmed, len(looked) - confirmed


def _recount(engine) -> EventTally:
    tally = EventTally()
    for event in engine.memory_store.list_events():
        tally.add(event)
    return tally


def test_running_counts_equal_a_full_recount(tmp_path):
    engine = _engine(tmp_path)
    one, two = engine.agents[:2]  # they argue where they meet
    two.position = one.position
    one.trust[two.agent_id] = two.trust[one.agent_id] = 0.1
    for _ in range(40):
        engine.step()
    counts = engine.memory_store.event_tally()
    assert counts == _recount(engine)
    assert counts.total_actions > 100
    assert counts.conflicts > 0
    assert (counts.confirmed_investigations, counts.false_alarms) == _metrics_the_long_way(engine)
    engine.close()
    resumed = _engine(tmp_path, reset=False)
    assert resumed.memory_store.event_tally() == counts
    resumed.step()
    assert resumed.memory_store.event_tally() == _recount(resumed)
    resumed.close()


def test_a_snapshot_does_not_read_the_event_history(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    for _ in range(5):
        engine.step()
    build_snapshot(engine)  # the first one may count what is already stored
    queries: list[str] = []
    engine.memory_store.connection.set_trace_callback(queries.append)
    engine.step()
    build_snapshot(engine)
    engine.memory_store.connection.set_trace_callback(None)
    assert [q for q in queries if "from events" in q.lower()] == []
    engine.close()


def test_an_investigation_is_confirmed_by_a_signal_of_the_same_or_the_last_three_ticks():
    def event(tick, kind, place="forest"):
        return MemoryEvent(tick, place, ["a"], kind, 0.5, "", {})

    look, noise = "action_investigate", "noise_in_forest"
    tally = EventTally()
    for tick, kind in [(1, look), (2, look), (2, look), (2, noise), (5, look), (6, look)]:
        tally.add(event(tick, kind))
    tally.add(event(5, look, place="well"))
    assert tally.confirmed_investigations == 3  # both of tick 2, and tick 5
    assert tally.false_alarms == 3  # ticks 1 and 6, and the well

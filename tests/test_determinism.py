"""Same seed, same simulation, in any process."""

import os
import subprocess
import sys
from pathlib import Path

from village_sim.rng import RngStreams, stable_seed

ROOT = Path(__file__).resolve().parents[1]

SCRIPT = """
import hashlib, logging, sys
from pathlib import Path
from village_sim.config import SimulationConfig
from village_sim.simulation.engine import SimulationEngine
from village_sim.simulation.fingerprint import state_fingerprint
logging.disable(logging.CRITICAL)
engine = SimulationEngine(
    SimulationConfig(database_path=Path(sys.argv[1]), seed=int(sys.argv[2])), reset=True)
logs = hashlib.md5()
for _ in range(int(sys.argv[3])):
    logs.update("\\n".join(engine.step()).encode())
    print(state_fingerprint(engine), logs.hexdigest()[:12])
engine.close()
"""


def _run(tmp_path, name, hash_seed, seed=7, ticks=60):
    folder = tmp_path / name
    folder.mkdir()
    env = {**os.environ, "PYTHONHASHSEED": str(hash_seed), "PYTHONPATH": str(ROOT)}
    out = subprocess.run(
        [sys.executable, "-c", SCRIPT, str(folder / "v.db"), str(seed), str(ticks)],
        env=env, cwd=folder, capture_output=True, text=True, check=True,
    )
    return out.stdout.splitlines()


def test_same_seed_is_identical_across_processes(tmp_path):
    first = _run(tmp_path, "a", hash_seed=1)
    second = _run(tmp_path, "b", hash_seed=2)
    assert len(first) == 60
    for tick, (a, b) in enumerate(zip(first, second, strict=True), start=1):
        assert a == b, f"diverged at tick {tick}"


def test_different_seed_differs(tmp_path):
    assert _run(tmp_path, "a", 1, seed=7, ticks=5) != _run(tmp_path, "b", 1, seed=8, ticks=5)


def test_stable_seed_is_pinned():
    # A literal: if this changes, every published result changes with it.
    assert stable_seed(7, "agent_1") == 970091331
    assert stable_seed("ab", "c") != stable_seed("a", "bc")


def test_streams_are_independent():
    lone = RngStreams(7).get("weather").random()
    streams = RngStreams(7)
    streams.get("speech").random()
    assert streams.get("weather").random() == lone


def test_an_engine_does_not_depend_on_those_before_it(tmp_path):
    """Self-modification had one budget of changes per process, not per engine."""
    from village_sim.config import SimulationConfig
    from village_sim.simulation.engine import SimulationEngine

    def weights_after_a_review(name):
        engine = SimulationEngine(
            SimulationConfig(database_path=tmp_path / name, seed=7), reset=True
        )
        for agent in engine.agents:
            agent.efficiency_history = [1.0] * 20  # doing well, so weights change
        engine.world.tick = 24  # the review is due on tick 25
        engine.step()
        engine.close()
        return [agent.genetic_weights for agent in engine.agents]

    runs = [weights_after_a_review(f"{n}.db") for n in range(5)]
    assert all(run == runs[0] for run in runs)

"""Same seed, same simulation, in any process."""

import hashlib
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from village_sim.config import SimulationConfig
from village_sim.rng import RngStreams, stable_seed
from village_sim.simulation.engine import SimulationEngine
from village_sim.simulation.fingerprint import state_fingerprint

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


@pytest.mark.parametrize("ticks", [40, pytest.param(300, marks=pytest.mark.slow)])
def test_villages_in_one_process_do_not_touch_each_other(tmp_path, ticks):
    """Ticked in turns here, each village does what it does alone in a process."""
    seeds = (7, 8, 9)
    alone = [_run(tmp_path, f"alone{seed}", 1, seed=seed, ticks=ticks) for seed in seeds]
    before = random.getstate(), torch.get_rng_state()
    engines = [
        SimulationEngine(
            SimulationConfig(database_path=tmp_path / f"{seed}.db", seed=seed), reset=True
        )
        for seed in seeds
    ]
    logs = [hashlib.md5() for _ in seeds]
    together = [[] for _ in seeds]
    for _ in range(ticks):
        for engine, log, lines in zip(engines, logs, together):
            log.update("\n".join(engine.step()).encode())
            lines.append(f"{state_fingerprint(engine)} {log.hexdigest()[:12]}")
    for engine in engines:
        engine.close()
    assert together == alone
    assert random.getstate() == before[0], "a village used the random module"
    assert torch.equal(torch.get_rng_state(), before[1]), "a village used torch's own stream"


COMPONENTS = """
import json
from village_sim.agents.social_network import SocialNetworkGraph
from village_sim.cognition.attention import AttentionEngine
from village_sim.cognition.causal import CausalEngine
from village_sim.cognition.concept_formation import ConceptFormationEngine
from village_sim.cognition.curriculum import AutonomousCurriculum
from village_sim.cognition.global_workspace import CognitiveBid, GlobalWorkspace

names = [f"agent_{n}" for n in range(8)]
graph = SocialNetworkGraph()
for n, name in enumerate(names):
    graph.add_edge(name, names[(n + 1) % 8], "trust", 0.5)
print(json.dumps(graph.to_dict()))

tied = {"food": 0.6, "rest": 0.6, "safety": 0.6, "spatial_a": 0.6, "spatial_b": 0.6, "social": 0.6}
print(json.dumps(AttentionEngine()._cross_modal_binding(tied, None, {})))

causal = CausalEngine()
for effect in ("success", "failure", "warmth", "danger"):
    causal.observe("fire", effect)
    causal.observe("sun", effect)
print(json.dumps([causal.do("fire"), causal.abstract_subgraph(["fire", "sun"])]))

concepts = ConceptFormationEngine()
places = ("field", "tavern", "forest", "well", "quarry", "meadow")
beliefs = [
    {"subject": place, "predicate": "has", "object": what, "confidence": 0.5}
    for place in places for what in ("food", "wood", "stone")
]
print([(c.name, c.members) for c in concepts.ingest_beliefs(beliefs)])

failures = [{"action": a} for a in ("gather", "social", "explore", "craft")]
print(AutonomousCurriculum().assess_gaps(failures, []))

workspace = GlobalWorkspace()
for name in ("planner", "tom", "curiosity"):
    workspace.submit_bid(CognitiveBid(name, "rest", 0.5, 0.5, 0.5))
workspace.run_cycle()
print(workspace.get_active_modules())
"""


def test_no_component_depends_on_the_hash_seed():
    """Sets of names have another order in every process, so nothing may follow it."""
    outputs = set()
    for hash_seed in range(4):
        env = {**os.environ, "PYTHONHASHSEED": str(hash_seed), "PYTHONPATH": str(ROOT)}
        out = subprocess.run(
            [sys.executable, "-c", COMPONENTS],
            env=env, capture_output=True, text=True, check=True,
        )
        outputs.add(out.stdout)
    assert len(outputs) == 1

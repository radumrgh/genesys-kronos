"""Villages saved by older code, without a checkpoint and with removed features, must still load."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
import torch

from village_sim.config import SimulationConfig
from village_sim.simulation.engine import SimulationEngine

LEGACY_AGENT_FIELDS = {
    "controller_type": "mbrl",
    "use_continuous_movement": True,
    "metacognitive_monitor": {
        "strategies": {"mbrl": {"success_count": 9, "failure_count": 0, "avg_reward": 1.0}},
        "current_strategy": "mbrl",
    },
    "meta_reasoner": {"strategy_success": {"mbrl": [True]}},
    "redstone_learner": {
        "patterns": {"LEVER->PISTON": {"pattern_id": "pat_1", "confidence": 0.8}},
        "next_id": 2,
    },
}
LEGACY_ENGINE_STATE = {
    "redstone_project_manager": {"projects": {"p1": {"status": "active"}}, "next_id": 2},
}
LEGACY_CHECKPOINTS = ("adaptive_voxel_cnn", "mbrl")


def _config(tmp_path: Path) -> SimulationConfig:
    return SimulationConfig(
        database_path=tmp_path / "village.db",
        seed=7,
        starting_agents=3,
        width=20,
        height=20,
    )


def _downgrade(tmp_path: Path) -> None:
    """Rewrite a fresh save so that it looks like one from the old code."""
    db = sqlite3.connect(tmp_path / "village.db")
    db.execute("DROP TABLE checkpoint")
    db.execute("DROP TABLE village")
    for agent_id, payload in db.execute("SELECT agent_id, payload FROM agent_state").fetchall():
        agent = {**json.loads(payload), **LEGACY_AGENT_FIELDS}
        db.execute(
            "UPDATE agent_state SET payload = ? WHERE agent_id = ?",
            (json.dumps(agent), agent_id),
        )
        folder = tmp_path / "checkpoints" / agent_id
        folder.mkdir(parents=True)
        for name in LEGACY_CHECKPOINTS:
            torch.save({"weight": torch.zeros(2)}, folder / f"{name}.pt")
        (folder / "manifest.json").write_text(
            json.dumps({name: True for name in LEGACY_CHECKPOINTS})
        )

    (world,) = db.execute("SELECT payload FROM world_state").fetchone()
    db.execute("UPDATE world_state SET payload = ?", (json.dumps({**json.loads(world), "depth": 32}),))
    db.execute("CREATE TABLE engine_cognitive_state (id INTEGER PRIMARY KEY, payload TEXT)")
    db.execute(
        "INSERT INTO engine_cognitive_state VALUES (1, ?)", (json.dumps(LEGACY_ENGINE_STATE),)
    )
    db.commit()
    db.close()


def test_old_save_resumes_and_runs(tmp_path):
    engine = SimulationEngine(_config(tmp_path), reset=True)
    for _ in range(12):
        engine.step()
    engine.close()
    positions = {a.agent_id: a.position for a in engine.agents}
    _downgrade(tmp_path)

    resumed = SimulationEngine(_config(tmp_path), reset=False)
    try:
        assert resumed.world.tick == 12
        assert resumed.world.depth == 32
        assert {a.agent_id: a.position for a in resumed.agents} == positions
        assert {a.controller_type for a in resumed.agents} == {"cognitive"}
        for _ in range(12):
            resumed.step()
        assert resumed.world.tick == 24
    finally:
        resumed.close()


@pytest.mark.parametrize(
    ("saved", "expected"), [("greedy", "greedy"), ("mbrl", "cognitive"), (None, "cognitive")]
)
def test_statistics_and_newcomers_of_an_old_save_are_kept(tmp_path, saved, expected):
    engine = SimulationEngine(_config(tmp_path), reset=True)
    for _ in range(3):
        engine.step()
    engine.close()
    _downgrade(tmp_path)
    if saved is not None:
        stats = {
            "founder_ids": ["agent_0", "agent_1", "agent_2"],
            "ticks": 3,
            "living_agent_ticks": 9,
            "strategy_switches": 0,
            "part_sums": [4.5, 5.4, 6.3, 7.2],
        }
        state = {**LEGACY_ENGINE_STATE, "run_stats": stats, "newcomer_controller": saved}
        db = sqlite3.connect(tmp_path / "village.db")
        db.execute("UPDATE engine_cognitive_state SET payload = ?", (json.dumps(state),))
        db.commit()
        db.close()

    resumed = SimulationEngine(_config(tmp_path))
    try:
        assert resumed.newcomer_controller == expected
        assert resumed.run_stats.ticks == (3 if saved else 0)
        assert resumed.run_stats.wellbeing == (pytest.approx(0.65) if saved else None)
    finally:
        resumed.close()


def test_save_with_a_pending_circuit_plan_resumes(tmp_path):
    """A voxel village could be saved while an agent planned to place a block."""
    engine = SimulationEngine(_config(tmp_path), reset=True)
    engine.step()
    engine.close()
    step = {"name": "op_place", "priority": 1.0, "metadata": {"block": "lever"}}
    place = {"name": "place_circuit_components", "priority": 1.1, "subgoals": [step]}
    plan = {"name": "build_redstone_circuit", "priority": 1.2, "subgoals": [place]}
    db = sqlite3.connect(tmp_path / "village.db")
    db.execute("DELETE FROM checkpoint")
    for agent_id, payload in db.execute("SELECT agent_id, payload FROM agent_state").fetchall():
        agent = {**json.loads(payload), "goal_stack": [plan], "hunger": 0.1, "fatigue": 0.1}
        db.execute(
            "UPDATE agent_state SET payload = ? WHERE agent_id = ?",
            (json.dumps(agent), agent_id),
        )
    db.commit()
    db.close()

    resumed = SimulationEngine(_config(tmp_path), reset=False)
    try:
        for _ in range(3):
            resumed.step()
        assert resumed.world.tick == 4
        assert all(a.goal_stack[0].name == "survive" for a in resumed.agents)
    finally:
        resumed.close()

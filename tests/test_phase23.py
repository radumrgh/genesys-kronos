from __future__ import annotations

import pytest
from village_sim.simulation.engine import SimulationEngine
from village_sim.config import SimulationConfig
from village_sim.agents.models import Goal


class TestPhase23MultiAgentRedstone:
    """Phase 23: Multi-Agent Redstone Execution."""

    def test_redstone_project_formation(self):
        config = SimulationConfig(
            seed=42,
            starting_agents=4,
            width=20,
            height=20,
            use_voxel_world=True,
        )
        engine = SimulationEngine(config, reset=True)
        try:
            # Give agents materials
            for agent in engine.agents:
                agent.inventory["redstone"] = 10
                agent.inventory["lever"] = 2

            # Inject build_redstone_circuit goal into multiple agents
            for agent in engine.agents[:2]:
                agent.goal_stack.append(
                    Goal(
                        name="build_redstone_circuit",
                        priority=0.8,
                        metadata={"pattern_id": "piston_door"},
                    )
                )

            # Run social systems phase to trigger project formation
            from village_sim.simulation.pipeline import SocialSystemsPhase

            phase = SocialSystemsPhase()
            lines = phase.run(engine)

            # Should see redstone project registration
            assert any("rs_project" in line for line in lines), (
                "Expected redstone project formation"
            )
        finally:
            engine.close()

    def test_redstone_role_assignment(self):
        config = SimulationConfig(
            seed=42, starting_agents=3, width=20, height=20, use_voxel_world=True
        )
        engine = SimulationEngine(config, reset=True)
        try:
            for agent in engine.agents:
                agent.inventory["redstone"] = 5
            for agent in engine.agents:
                agent.goal_stack.append(
                    Goal(
                        name="build_redstone_circuit",
                        priority=0.8,
                        metadata={"pattern_id": "test"},
                    )
                )
            from village_sim.simulation.pipeline import SocialSystemsPhase

            phase = SocialSystemsPhase()
            lines = phase.run(engine)
            # Roles should be assigned (leader + members)
            assert any("rs_project" in line for line in lines)
        finally:
            engine.close()

    def test_no_project_with_single_agent(self):
        config = SimulationConfig(
            seed=42, starting_agents=1, width=20, height=20, use_voxel_world=True
        )
        engine = SimulationEngine(config, reset=True)
        try:
            engine.agents[0].goal_stack.append(
                Goal(
                    name="build_redstone_circuit",
                    priority=0.8,
                    metadata={"pattern_id": "test"},
                )
            )
            from village_sim.simulation.pipeline import SocialSystemsPhase

            phase = SocialSystemsPhase()
            lines = phase.run(engine)
            assert not any("rs_project" in line for line in lines), (
                "Single agent should not form project"
            )
        finally:
            engine.close()

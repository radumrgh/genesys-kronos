from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from village_sim.world.models import GridPosition
from village_sim.voxel import BlockType, VoxelWorld
from village_sim.agents.social_network import SocialNetworkGraph


@dataclass
class ProjectAssignment:
    agent_id: str
    role: str  # gatherer, builder, tester
    components: List[str] = field(default_factory=list)
    completed: bool = False


@dataclass
class RedstoneProject:
    project_id: str
    pattern_id: str
    components: List[str]
    leader_id: str
    members: Set[str] = field(default_factory=set)
    assignments: Dict[str, ProjectAssignment] = field(default_factory=dict)
    placed_blocks: Dict[GridPosition, BlockType] = field(default_factory=dict)
    status: str = "active"  # active, testing, complete, failed
    created_tick: int = 0

    def is_complete(self) -> bool:
        return all(a.completed for a in self.assignments.values())

    def completion_rate(self) -> float:
        if not self.assignments:
            return 0.0
        return sum(1 for a in self.assignments.values() if a.completed) / len(
            self.assignments
        )


class RedstoneProjectManager:
    """Manages multi-agent cooperative redstone construction projects."""

    def __init__(self):
        self.projects: Dict[str, RedstoneProject] = {}
        self._project_counter = 0

    def register_project(
        self,
        pattern_id: str,
        components: List[str],
        leader_id: str,
        member_ids: List[str],
        created_tick: int = 0,
    ) -> RedstoneProject:
        """Register a new cooperative project."""
        self._project_counter += 1
        project_id = f"proj_{self._project_counter}_{pattern_id}"
        project = RedstoneProject(
            project_id=project_id,
            pattern_id=pattern_id,
            components=components,
            leader_id=leader_id,
            members=set(member_ids),
            created_tick=created_tick,
        )
        self.projects[project_id] = project
        return project

    def assign_roles(
        self,
        project_id: str,
        agent_inventories: Dict[str, Dict[str, int]],
        social_graph: Optional[SocialNetworkGraph] = None,
    ) -> bool:
        """Assign gatherer/builder/tester roles to project members.

        Uses PageRank to select leader if not already set.
        """
        project = self.projects.get(project_id)
        if project is None:
            return False

        members = list(project.members)
        if not members:
            return False

        # If social graph available, use PageRank for leader
        if social_graph is not None and project.leader_id not in members:
            try:
                ranks = social_graph.pagerank()
                best = max(
                    (m for m in members if m in ranks),
                    key=lambda m: ranks.get(m, 0.0),
                    default=members[0],
                )
                project.leader_id = best
            except Exception:
                project.leader_id = members[0]

        # Assign components based on inventory
        gatherers = []
        builders = []
        for m in members:
            inv = agent_inventories.get(m, {})
            # If has building materials -> builder, else gatherer
            if any(
                inv.get(c, 0) > 0
                for c in project.components
                if c in ["redstone", "lever", "torch"]
            ):
                builders.append(m)
            else:
                gatherers.append(m)

        # Leader is always a tester
        assignments: Dict[str, ProjectAssignment] = {}
        for g in gatherers:
            assignments[g] = ProjectAssignment(
                agent_id=g, role="gatherer", components=project.components[:]
            )
        for b in builders:
            assignments[b] = ProjectAssignment(
                agent_id=b, role="builder", components=project.components[:]
            )
        if project.leader_id in members and project.leader_id not in assignments:
            assignments[project.leader_id] = ProjectAssignment(
                agent_id=project.leader_id,
                role="tester",
                components=project.components[:],
            )

        project.assignments = assignments
        return True

    def record_placement(
        self, project_id: str, agent_id: str, position: GridPosition, block: BlockType
    ) -> bool:
        """Record that an agent placed a block for this project."""
        project = self.projects.get(project_id)
        if project is None:
            return False
        if agent_id not in project.members:
            return False

        project.placed_blocks[position] = block

        # Check if this assignment is now complete
        assignment = project.assignments.get(agent_id)
        if assignment and not assignment.completed:
            # Simple heuristic: placed at least one block of required type
            block_name = block.name.lower()
            if block_name in assignment.components:
                assignment.components.remove(block_name)
            if not assignment.components:
                assignment.completed = True

        return True

    def check_circuit(self, project_id: str, redstone_engine) -> Tuple[bool, List[str]]:
        """Check if the built circuit works. Returns (success, log_lines)."""
        project = self.projects.get(project_id)
        if project is None:
            return False, []

        logs = []
        # Simple check: if any actuator powered, circuit works
        powered = False
        for pos, block in project.placed_blocks.items():
            if block in (BlockType.PISTON, BlockType.DISPENSER):
                power = redstone_engine.get_power(pos)
                if power > 0:
                    powered = True
                    logs.append(f"circuit {project_id}: {block.name} powered at {pos}")

        if powered:
            project.status = "complete"
            logs.append(f"circuit {project_id}: COMPLETE")
        else:
            project.status = "testing"
            logs.append(f"circuit {project_id}: incomplete, needs more components")

        return powered, logs

    def distribute_reward(
        self,
        project_id: str,
        agents: list,
        reward_fitness: float = 20.0,
        reward_trust: float = 0.1,
    ) -> List[str]:
        """Reward all project members when circuit completes."""
        project = self.projects.get(project_id)
        if project is None or project.status != "complete":
            return []

        logs = []
        for m in project.members:
            for agent in agents:
                if agent.agent_id == m:
                    # Fitness boost
                    agent.energy = min(1.0, agent.energy + 0.05)
                    agent.joy = min(1.0, agent.joy + 0.1)
                    # Mutual trust boost
                    for other_m in project.members:
                        if other_m != m:
                            current = agent.trust.get(other_m, 0.5)
                            agent.trust[other_m] = min(1.0, current + reward_trust)
                    logs.append(
                        f"project_reward -> {agent.name} gained trust and joy from {project_id}"
                    )
        return logs

    def get_agent_project(self, agent_id: str) -> Optional[RedstoneProject]:
        for p in self.projects.values():
            if agent_id in p.members and p.status == "active":
                return p
        return None

    def active_projects(self) -> List[RedstoneProject]:
        return [p for p in self.projects.values() if p.status == "active"]

    def state_dict(self) -> dict:
        return {
            "projects": [
                {
                    "project_id": p.project_id,
                    "pattern_id": p.pattern_id,
                    "components": p.components,
                    "leader_id": p.leader_id,
                    "members": list(p.members),
                    "status": p.status,
                    "created_tick": p.created_tick,
                }
                for p in self.projects.values()
            ]
        }

    def load_state_dict(self, state: dict) -> None:
        self.projects = {}
        for p_data in state.get("projects", []):
            project = RedstoneProject(
                project_id=p_data["project_id"],
                pattern_id=p_data["pattern_id"],
                components=p_data["components"],
                leader_id=p_data["leader_id"],
                members=set(p_data.get("members", [])),
                status=p_data.get("status", "active"),
                created_tick=p_data.get("created_tick", 0),
            )
            self.projects[project.project_id] = project


__all__ = ["RedstoneProjectManager", "RedstoneProject", "ProjectAssignment"]

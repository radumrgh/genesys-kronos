from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# The planner goal that practises each skill. A goal may only aim at one of these.
SKILL_GOALS = {
    "explore": "explore",
    "investigate": "explore",
    "experiment": "experiment",
    "talk": "socialize",
    "socialize": "socialize",
    "gather": "accumulate_wealth",
    "read": "seek_knowledge",
    "write": "seek_knowledge",
    "pray": "pray",
}


@dataclass
class IntrinsicGoal:
    """A self-generated goal driven by intrinsic motivation.

    Phase 31: Composable goals with AND, THEN, OR operators.
    Subgoals enable hierarchical intrinsic goal structures that
    bridge into the HTN planner.
    """

    name: str
    motivation_type: str  # "information_gain", "competence", "social", "curiosity"
    priority: float = 0.5
    target: str = ""
    progress: float = 0.0
    created_at: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    # Phase 31: composable subgoals
    subgoals: list["IntrinsicGoal"] = field(default_factory=list)
    composition: str = "THEN"  # "AND", "THEN", "OR"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "motivation_type": self.motivation_type,
            "priority": self.priority,
            "target": self.target,
            "progress": self.progress,
            "created_at": self.created_at,
            "metadata": dict(self.metadata),
            "subgoals": [sg.to_dict() for sg in self.subgoals],
            "composition": self.composition,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "IntrinsicGoal":
        return cls(
            name=str(data["name"]),
            motivation_type=str(data["motivation_type"]),
            priority=float(data.get("priority", 0.5)),
            target=str(data.get("target", "")),
            progress=float(data.get("progress", 0.0)),
            created_at=int(data.get("created_at", 0)),
            metadata=dict(data.get("metadata", {})),
            subgoals=[cls.from_dict(sg) for sg in data.get("subgoals", [])],
            composition=str(data.get("composition", "THEN")),
        )

    def is_finished(self) -> bool:
        return self.progress >= 1.0

    def update_progress(self, delta: float) -> None:
        self.progress = _clamp01(self.progress + delta)
        # Phase 31: propagate progress to parent for THEN compositions
        if self.subgoals and self.composition == "THEN":
            # Each completed subgoal contributes equally
            completed = sum(1 for sg in self.subgoals if sg.is_finished())
            self.progress = _clamp01(completed / max(1, len(self.subgoals)))


class OpenEndedGoalGenerator:
    """Generates goals from intrinsic motivation signals.

    Three motivation sources:
    1. Information gain — novelty and uncertainty reduction
    2. Competence gain — mastery of skills and macro-actions
    3. Social connection — integration and alliance formation

    Phase 31: Dynamic target generation from context, composable goals,
    HTN bridge support.
    """

    INFO_GAIN_THRESHOLD = 0.3
    COMPETENCE_THRESHOLD = 0.4
    SOCIAL_THRESHOLD = 0.35
    MAX_GOALS = 5
    GOAL_TIMEOUT = 200  # ticks

    def __init__(self, agent_id: str) -> None:
        self.agent_id = agent_id
        self.active_goals: list[IntrinsicGoal] = []
        self._history_entropy: list[float] = []
        self._last_macro_count = 0
        self._last_community_size = 0

    # ------------------------------------------------------------------
    # Motivation computation
    # ------------------------------------------------------------------

    def compute_information_gain(
        self,
        agent,
        recent_events: list[Any],
        sensory_field,
    ) -> float:
        """How much new information has the agent acquired recently?

        Approximated by event novelty + sensory field variance.
        """
        if not recent_events:
            return 0.0

        # Novel events = events with types not recently seen
        event_types = [e.event_type for e in recent_events]
        unique_types = len(set(event_types))
        novelty = unique_types / max(1, len(event_types))

        # Sensory entropy: high variance = more information
        sensory_entropy = 0.0
        if sensory_field is not None:
            flat = sensory_field.flatten()
            if flat:
                mean = sum(flat) / len(flat)
                variance = sum((x - mean) ** 2 for x in flat) / len(flat)
                sensory_entropy = min(1.0, variance * 4.0)

        return _clamp01(0.5 * novelty + 0.5 * sensory_entropy)

    def compute_competence_gain(self, agent) -> float:
        """How much has the agent's skill repertoire expanded?"""
        macros = getattr(agent, "discovered_macros", [])
        current_count = len(macros)
        delta = current_count - self._last_macro_count
        self._last_macro_count = current_count

        # Also factor in plan success rate
        success = getattr(agent, "plan_success_rate", 0.5)

        return _clamp01(delta * 0.3 + success * 0.5)

    def compute_social_motivation(
        self,
        agent,
        social_network,
    ) -> float:
        """How strong is the agent's need for social connection?"""
        # PageRank centrality
        pr = 0.0
        if social_network is not None:
            pr = social_network.get_reputation(agent.agent_id)

        # Community belonging
        community = None
        if social_network is not None:
            community = social_network.get_community(agent.agent_id)

        community_size = 0
        if community is not None and social_network is not None:
            communities = social_network.detect_communities()
            community_size = sum(1 for c in communities.values() if c == community)

        # Attachment strength
        avg_attach = 0.0
        if agent.attachment:
            avg_attach = sum(agent.attachment.values()) / len(agent.attachment)

        # Isolation penalty (only if agent has some connections)
        isolation = 0.0
        if avg_attach > 0.0:
            isolation = 1.0 - _clamp01(community_size / 5.0)

        return _clamp01(pr * 0.2 + avg_attach * 0.3 + isolation * 0.5)

    # ------------------------------------------------------------------
    # Dynamic target generation
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_target(motivation_type: str, agent, context) -> str:
        """Generate a context-specific target action for an intrinsic goal.

        Phase 31: Instead of fixed targets like 'investigate', targets are
        derived from the agent's current context (recent failures, sensory
        novelties, social situation).
        """
        if motivation_type == "information_gain":
            # Target: investigate the most novel thing in sensory field
            if (
                agent is not None
                and hasattr(agent, "sensory_field")
                and agent.sensory_field is not None
            ):
                # Simple heuristic: look for stimuli or agents
                return "investigate"
            return "explore"

        elif motivation_type == "competence":
            # Target: practise the most recent action a plan can aim at
            recent_actions = (
                getattr(agent, "recent_primitive_actions", [])
                if agent is not None
                else []
            )
            for action in reversed(recent_actions):
                if action in SKILL_GOALS:
                    return action
            return "experiment"

        elif motivation_type == "social":
            # Target: talk to the most trusted nearby agent
            if agent is not None and agent.attachment:
                best = max(agent.attachment.items(), key=lambda x: x[1])
                if best[1] > 0.3:
                    return "talk"
            return "socialize"

        return "explore"

    # ------------------------------------------------------------------
    # Goal generation
    # ------------------------------------------------------------------

    def generate_goals(
        self,
        agent,
        tick: int,
        recent_events: list[Any],
        sensory_field,
        social_network,
    ) -> list[IntrinsicGoal]:
        """Evaluate motivation signals and spawn new goals if thresholds met."""
        # Clean expired goals
        self.active_goals = [
            g
            for g in self.active_goals
            if tick - g.created_at < self.GOAL_TIMEOUT and g.progress < 1.0
        ]

        if len(self.active_goals) >= self.MAX_GOALS:
            return []

        new_goals: list[IntrinsicGoal] = []

        info_gain = self.compute_information_gain(agent, recent_events, sensory_field)
        if info_gain > self.INFO_GAIN_THRESHOLD:
            target = self._resolve_target("information_gain", agent, None)
            new_goals.append(
                IntrinsicGoal(
                    name=f"explore_novelty_{tick}",
                    motivation_type="information_gain",
                    priority=info_gain,
                    target=target,
                    created_at=tick,
                    metadata={"info_gain": info_gain, "target_reason": "dynamic"},
                )
            )

        competence = self.compute_competence_gain(agent)
        if competence > self.COMPETENCE_THRESHOLD:
            target = self._resolve_target("competence", agent, None)
            new_goals.append(
                IntrinsicGoal(
                    name=f"master_skill_{tick}",
                    motivation_type="competence",
                    priority=competence,
                    target=target,
                    created_at=tick,
                    metadata={"competence": competence, "target_reason": "dynamic"},
                )
            )

        social = self.compute_social_motivation(agent, social_network)
        if social > self.SOCIAL_THRESHOLD:
            target = self._resolve_target("social", agent, None)
            new_goals.append(
                IntrinsicGoal(
                    name=f"form_alliance_{tick}",
                    motivation_type="social",
                    priority=social,
                    target=target,
                    created_at=tick,
                    metadata={"social": social, "target_reason": "dynamic"},
                )
            )

        # Phase 31: Create composable goals for high-priority motivations
        for g in new_goals:
            if g.priority > 0.7 and not g.subgoals:
                # High priority goals get subgoals for richer structure
                if g.motivation_type == "information_gain":
                    g.subgoals = [
                        IntrinsicGoal(
                            name=f"{g.name}_locate",
                            motivation_type="information_gain",
                            priority=g.priority * 0.8,
                            target="investigate",
                            created_at=tick,
                        ),
                        IntrinsicGoal(
                            name=f"{g.name}_verify",
                            motivation_type="information_gain",
                            priority=g.priority * 0.6,
                            target="experiment",
                            created_at=tick,
                        ),
                    ]
                    g.composition = "THEN"

        # Add to active goals
        for g in new_goals:
            if len(self.active_goals) < self.MAX_GOALS:
                self.active_goals.append(g)

        return new_goals

    def select_action_from_goal(self, agent) -> str | None:
        """Phase 31: Deprecated — use to_htn_goal() for HTN bridge instead."""
        if not self.active_goals:
            return None
        best = max(self.active_goals, key=lambda g: g.priority * (1 - g.progress))
        if best.priority > 0.5:
            return best.target
        return None

    def to_htn_goal(self, agent) -> tuple[Any, float] | None:
        """Phase 31: Convert the highest-priority active intrinsic goal to
        an HTN Goal-compatible structure and return (goal_data, weight).

        Returns None if no qualifying intrinsic goal exists.
        """
        if not self.active_goals:
            return None
        best = max(self.active_goals, key=lambda g: g.priority * (1 - g.progress))
        if best.priority <= 0.5:
            return None

        weight = best.priority * getattr(agent, "curiosity", 0.5)

        goal_data = {
            "name": best.name,
            "target": best.target,
            "motivation_type": best.motivation_type,
            "priority": best.priority,
            "subgoals": [
                {
                    "name": sg.name,
                    "target": sg.target,
                    "priority": sg.priority,
                }
                for sg in best.subgoals
            ],
            "composition": best.composition,
        }
        return goal_data, weight

    def update_progress(self, goal_name: str, delta: float) -> None:
        for g in self.active_goals:
            if g.name == goal_name:
                g.update_progress(delta)
                return
            # Also check subgoals
            for sg in g.subgoals:
                if sg.name == goal_name:
                    sg.update_progress(delta)
                    g.update_progress(0)  # recompute parent progress
                    return

    def state_dict(self) -> dict[str, Any]:
        return {
            "active_goals": [g.to_dict() for g in self.active_goals],
            "last_macro_count": self._last_macro_count,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.active_goals = [
            IntrinsicGoal.from_dict(g) for g in state.get("active_goals", [])
        ]
        self._last_macro_count = state.get("last_macro_count", 0)


class GoalGeneratorManager:
    """Owns per-agent OpenEndedGoalGenerator instances."""

    def __init__(self) -> None:
        self._generators: dict[str, OpenEndedGoalGenerator] = {}

    def get_or_create(self, agent_id: str) -> OpenEndedGoalGenerator:
        if agent_id not in self._generators:
            self._generators[agent_id] = OpenEndedGoalGenerator(agent_id)
        return self._generators[agent_id]

    def get(self, agent_id: str) -> OpenEndedGoalGenerator | None:
        return self._generators.get(agent_id)

    def remove(self, agent_id: str) -> None:
        self._generators.pop(agent_id, None)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))

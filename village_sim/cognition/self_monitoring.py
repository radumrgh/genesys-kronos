from __future__ import annotations
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from village_sim.agents import AgentState
    from village_sim.memory import BeliefRecord


class SelfMonitoringEngine:
    """Self-monitoring with belief-conditioned inner monologue generation.

    Phase 33: Inner monologue is no longer 3 hardcoded strings. It is
    generated from the agent's current state: needs, beliefs, goals,
    social relationships, and temporal performance context.
    """

    def __init__(self):
        self.performance_history: list[dict[str, Any]] = []
        self.max_history = 50

    def record_action_result(
        self,
        agent: "AgentState",
        action: str,
        success: bool,
        expected_success: bool,
    ) -> None:
        """Record result of an action for self-evaluation."""
        entry = {
            "action": action,
            "success": success,
            "expected": expected_success,
            "tick": getattr(agent, "age", 0),
            "utility_delta": self._calculate_utility_delta(agent),
        }

        if len(self.performance_history) >= self.max_history:
            self.performance_history.pop(0)
        self.performance_history.append(entry)

    def _calculate_utility_delta(self, agent: "AgentState") -> float:
        """Calculate how agent's utility changed."""
        hunger_change = -0.1 if agent.hunger > 0.5 else 0.05
        energy_change = -0.05 if agent.energy < 0.3 else 0.1
        return hunger_change + energy_change

    # ------------------------------------------------------------------
    # Phase 33: Belief-conditioned narrative generation
    # ------------------------------------------------------------------

    def generate_self_commentary(
        self,
        agent: "AgentState",
        beliefs: list[BeliefRecord] | None = None,
        goal_stack: list | None = None,
        mental_models: dict[str, dict[str, Any]] | None = None,
    ) -> str | None:
        """Generate inner monologue about own performance and state.

        Phase 33: Generates a rich, contextually grounded narrative from
        the agent's needs, beliefs, goals, social state, and performance.
        Falls back to old hardcoded behavior only if no useful state.
        """
        if len(self.performance_history) < 3:
            return None

        # Phase 33: Always try belief-conditioned generation when agent
        # state is available. Use empty defaults if caller didn't pass them.
        return self._generate_belief_conditioned_commentary(
            agent,
            beliefs if beliefs is not None else [],
            goal_stack if goal_stack is not None else agent.goal_stack,
            mental_models if mental_models is not None else agent.mental_models,
        )

    def _generate_belief_conditioned_commentary(
        self,
        agent: "AgentState",
        beliefs: list[BeliefRecord] | None,
        goal_stack: list | None,
        mental_models: dict[str, dict[str, Any]] | None,
    ) -> str | None:
        """Build a narrative string from agent state components."""
        parts: list[str] = []
        related_beliefs: list[str] = []

        # 1. Need state
        need_part = self._need_state_narrative(agent)
        if need_part:
            parts.append(need_part)

        # 2. Belief about world (top belief by confidence)
        belief_part, belief_refs = self._belief_narrative(agent, beliefs)
        if belief_part:
            parts.append(belief_part)
            related_beliefs.extend(belief_refs)

        # 3. Goal progress
        goal_part = self._goal_narrative(agent, goal_stack)
        if goal_part:
            parts.append(goal_part)

        # 4. Social assessment
        social_part = self._social_narrative(agent, mental_models)
        if social_part:
            parts.append(social_part)

        # 5. Temporal context (performance trend)
        temporal_part = self._temporal_narrative(agent)
        if temporal_part:
            parts.append(temporal_part)

        if not parts:
            return None

        # Join into a coherent sentence
        # Use the first 2-3 most salient parts
        selected = parts[:3]
        if len(selected) == 1:
            return selected[0]
        elif len(selected) == 2:
            return f"{selected[0]} {selected[1]}"
        else:
            return f"{selected[0]} {selected[1]} {selected[2]}"

    @staticmethod
    def _need_state_narrative(agent: "AgentState") -> str | None:
        """Narrate current biological needs."""
        if agent.hunger > 0.8:
            return "My hunger is critical."
        elif agent.hunger > 0.6:
            return "I am getting hungry."

        if agent.fatigue > 0.8:
            return "I'm exhausted."
        elif agent.fatigue > 0.6:
            return "I feel tired."

        if agent.energy < 0.15:
            return "I have almost no energy left."
        elif agent.energy < 0.3:
            return "My energy is running low."

        if agent.fear > 0.7:
            return "I am very afraid."
        elif agent.fear > 0.4:
            return "I feel uneasy."

        if agent.calm < 0.2:
            return "I am deeply stressed."

        return None

    @staticmethod
    def _belief_narrative(
        agent: "AgentState", beliefs: list[BeliefRecord] | None
    ) -> tuple[str | None, list[str]]:
        """Narrate a high-confidence belief about the world."""
        if not beliefs:
            return None, []

        # Pick the highest-confidence belief that is about the world (not self)
        world_beliefs = [
            b for b in beliefs if b.confidence >= 0.5 and b.subject != agent.agent_id
        ]
        if not world_beliefs:
            return None, []

        top = max(world_beliefs, key=lambda b: b.confidence)
        
        # Use recursive grammar if available
        if agent.emergent_grammar:
            clause = f"{top.subject} {top.predicate} {top.object}"
            # Use "ATTITUDE" for the belief
            statement = agent.emergent_grammar.compose([clause], "ATTITUDE")
            if not statement:
                confidence_desc = "believe" if top.confidence > 0.7 else "suspect"
                statement = f"I {confidence_desc} that {clause}."
        else:
            confidence_desc = "believe" if top.confidence > 0.7 else "suspect"
            statement = (
                f"I {confidence_desc} that {top.subject} {top.predicate} {top.object}."
            )
        return statement, [f"{top.subject}:{top.predicate}:{top.object}"]

    @staticmethod
    def _goal_narrative(agent: "AgentState", goal_stack: list | None) -> str | None:
        """Narrate current goal intent."""
        if goal_stack:
            top_goal = goal_stack[-1]
            goal_name = getattr(top_goal, "name", str(top_goal))
            if goal_name and goal_name != "survive":
                return f"I'm trying to {goal_name.replace('_', ' ')}."

        # Fallback to agent.goal string
        if (
            agent.goal
            and agent.goal != "stabilize"
            and not agent.goal.startswith("intrinsic:")
        ):
            return f"I'm working on {agent.goal}."

        return None

    @staticmethod
    def _social_narrative(
        agent: "AgentState", mental_models: dict[str, dict[str, Any]] | None
    ) -> str | None:
        """Narrate social relationships."""
        if agent.attachment:
            best = max(agent.attachment.items(), key=lambda x: x[1])
            if best[1] > 0.7:
                return f"I trust {best[0]} deeply."
            elif best[1] > 0.4:
                return f"I feel connected to {best[0]}."

        if agent.trust:
            worst = min(agent.trust.items(), key=lambda x: x[1])
            if worst[1] < 0.2:
                return f"I am wary of {worst[0]}."

        return None

    def _temporal_narrative(self, agent: "AgentState") -> str | None:
        """Narrate performance trend over time."""
        if len(self.performance_history) < 5:
            return None

        recent = self.performance_history[-5:]
        successes = sum(1 for e in recent if e["success"])
        failures = len(recent) - successes

        if failures >= 3:
            return "Things are getting worse."
        elif successes >= 4:
            return "Things are improving."

        # Check unexpected outcomes
        unexpected = sum(1 for e in recent if e["success"] != e["expected"])
        if unexpected >= 2:
            return "The world is unpredictable lately."

        return None

    def _generate_hardcoded_commentary(self) -> str | None:
        """Fallback: original 3-string behavior with bugfix."""
        recent = self.performance_history[-5:]
        failures = sum(1 for e in recent if not e["success"])
        unexpected = sum(1 for e in recent if e["success"] != e["expected"])

        if failures >= 3:
            return "I'm failing too much. Need to adapt."
        elif unexpected >= 2:
            return "Things didn't go as expected. The world is unpredictable."

        successes = sum(1 for e in recent if e["success"])
        if successes >= 4:
            return "I'm doing well. Keep this up."

        return None

    # ------------------------------------------------------------------
    # Legacy methods
    # ------------------------------------------------------------------

    def evaluate_plan_success(
        self, agent: "AgentState", plan_goal: str, achieved: bool
    ) -> float:
        """Evaluate how successful a plan was."""
        if not self.performance_history:
            return 0.5

        recent = self.performance_history[-10:]
        success_rate = sum(1 for e in recent if e["success"]) / len(recent)

        if achieved:
            return min(1.0, success_rate + 0.2)
        else:
            return max(0.0, success_rate - 0.2)

    def get_performance_trend(self) -> str:
        """Get overall performance trend."""
        if len(self.performance_history) < 10:
            return "insufficient_data"

        recent = self.performance_history[-10:]
        successes = sum(1 for e in recent if e["success"])

        if successes >= 7:
            return "improving"
        elif successes >= 4:
            return "stable"
        else:
            return "declining"

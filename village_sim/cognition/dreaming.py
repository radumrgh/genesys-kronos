from __future__ import annotations

import random
from typing import TYPE_CHECKING, Any

from village_sim.cognition.goal_generation import SKILL_GOALS

if TYPE_CHECKING:
    from village_sim.agents.models import AgentState
    from village_sim.simulation.engine import SimulationEngine


class DreamEngine:
    """Phase 50+: Dreaming & Memory Consolidation.

    Generates counterfactual dream sequences during sleep and consolidates
    high-resonance episodic memories to reduce emotional load (PTSD).
    """

    def __init__(self, rng: random.Random | None = None) -> None:
        self.rng = rng or random.Random()
        self.recurring_themes: dict[str, int] = {}

    def process_dreams(
        self, agent: "AgentState", engine: "SimulationEngine"
    ) -> str | None:
        """Process dreams for a resting agent during the night.

        Returns a dream insight string if a significant dream occurred.
        """
        # Fetch recent experiences that haven't been heavily consolidated
        if not hasattr(engine, "memory_store"):
            return None

        recent = engine.memory_store.recent_events_for_agent(agent.agent_id, limit=30)
        if not recent:
            return None

        # Filter for actions
        experiences = [
            e
            for e in agent.experiences
            if e.get("type") == "action" and "action_type" in e
        ][-10:]

        if not experiences:
            return None

        # Pick a random recent experience to dream about, biased towards failures or high emotion
        exp = self.rng.choice(experiences)
        actual_action = exp.get("action_type")

        if not actual_action:
            return None

        # 1. Counterfactual Dream via NFM
        nfm = None
        if hasattr(engine, "forward_model_manager"):
            nfm = engine.forward_model_manager.get(agent.agent_id)

        insight = None
        if nfm is not None and getattr(nfm, "is_warm", False):
            # Imagine an alternative
            all_actions = [
                "move",
                "eat",
                "rest",
                "talk",
                "investigate",
                "gather",
                "trade",
                "reproduce",
                "write",
                "read",
                "tax",
                "enforce",
                "welfare",
                "craft",
                "build",
                "experiment",
                "pray",
            ]
            alt_action = self.rng.choice([a for a in all_actions if a != actual_action])

            # Simple simulation using current state as a proxy for the past state
            # A true implementation would store the pre-action state in the experience
            state_proxy = {
                "hunger": agent.hunger,
                "fatigue": agent.fatigue,
                "energy": agent.energy,
                "health": agent.health,
                "fear": agent.fear,
                "calm": agent.calm,
                "curiosity": agent.curiosity,
            }

            loc = engine.world.location_key_at(agent.position) or "unknown"
            pred_alt = nfm.predict(state_proxy, alt_action, loc)

            # Evaluate alternative
            alt_score = (
                pred_alt.get("delta_energy", 0)
                + pred_alt.get("delta_health", 0)
                + pred_alt.get("delta_calm", 0)
                - pred_alt.get("delta_hunger", 0)
                - pred_alt.get("delta_fatigue", 0)
                - pred_alt.get("delta_fear", 0)
            )

            if alt_score > 0.2:
                insight = f"I dreamt that instead of {actual_action}, I should have tried {alt_action}."
                agent.inner_monologue.append(insight)

                # Track recurring theme globally
                theme = f"regret_{actual_action}_try_{alt_action}"
                self.recurring_themes[theme] = self.recurring_themes.get(theme, 0) + 1

                # Optionally generate an intrinsic goal
                if self.rng.random() < 0.1 and alt_action in SKILL_GOALS:
                    goal_data = {
                        "name": f"explore_{alt_action}",
                        "target": alt_action,
                        "priority": 0.5 + self.rng.random() * 0.3,
                        "metadata": {"source": "dream_insight"},
                    }
                    engine.planner.submit_intrinsic_goal(
                        agent.agent_id, goal_data, weight=1.5
                    )
                    insight += " It gave me a new purpose."

        # 2. Emotional Memory Consolidation
        # If the agent is in high despair or fear, dreaming can process this
        if agent.fear > 0.6 or agent.despair > 0.6:
            agent.fear = max(0.0, agent.fear - 0.1)
            agent.despair = max(0.0, agent.despair - 0.1)
            agent.calm = min(1.0, agent.calm + 0.1)

            consolidation_msg = (
                "I dreamt of my fears and woke up feeling slightly more at peace."
            )
            agent.inner_monologue.append(consolidation_msg)
            if not insight:
                insight = consolidation_msg

        # 3. Narrative Ego reinforcement
        ns = getattr(agent, "narrative_self", None)
        if ns is not None and self.rng.random() < 0.2:
            ego = ns.identity_traits.get("ego_strength", 0.5)
            if ego > 0.7:
                ns.add_event(
                    tick=engine.world.tick,
                    event_type="dream",
                    interpretation="I dreamt of my own greatness.",
                    emotional_valence=0.3,
                )
            elif ego < 0.3:
                ns.add_event(
                    tick=engine.world.tick,
                    event_type="nightmare",
                    interpretation="I was paralyzed by my own inadequacy.",
                    emotional_valence=-0.3,
                )

        if insight:
            if not hasattr(agent, "recurring_dreams"):
                agent.recurring_dreams = []
            agent.recurring_dreams.append(insight)
            if len(agent.recurring_dreams) > 5:
                agent.recurring_dreams.pop(0)
            agent.last_dream_insight = insight

        return insight

    def process_collective_unconscious(self, engine: "SimulationEngine") -> list[str]:
        """Tier 3: Translates recurring population themes into Myths."""
        lines = []
        if not hasattr(engine, "myth_engine"):
            return lines

        alive_count = len([a for a in engine.agents if a.is_alive])
        if alive_count == 0:
            return lines

        threshold = max(3, alive_count * 0.3)
        themes_to_clear = []

        for theme, count in self.recurring_themes.items():
            if count >= threshold:
                # Trigger myth generation
                myth = engine.myth_engine.create_myth_from_event(
                    event_name=theme,
                    resonance=0.8,
                    generation=engine.world.tick // 1000,
                )
                lines.append(
                    f"myth_born   -> Dream theme '{theme}' manifested as {myth.name}"
                )
                themes_to_clear.append(theme)

                # Global boost to calm and curiosity for all living agents
                for agent in engine.agents:
                    if agent.is_alive:
                        agent.calm = min(1.0, agent.calm + 0.1)
                        agent.curiosity = min(1.0, agent.curiosity + 0.1)
                        agent.inner_monologue.append(
                            f"The collective dream of {theme} brings us together."
                        )

        for theme in themes_to_clear:
            del self.recurring_themes[theme]

        return lines

    def state_dict(self) -> dict[str, Any]:
        return {"recurring_themes": dict(self.recurring_themes)}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.recurring_themes = state.get("recurring_themes", {})

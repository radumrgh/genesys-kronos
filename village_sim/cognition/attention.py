from __future__ import annotations
from typing import TYPE_CHECKING, Any
import math

if TYPE_CHECKING:
    from village_sim.agents import AgentState
    from village_sim.world import World


class AttentionEngine:
    """Selective attention with learned per-agent weights and sensory integration.

    Phase 30 upgrades:
    - Per-agent salience weights (initialized from genetic_weights)
    - Relevance feedback learning (weights update based on outcome)
    - SensoryField integration (salience over grid cells)
    - NFM surprise signal (prediction error as attention magnet)
    - Softmax selection with curiosity-driven temperature
    """

    LEARNING_RATE = 0.05
    MAX_WEIGHT = 2.0
    MIN_WEIGHT = 0.1

    # Base category names mapped from genetic weight keys
    DEFAULT_WEIGHT_MAP = {
        "hunger": 0.3,
        "fatigue": 0.25,
        "fear": 0.2,
        "social": 0.15,
        "opportunity": 0.1,
    }

    def __init__(self):
        # Per-agent weights stored externally in agent.genetic_weights
        pass

    def _get_weights(self, agent: AgentState) -> dict[str, float]:
        """Resolve per-agent salience weights from genetic_weights or defaults."""
        weights = {}
        for key, default in self.DEFAULT_WEIGHT_MAP.items():
            weights[key] = agent.genetic_weights.get(key, default)
        # Map social/altruism to social weight
        if "social" not in weights and "altruism" in agent.genetic_weights:
            weights["social"] = agent.genetic_weights["altruism"]
        return weights

    def compute_salience(
        self,
        agent: AgentState,
        world: "World",
        sensory_field=None,
        nfm_surprise: dict[str, float] | None = None,
        social_context: dict[str, Any] | None = None,
    ) -> dict[str, float]:
        """Compute salience scores for different stimuli.

        Args:
            agent: The agent whose attention to compute.
            world: The world state.
            sensory_field: Optional SensoryField for spatial salience.
            nfm_surprise: Optional dict of prediction errors per category.
            social_context: Optional social context for cross-modal binding.
        """
        weights = self._get_weights(agent)
        salience = {}

        # Biological need salience
        if agent.hunger > 0.5:
            salience["food"] = agent.hunger * weights.get("hunger", 0.3)
        else:
            salience["food"] = 0.0

        if agent.fatigue > 0.5:
            salience["rest"] = agent.fatigue * weights.get("fatigue", 0.25)
        else:
            salience["rest"] = 0.0

        if agent.fear > 0.4:
            salience["safety"] = agent.fear * weights.get("fear", 0.2)
        else:
            salience["safety"] = 0.0

        # Social salience
        salience["social"] = self._assess_social_salience(agent, weights)

        # Opportunity salience
        salience["opportunity"] = self._assess_opportunity_salience(
            agent, world, weights
        )

        # Phase 30: Sensory field integration
        if sensory_field is not None:
            spatial_salience = self._compute_spatial_salience(sensory_field, weights)
            salience.update(spatial_salience)

        # Phase 30: NFM surprise signal
        if nfm_surprise is not None:
            for key, error in nfm_surprise.items():
                surprise_key = f"surprise_{key}"
                salience[surprise_key] = abs(error) * 0.5

        # Tier 2: Cross-modal attention binding
        salience = self._cross_modal_binding(salience, agent, social_context)

        return salience

    def _cross_modal_binding(
        self,
        salience: dict[str, float],
        agent: AgentState,
        social_context: dict[str, Any] | None,
    ) -> dict[str, float]:
        """Tier 2: Integrate visual, spatial, and social attention into unified saliency.

        Uses multiplicative gain when modalities agree (e.g. food detected visually
        AND socially AND spatially gets boosted; conflicting signals are dampened).
        """
        if social_context is None:
            return salience

        # Extract modality-specific signals
        visual_keys = {"food", "rest", "safety"}
        spatial_keys = {k for k in salience if k.startswith("spatial_")}
        social_keys = {"social"}

        visual_score = max((salience.get(k, 0.0) for k in visual_keys), default=0.0)
        spatial_score = max((salience.get(k, 0.0) for k in spatial_keys), default=0.0)
        social_score = max((salience.get(k, 0.0) for k in social_keys), default=0.0)

        # Check for cross-modal agreement (conjunctive enhancement)
        # If multiple modalities signal the same need, boost the primary key
        if visual_score > 0.3 and spatial_score > 0.3:
            # Visual + spatial agreement → boost the strongest visual key
            primary = max(visual_keys, key=lambda k: salience.get(k, 0.0))
            salience[primary] = min(2.0, salience.get(primary, 0.0) * 1.3)

        if visual_score > 0.3 and social_score > 0.3:
            # Social cue reinforces visual → boost
            primary = max(visual_keys, key=lambda k: salience.get(k, 0.0))
            salience[primary] = min(2.0, salience.get(primary, 0.0) * 1.2)
            # Also boost social
            salience["social"] = min(2.0, salience.get("social", 0.0) * 1.15)

        if spatial_score > 0.3 and social_score > 0.3:
            # Social + spatial agreement
            if spatial_keys:
                primary = max(spatial_keys, key=lambda k: salience.get(k, 0.0))
                salience[primary] = min(2.0, salience.get(primary, 0.0) * 1.2)

        # Create unified "bound" salience entries for high-conjunction items
        bound_keys = []
        if visual_score > 0.3 and spatial_score > 0.3 and social_score > 0.3:
            bound_keys.append(
                "unified_threat"
                if salience.get("safety", 0) > salience.get("food", 0)
                else "unified_opportunity"
            )

        for bk in bound_keys:
            salience[bk] = min(
                2.0, (visual_score + spatial_score + social_score) / 3.0 * 1.5
            )

        return salience

    def _assess_social_salience(
        self, agent: AgentState, weights: dict[str, float]
    ) -> float:
        """Assess social stimuli importance."""
        if not agent.attachment:
            return 0.0
        max_attachment = max(agent.attachment.values()) if agent.attachment else 0.0
        return max_attachment * weights.get("social", 0.15)

    def _assess_opportunity_salience(
        self, agent: "AgentState", world: "World", weights: dict[str, float]
    ) -> float:
        """Assess resource opportunity salience."""
        current_loc = world.location_key_at(agent.position)
        if not current_loc:
            return 0.0

        available = world.available_resource(current_loc)
        if available > 0:
            return min(1.0, available) * weights.get("opportunity", 0.1)
        return 0.0

    def _compute_spatial_salience(
        self, sensory_field, weights: dict[str, float]
    ) -> dict[str, float]:
        """Compute salience from SensoryField grid cells.

        Aggregates terrain, agent, stimulus, and resource presence into
        spatial attention maps.
        """
        spatial = {}
        if not hasattr(sensory_field, "grid") or sensory_field.grid is None:
            return spatial

        grid = sensory_field.grid
        food_cells = 0
        agent_cells = 0
        danger_cells = 0
        total_cells = len(grid) * len(grid[0]) if grid else 0

        for row in grid:
            for cell in row:
                if hasattr(cell, "resources") and cell.resources:
                    food_cells += 1
                if hasattr(cell, "agents") and cell.agents:
                    agent_cells += 1
                if hasattr(cell, "stimuli") and cell.stimuli:
                    danger_cells += 1

        if total_cells > 0:
            spatial["spatial_food"] = (food_cells / total_cells) * weights.get(
                "hunger", 0.3
            )
            spatial["spatial_agents"] = (agent_cells / total_cells) * weights.get(
                "social", 0.15
            )
            spatial["spatial_danger"] = (danger_cells / total_cells) * weights.get(
                "fear", 0.2
            )

        return spatial

    def update_attention_focus(
        self,
        agent: AgentState,
        salience: dict[str, float],
    ) -> None:
        """Update agent's attention focus using softmax with curiosity temperature."""
        if not salience:
            agent.attention_focus = []
            return

        # Phase 30: Softmax selection with curiosity-driven temperature
        temperature = max(0.1, 1.0 - agent.curiosity)
        items = list(salience.items())
        scores = [max(0.0, s) for _, s in items]
        total = sum(math.exp(s / temperature) for s in scores)

        if total == 0:
            agent.attention_focus = []
            return

        probs = [math.exp(s / temperature) / total for s in scores]
        # Select top-3 by probability (or fewer if less available)
        indexed = sorted(enumerate(probs), key=lambda x: x[1], reverse=True)
        focus = [items[i][0] for i, _ in indexed[:3]]
        agent.attention_focus = focus

    def should_ignore(self, stimulus: str, agent: AgentState) -> bool:
        """Determine if a stimulus should be ignored."""
        if stimulus in agent.attention_focus:
            return False

        if stimulus in ["weather", "distant_sounds"] and agent.energy < 0.3:
            return True

        return True

    def apply_relevance_feedback(
        self,
        agent: AgentState,
        attended: str,
        outcome_score: float,
    ) -> None:
        """Update salience weights based on whether attending to something helped.

        If outcome_score > 0 (attending led to good outcome), increase weight
        for the attended category. If outcome_score < 0, decrease it.
        """
        # Map attended focus to weight key
        attended_key = self._map_focus_to_weight_key(attended)
        if attended_key is None:
            return

        current = agent.genetic_weights.get(
            attended_key, self.DEFAULT_WEIGHT_MAP.get(attended_key, 0.5)
        )
        if outcome_score > 0:
            new_weight = current + self.LEARNING_RATE * (1.0 - current)
        else:
            new_weight = current - self.LEARNING_RATE * current

        new_weight = max(self.MIN_WEIGHT, min(self.MAX_WEIGHT, new_weight))
        agent.genetic_weights[attended_key] = new_weight

    @staticmethod
    def _map_focus_to_weight_key(focus: str) -> str | None:
        """Map an attention focus string back to a genetic weight key."""
        mapping = {
            "food": "hunger",
            "rest": "fatigue",
            "safety": "fear",
            "social": "social",
            "opportunity": "curiosity",
            "spatial_food": "hunger",
            "spatial_agents": "social",
            "spatial_danger": "fear",
        }
        # Handle surprise keys
        if focus.startswith("surprise_"):
            return "curiosity"
        return mapping.get(focus)

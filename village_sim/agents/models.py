from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from village_sim.world.models import GridPosition
from enum import Enum
from village_sim.simulation.coefficients import COEFFICIENTS

CO_AGENT = COEFFICIENTS["agent"]

# Planner operators that old saves may still hold but that no longer exist.
RETIRED_OPERATORS = frozenset({"op_place"})


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def nudge_weight(weight: float, delta: float) -> float:
    """Shift a drive weight. The cap of 2.0 must not pull down a drive born above it."""
    return max(0.1, min(max(2.0, weight), weight + delta))


class GoalStatus(str, Enum):
    PENDING = "pending"
    ACTIVE = "active"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Goal:
    name: str
    priority: float = 1.0
    status: GoalStatus = GoalStatus.PENDING
    subgoals: list[Goal] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    parent: Optional[Goal] = field(default=None, repr=False)
    depth: int = field(default=0, repr=False)
    chain_reasoning: list[str] = field(default_factory=list, repr=False)

    def add_subgoal(self, goal: Goal):
        goal.parent = self
        goal.depth = self.depth + 1
        self.subgoals.append(goal)

    def to_dict(self) -> dict[str, Any]:
        status_value = (
            self.status.value
            if isinstance(self.status, GoalStatus)
            else str(self.status)
        )
        return {
            "name": self.name,
            "priority": self.priority,
            "status": status_value,
            "subgoals": [g.to_dict() for g in self.subgoals],
            "metadata": self.metadata,
            "depth": self.depth,
            "chain_reasoning": self.chain_reasoning,
        }

    def to_persisted_dict(self) -> dict[str, object]:
        status_value = (
            self.status.value
            if isinstance(self.status, GoalStatus)
            else str(self.status)
        )
        return {
            "name": self.name,
            "priority": self.priority,
            "status": status_value,
            "subgoals": [goal.to_persisted_dict() for goal in self.subgoals],
            "metadata": self.metadata,
            "depth": self.depth,
            "chain_reasoning": self.chain_reasoning,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], parent: Optional[Goal] = None) -> Goal:
        goal = cls(
            name=data["name"],
            priority=data.get("priority", 1.0),
            status=GoalStatus(data.get("status", "pending")),
            metadata=data.get("metadata", {}),
            depth=data.get("depth", 0),
            chain_reasoning=data.get("chain_reasoning", []),
        )
        goal.parent = parent
        for sg_data in data.get("subgoals", []):
            goal.add_subgoal(cls.from_dict(sg_data, parent=goal))
        return goal

    def contains(self, names: frozenset[str]) -> bool:
        """True if this goal or any goal below it has one of these names."""
        return self.name in names or any(g.contains(names) for g in self.subgoals)

    def is_finished(self) -> bool:
        return self.status in {GoalStatus.COMPLETED, GoalStatus.FAILED}

    def add_reasoning_step(self, step: str) -> None:
        self.chain_reasoning.append(step)

    def get_full_chain(self) -> list[str]:
        chain = [self.name]
        current = self.parent
        while current:
            chain.insert(0, current.name)
            current = current.parent
        return chain

    def chain_depth(self) -> int:
        return self.depth

    def __repr__(self) -> str:
        return f"Goal(name={self.name}, status={self.status}, priority={self.priority}, children={len(self.subgoals)})"


# the goals that see to a bodily need; no pastime or agreement interrupts them
SURVIVAL_GOALS = frozenset({"get_food", "rest"})


def _load_goal_stack(saved: list[dict[str, Any]]) -> list[Goal]:
    """The stack is a path down the tree under its first entry, not a list of copies."""
    stack = [Goal.from_dict(data) for data in saved[:1]]
    for data in saved[1:]:
        wanted = Goal.from_dict(data).to_dict()
        node = next((s for s in stack[-1].subgoals if s.to_dict() == wanted), None)
        if node is None:
            break  # older saves piled unrelated goals on top
        stack.append(node)
    return stack


@dataclass
class AgentState:
    agent_id: str
    name: str
    home_key: str
    role: str
    position: GridPosition
    energy: float
    hunger: float
    fatigue: float
    fear: float
    curiosity: float
    calm: float
    grief: float = 0.0
    joy: float = 0.0
    despair: float = 0.0
    anger: float = 0.0
    ego_identity: dict[str, str] = field(default_factory=lambda: {"core": "survivor"})
    cognitive_dissonance: float = 0.0
    # Gender & reproductive state
    gender: str = "male"
    offspring_count: int = 0
    # Aggression & corruption state
    combat_skill: float = 0.1
    violence_tendency: float = 0.0
    corruption_tendency: float = 0.0
    combat_wins: int = 0
    combat_losses: int = 0
    detected_corruptions: list[str] = field(default_factory=list)
    # Suicide state
    suicidal_ideation: bool = False
    suicidal_ideation_start_tick: int = -1
    trust: dict[str, float] = field(default_factory=dict)
    familiarity: dict[str, float] = field(default_factory=dict)
    resentment: dict[str, float] = field(default_factory=dict)
    attachment: dict[str, float] = field(default_factory=dict)
    health: float = 1.0
    age: int = 0
    max_age: int = 1000
    is_alive: bool = True
    last_reproduction_tick: int = -100
    inventory: dict[str, int] = field(
        default_factory=lambda: {
            "food": 10,
            "wood": 15,
            "coins": 20,
            "stone": 10,
            "herb": 2,
        }
    )
    artifacts: list[dict[str, Any]] = field(default_factory=list)
    goal_stack: list[Goal] = field(default_factory=list)
    # Level 5: Source Intelligence
    # mental_models: { target_id: { "reliability": { "food": 0.5, "wood": 0.5, "safety": 0.5 }, "expertise": "none", ... } }
    mental_models: dict[str, dict[str, Any]] = field(default_factory=dict)
    strategy: str = "balanced"
    plan_success_rate: float = 1.0
    efficiency_history: list[float] = field(default_factory=list)
    genetic_weights: dict[str, float] = field(
        default_factory=lambda: {
            "hunger": CO_AGENT.DEFAULT_HUNGER_WEIGHT,
            "fatigue": CO_AGENT.DEFAULT_FATIGUE_WEIGHT,
            "fear": CO_AGENT.DEFAULT_FEAR_WEIGHT,
            "curiosity": CO_AGENT.DEFAULT_CURIOSITY_WEIGHT,
            "social": CO_AGENT.DEFAULT_SOCIAL_WEIGHT,
            "altruism": CO_AGENT.DEFAULT_ALTRUISM_WEIGHT,
            "calm": CO_AGENT.DEFAULT_CALM_WEIGHT,
        }
    )
    lexicon: dict[str, dict[str, str]] = field(
        default_factory=lambda: {"tok-home": {"s": "home", "p": "is", "o": "safe"}}
    )
    goal: str = "stabilize"
    last_action: str = "spawned"
    ambition: str = (
        "survive"  # options: wealth, power, knowledge, survive, raise_family
    )
    ambition_progress: float = 0.0
    planning_depth: int = field(default=0)
    planning_chain: list[str] = field(default_factory=list)
    experiences: list[dict] = field(default_factory=list)
    working_memory: list[dict] = field(default_factory=list)
    attention_focus: list[str] = field(default_factory=list)
    inner_monologue: list[str] = field(default_factory=list)
    # Phase 1: Benchmarking baseline controller
    controller_type: str = "cognitive"
    # Phase 2: Action invention
    discovered_macros: list[dict[str, Any]] = field(default_factory=list)
    recent_primitive_actions: list[str] = field(default_factory=list)
    # Phase 20: Metacognition
    metacognitive_monitor: Any | None = None
    # Phase 29: Norm enforcement
    norm_violations: list[str] = field(default_factory=list)
    internalized_norms: set[str] = field(default_factory=set)
    # Phase 31: Intrinsic goal progress feedback
    completed_intrinsic_goals: list[str] = field(default_factory=list)
    # Fix 1: Goal lifetime tracking for churn reduction
    goal_lifetime_ticks: int = 0
    current_goal_name: str = ""
    recurring_dreams: list[str] = field(default_factory=list)
    last_dream_insight: str | None = None
    # Phase 52a: Emergent Grammar
    emergent_grammar: Any | None = None
    # Phase 53b: Inter-Village Trade
    source_village_id: str | None = None
    is_caravan: bool = False
    caravan_target_village_id: str | None = None
    caravan_inventory_delta: dict[str, int] = field(default_factory=dict)

    def apply_passive_drift(self, is_night: bool, tick: int = 0) -> None:
        if not self.is_alive:
            return

        self.age += 1
        self.hunger = _clamp(self.hunger + CO_AGENT.HUNGER_GROWTH_RATE)
        self.fatigue = _clamp(
            self.fatigue
            + (
                CO_AGENT.FATIGUE_GROWTH_NIGHT
                if is_night
                else CO_AGENT.FATIGUE_GROWTH_DAY
            )
        )
        self.energy = _clamp(
            self.energy
            - CO_AGENT.ENERGY_DECAY_BASE
            - (CO_AGENT.ENERGY_DECAY_HUNGER_PENALTY if self.hunger > 0.75 else 0.0)
        )

        # Health decay from extreme needs
        if self.hunger > 0.95 or self.fatigue > 0.95:
            self.health = _clamp(self.health - CO_AGENT.HEALTH_DECAY_EXTREME_NEEDS)

        # Aging impact
        if self.age > self.max_age:
            self.health = _clamp(self.health - CO_AGENT.HEALTH_DECAY_OLD_AGE * 2.0)
        elif self.age > (self.max_age * 0.8):
            self.health = _clamp(self.health - CO_AGENT.HEALTH_DECAY_SENIOR * 1.5)

        # Level 9 Succession: Elder abdication
        if self.role == "elder":
            if self.age > (self.max_age * 0.9) or (
                self.energy < 0.1 and self.health < 0.5
            ):
                self.role = "balanced"
                self.inner_monologue.append(
                    "I am too old and weary to lead. It is time for others."
                )

        if self.health <= 0:
            self.is_alive = False
            self.goal = "dead"
            if self.hunger > 0.95:
                self.experiences.append(
                    {
                        "type": "starvation",
                        "tick": tick,
                    }
                )

        if self.hunger > 0.70 or self.fatigue > 0.75:
            self.calm = _clamp(self.calm - 0.04)
        if self.fear > 0.70:
            self.calm = _clamp(self.calm - 0.02)

    def can_reproduce(self, current_tick: int) -> bool:
        is_adult = self.age > 25
        has_energy = self.energy > 0.15
        not_too_soon = (
            current_tick - self.last_reproduction_tick
        ) > CO_AGENT.REPRODUCTION_COOLDOWN
        return is_adult and has_energy and not_too_soon

    def update_needs(
        self,
        hunger_delta: float = 0.0,
        fatigue_delta: float = 0.0,
        energy_delta: float = 0.0,
    ) -> None:
        self.hunger = _clamp(self.hunger + hunger_delta)
        self.fatigue = _clamp(self.fatigue + fatigue_delta)
        self.energy = _clamp(self.energy + energy_delta)

    def update_emotions(
        self,
        fear_delta: float = 0.0,
        curiosity_delta: float = 0.0,
        calm_delta: float = 0.0,
        grief_delta: float = 0.0,
        joy_delta: float = 0.0,
        despair_delta: float = 0.0,
        anger_delta: float = 0.0,
        social_delta: float = 0.0,
    ) -> None:
        self.fear = _clamp(self.fear + fear_delta)
        self.curiosity = _clamp(self.curiosity + curiosity_delta)
        self.calm = _clamp(self.calm + calm_delta + social_delta * 0.5)
        self.grief = _clamp(self.grief + grief_delta)
        self.joy = _clamp(self.joy + joy_delta + social_delta * 0.5)
        self.despair = _clamp(self.despair + despair_delta)
        self.anger = _clamp(self.anger + anger_delta)

    def trust_of(self, target_id: str) -> float:
        return self.trust.get(target_id, 0.5)

    def update_trust(self, target_id: str, delta: float) -> float:
        new_value = _clamp(self.trust.get(target_id, 0.5) + delta)
        self.trust[target_id] = new_value
        return new_value

    def familiarity_of(self, target_id: str) -> float:
        return self.familiarity.get(target_id, 0.0)

    def update_familiarity(self, target_id: str, delta: float) -> float:
        new_value = _clamp(self.familiarity.get(target_id, 0.0) + delta)
        self.familiarity[target_id] = new_value
        return new_value

    def resentment_of(self, target_id: str) -> float:
        return self.resentment.get(target_id, 0.0)

    def update_resentment(self, target_id: str, delta: float) -> float:
        new_value = _clamp(self.resentment.get(target_id, 0.0) + delta)
        self.resentment[target_id] = new_value
        return new_value

    def attachment_of(self, target_id: str) -> float:
        return self.attachment.get(target_id, 0.0)

    def update_attachment(self, target_id: str, delta: float) -> float:
        new_value = _clamp(self.attachment.get(target_id, 0.0) + delta)
        self.attachment[target_id] = new_value
        return new_value

    def dominant_need(self) -> str:
        scores = {
            "eat": self.hunger,
            "rest": self.fatigue,
            "settle": self.fear,
            "explore": self.curiosity,
        }
        return max(scores, key=scores.get)

    def calculate_subjective_value(self, resource_type: str) -> float:
        """Level 5: Marginal Utility calculation for emergent pricing.

        Now includes role-based preferences for better resource allocation.
        """
        inventory_count = self.inventory.get(resource_type, 0)

        if resource_type == "coins":
            return 1.0

        # Role-based preference multipliers
        role_bonus = 1.0
        if self.role == "farmer" and resource_type == "food":
            role_bonus = 2.0
        elif self.role == "woodcutter" and resource_type == "wood":
            role_bonus = 2.0
        elif self.role == "explorer" and resource_type in ("food", "wood"):
            role_bonus = 1.5
        elif self.role == "guard" and resource_type == "food":
            role_bonus = 1.3

        if resource_type == "food":
            weight = self.genetic_weights.get("hunger", 1.0)
            need = self.hunger
            return role_bonus * (weight * (0.5 + need * 2.5)) / (inventory_count + 1)

        if resource_type == "wood":
            weight = self.genetic_weights.get("fatigue", 1.0)
            need = (self.fatigue * 0.5) + (1.0 - self.energy) * 0.5
            return role_bonus * (weight * (0.3 + need * 1.5)) / (inventory_count + 1)

        if resource_type == "stone":
            weight = self.genetic_weights.get("calm", 1.0)
            need = (1.0 - self.energy) * 0.5
            return role_bonus * (weight * (0.2 + need)) / (inventory_count + 1)

        return 0.1  # Default tiny value for unknown items

    def calculate_manuscript_value(
        self, manuscript: dict[str, Any], known_belief_keys: set[tuple[str, str, str]]
    ) -> float:
        """Calculate the value of a unique piece of knowledge."""
        base_value = 4.0  # Books are prestigious
        beliefs = manuscript.get("beliefs", [])

        # Novelty value: how many beliefs in this book do we NOT know?
        novel_count = 0
        for b in beliefs:
            b_key = (b["s"], b["p"], b["o"])
            if b_key not in known_belief_keys:
                novel_count += 1

        # Adjust weight based on ambition
        knowledge_weight = 2.0 if self.ambition == "knowledge" else 1.0
        curiosity_bonus = 1.0 + self.curiosity

        # Value scales with novelty and curiosity
        value = (base_value + (novel_count * 1.5)) * knowledge_weight * curiosity_bonus

        # If we already know everything in it, value it as a collectible only
        if novel_count == 0:
            value *= 0.2

        return value

    def to_dict(self) -> dict[str, object]:
        return {
            "agent_id": self.agent_id,
            "name": self.name,
            "home_key": self.home_key,
            "role": self.role,
            "position": self.position.to_dict(),
            "energy": self.energy,
            "hunger": self.hunger,
            "fatigue": self.fatigue,
            "fear": self.fear,
            "curiosity": self.curiosity,
            "calm": self.calm,
            "grief": self.grief,
            "joy": self.joy,
            "despair": self.despair,
            "anger": self.anger,
            "ego_identity": dict(self.ego_identity),
            "cognitive_dissonance": self.cognitive_dissonance,
            "gender": self.gender,
            "offspring_count": self.offspring_count,
            "combat_skill": self.combat_skill,
            "violence_tendency": self.violence_tendency,
            "corruption_tendency": self.corruption_tendency,
            "combat_wins": self.combat_wins,
            "combat_losses": self.combat_losses,
            "detected_corruptions": list(self.detected_corruptions),
            "suicidal_ideation": self.suicidal_ideation,
            "suicidal_ideation_start_tick": self.suicidal_ideation_start_tick,
            "trust": dict(self.trust),
            "familiarity": dict(self.familiarity),
            "resentment": dict(self.resentment),
            "attachment": dict(self.attachment),
            "health": self.health,
            "age": self.age,
            "max_age": self.max_age,
            "is_alive": self.is_alive,
            "last_reproduction_tick": self.last_reproduction_tick,
            "inventory": dict(self.inventory),
            "artifacts": [dict(a) for a in self.artifacts],
            "goal_stack": [g.to_dict() for g in self.goal_stack],
            "mental_models": {k: dict(v) for k, v in self.mental_models.items()},
            "strategy": self.strategy,
            "genetic_weights": dict(self.genetic_weights),
            "lexicon": {k: dict(v) for k, v in self.lexicon.items()},
            "plan_success_rate": self.plan_success_rate,
            "efficiency_history": list(self.efficiency_history[-20:]),
            "goal": self.goal,
            "last_action": self.last_action,
            "ambition": self.ambition,
            "ambition_progress": self.ambition_progress,
            "planning_depth": self.planning_depth,
            "planning_chain": list(self.planning_chain),
            "controller_type": self.controller_type,
            "discovered_macros": [dict(m) for m in self.discovered_macros],
            "recent_primitive_actions": list(self.recent_primitive_actions[-20:]),
            "recurring_dreams": list(self.recurring_dreams),
            "last_dream_insight": self.last_dream_insight,
            "experiences": [dict(e) for e in self.experiences],
            "working_memory": [dict(m) for m in self.working_memory]
            if self.working_memory
            else [],
            "attention_focus": list(self.attention_focus),
            "inner_monologue": list(self.inner_monologue),
            "norm_violations": list(self.norm_violations),
            "internalized_norms": list(self.internalized_norms),
            "completed_intrinsic_goals": list(self.completed_intrinsic_goals),
            "goal_lifetime_ticks": self.goal_lifetime_ticks,
            "current_goal_name": self.current_goal_name,
            "source_village_id": self.source_village_id,
            "is_caravan": self.is_caravan,
            "caravan_target_village_id": self.caravan_target_village_id,
            "caravan_inventory_delta": dict(self.caravan_inventory_delta),
        }

    def to_persisted_dict(self) -> dict[str, object]:
        return {
            "agent_id": self.agent_id,
            "name": self.name,
            "home_key": self.home_key,
            "role": self.role,
            "position": self.position.to_dict(),
            "energy": self.energy,
            "hunger": self.hunger,
            "fatigue": self.fatigue,
            "fear": self.fear,
            "curiosity": self.curiosity,
            "calm": self.calm,
            "grief": self.grief,
            "joy": self.joy,
            "despair": self.despair,
            "anger": self.anger,
            "ego_identity": dict(self.ego_identity),
            "cognitive_dissonance": self.cognitive_dissonance,
            "gender": self.gender,
            "offspring_count": self.offspring_count,
            "combat_skill": self.combat_skill,
            "violence_tendency": self.violence_tendency,
            "corruption_tendency": self.corruption_tendency,
            "combat_wins": self.combat_wins,
            "combat_losses": self.combat_losses,
            "detected_corruptions": list(self.detected_corruptions),
            "suicidal_ideation": self.suicidal_ideation,
            "suicidal_ideation_start_tick": self.suicidal_ideation_start_tick,
            "trust": dict(self.trust),
            "familiarity": dict(self.familiarity),
            "resentment": dict(self.resentment),
            "attachment": self.attachment,
            "health": self.health,
            "age": self.age,
            "max_age": self.max_age,
            "is_alive": self.is_alive,
            "last_reproduction_tick": self.last_reproduction_tick,
            "inventory": self.inventory,
            "artifacts": self.artifacts,
            "goal_stack": [goal.to_persisted_dict() for goal in self.goal_stack],
            "mental_models": {k: dict(v) for k, v in self.mental_models.items()},
            "strategy": self.strategy,
            "genetic_weights": dict(self.genetic_weights),
            "lexicon": {k: dict(v) for k, v in self.lexicon.items()},
            "plan_success_rate": self.plan_success_rate,
            "efficiency_history": list(self.efficiency_history[-20:]),
            "goal": self.goal,
            "last_action": self.last_action,
            "ambition": self.ambition,
            "ambition_progress": self.ambition_progress,
            "planning_depth": self.planning_depth,
            "planning_chain": list(self.planning_chain),
            "controller_type": self.controller_type,
            "discovered_macros": [dict(m) for m in self.discovered_macros],
            "recent_primitive_actions": list(self.recent_primitive_actions[-20:]),
            "recurring_dreams": list(self.recurring_dreams),
            "last_dream_insight": self.last_dream_insight,
            "experiences": [dict(e) for e in self.experiences],
            "working_memory": [dict(m) for m in self.working_memory]
            if self.working_memory
            else [],
            "attention_focus": list(self.attention_focus),
            "inner_monologue": list(self.inner_monologue),
            "norm_violations": list(self.norm_violations),
            "internalized_norms": list(self.internalized_norms),
            "completed_intrinsic_goals": list(self.completed_intrinsic_goals),
            "goal_lifetime_ticks": self.goal_lifetime_ticks,
            "current_goal_name": self.current_goal_name,
            "source_village_id": self.source_village_id,
            "is_caravan": self.is_caravan,
            "caravan_target_village_id": self.caravan_target_village_id,
            "caravan_inventory_delta": dict(self.caravan_inventory_delta),
            # Phase 20-22 persistence
            "metacognitive_monitor": (
                self.metacognitive_monitor.state_dict()
                if self.metacognitive_monitor is not None
                else None
            ),
            "narrative_self": (
                self.narrative_self.state_dict()
                if getattr(self, "narrative_self", None) is not None
                else None
            ),
            "current_tick": 0,
            # NOTE: tom_manager contains PyTorch tensors (not JSON serializable)
            # so we do not persist its weights. It is re-initialised on load.
            "experiment_designer": (
                self.experiment_designer.state_dict()
                if getattr(self, "experiment_designer", None) is not None
                else None
            ),
            "meta_reasoner": (
                self.meta_reasoner.state_dict()
                if getattr(self, "meta_reasoner", None) is not None
                else None
            ),
            "emergent_grammar": (
                self.emergent_grammar.state_dict()
                if getattr(self, "emergent_grammar", None) is not None
                else None
            ),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> "AgentState":
        agent = cls(
            agent_id=str(payload["agent_id"]),
            name=str(payload["name"]),
            home_key=str(payload["home_key"]),
            role=str(payload.get("role", "balanced")),
            position=GridPosition.from_dict(payload["position"]),  # type: ignore[arg-type]
            energy=float(payload["energy"]),
            hunger=float(payload["hunger"]),
            fatigue=float(payload["fatigue"]),
            fear=float(payload["fear"]),
            curiosity=float(payload["curiosity"]),
            calm=float(payload["calm"]),
            grief=float(payload.get("grief", 0.0)),
            joy=float(payload.get("joy", 0.0)),
            despair=float(payload.get("despair", 0.0)),
            anger=float(payload.get("anger", 0.0)),
            ego_identity={
                str(k): str(v)
                for k, v in payload.get("ego_identity", {"core": "survivor"}).items()
            },  # type: ignore[union-attr]
            cognitive_dissonance=float(payload.get("cognitive_dissonance", 0.0)),
            gender=str(payload.get("gender", "male")),
            offspring_count=int(payload.get("offspring_count", 0)),
            combat_skill=float(payload.get("combat_skill", 0.1)),
            violence_tendency=float(payload.get("violence_tendency", 0.0)),
            corruption_tendency=float(payload.get("corruption_tendency", 0.0)),
            combat_wins=int(payload.get("combat_wins", 0)),
            combat_losses=int(payload.get("combat_losses", 0)),
            detected_corruptions=list(payload.get("detected_corruptions", [])),  # type: ignore[arg-type]
            suicidal_ideation=bool(payload.get("suicidal_ideation", False)),
            suicidal_ideation_start_tick=int(
                payload.get("suicidal_ideation_start_tick", -1)
            ),
            trust={
                key: float(value) for key, value in payload.get("trust", {}).items()
            },  # type: ignore[union-attr]
            familiarity={
                key: float(value)
                for key, value in payload.get("familiarity", {}).items()
            },  # type: ignore[union-attr]
            resentment={
                key: float(value)
                for key, value in payload.get("resentment", {}).items()
            },  # type: ignore[union-attr]
            attachment={
                key: float(value)
                for key, value in payload.get("attachment", {}).items()
            },  # type: ignore[union-attr]
            health=float(payload.get("health", 1.0)),
            age=int(payload.get("age", 0)),
            max_age=int(payload.get("max_age", 1000)),
            is_alive=bool(payload.get("is_alive", True)),
            last_reproduction_tick=int(payload.get("last_reproduction_tick", -100)),
            inventory=payload.get(
                "inventory",
                {"food": 10, "wood": 15, "coins": 20, "stone": 10, "herb": 2},
            ),  # type: ignore[arg-type]
            artifacts=payload.get("artifacts", []),  # type: ignore[arg-type]
            goal_stack=_load_goal_stack(payload.get("goal_stack", [])),
            mental_models={
                str(k): dict(v) for k, v in payload.get("mental_models", {}).items()
            },  # type: ignore[union-attr]
            strategy=str(payload.get("strategy", "balanced")),
            plan_success_rate=float(payload.get("plan_success_rate", 1.0)),
            efficiency_history=list(payload.get("efficiency_history", [])),  # type: ignore[arg-type]
            genetic_weights={
                str(k): float(v) for k, v in payload.get("genetic_weights", {}).items()
            },  # type: ignore[union-attr]
            lexicon={str(k): dict(v) for k, v in payload.get("lexicon", {}).items()},  # type: ignore[union-attr]
            goal=str(payload.get("goal", "stabilize")),
            last_action=str(payload.get("last_action", "spawned")),
            ambition=str(payload.get("ambition", "survive")),
            ambition_progress=float(payload.get("ambition_progress", 0.0)),
            planning_depth=int(payload.get("planning_depth", 0)),
            planning_chain=list(payload.get("planning_chain", [])),
            controller_type=str(payload.get("controller_type", "cognitive")),
            discovered_macros=list(payload.get("discovered_macros", [])),  # type: ignore[arg-type]
            recent_primitive_actions=list(payload.get("recent_primitive_actions", [])),  # type: ignore[arg-type]
            recurring_dreams=list(payload.get("recurring_dreams", [])),  # type: ignore[arg-type]
            last_dream_insight=(
                str(payload["last_dream_insight"])
                if payload.get("last_dream_insight") is not None
                else None
            ),
            experiences=list(payload.get("experiences", [])),  # type: ignore[arg-type]
            working_memory=list(payload.get("working_memory", [])),  # type: ignore[arg-type]
            attention_focus=list(payload.get("attention_focus", [])),  # type: ignore[arg-type]
            inner_monologue=list(payload.get("inner_monologue", [])),  # type: ignore[arg-type]
            norm_violations=list(payload.get("norm_violations", [])),  # type: ignore[arg-type]
            internalized_norms=set(payload.get("internalized_norms", [])),  # type: ignore[arg-type]
            completed_intrinsic_goals=list(
                payload.get("completed_intrinsic_goals", [])
            ),  # type: ignore[arg-type]
            goal_lifetime_ticks=int(payload.get("goal_lifetime_ticks", 0)),
            current_goal_name=str(payload.get("current_goal_name", "")),
            source_village_id=payload.get("source_village_id"),
            is_caravan=bool(payload.get("is_caravan", False)),
            caravan_target_village_id=payload.get("caravan_target_village_id"),
            caravan_inventory_delta=dict(payload.get("caravan_inventory_delta", {})),
            metacognitive_monitor=None,
        )
        # Phase 20-22: Restore cognitive extensions if present
        from village_sim.cognition.metacognition import (
            RETIRED_CONTROLLERS,
            MetacognitiveMonitor,
        )
        from village_sim.cognition.narrative_identity import NarrativeSelf
        from village_sim.cognition.learned_tom import ToMManager
        from village_sim.cognition.experiment_designer import ExperimentDesigner
        from village_sim.cognition.meta_reasoner import MetaReasoner

        if agent.controller_type in RETIRED_CONTROLLERS:
            agent.controller_type = "cognitive"
        if any(goal.contains(RETIRED_OPERATORS) for goal in agent.goal_stack):
            agent.goal_stack = []  # the planner makes a new plan on the next tick
        if payload.get("metacognitive_monitor"):
            agent.metacognitive_monitor = MetacognitiveMonitor()
            agent.metacognitive_monitor.load_state_dict(
                payload["metacognitive_monitor"]
            )
        if payload.get("narrative_self"):
            agent.narrative_self = NarrativeSelf()
            agent.narrative_self.load_state_dict(payload["narrative_self"])
        # tom_manager is re-initialised fresh (weights are not JSON serializable)
        agent.tom_manager = ToMManager(agent.agent_id)
        if payload.get("experiment_designer"):
            agent.experiment_designer = ExperimentDesigner()
            agent.experiment_designer.load_state_dict(payload["experiment_designer"])
        if payload.get("meta_reasoner"):
            agent.meta_reasoner = MetaReasoner()
            agent.meta_reasoner.load_state_dict(payload["meta_reasoner"])

        from village_sim.cognition.grammar import EmergentGrammar
        from village_sim.rng import stable_seed
        import random

        if payload.get("emergent_grammar"):
            agent.emergent_grammar = EmergentGrammar(
                random.Random(stable_seed(agent.agent_id))
            )
            agent.emergent_grammar.load_state_dict(payload["emergent_grammar"])

        return agent

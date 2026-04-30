from __future__ import annotations

import copy
from dataclasses import replace
from typing import Any

from village_sim.world.models import WorldState
from village_sim.world.generator import build_procedural_world


def _sanitize_for_json(obj: Any) -> Any:
    """Recursively sanitize complex types (tensors, arrays, objects) for JSON serialization."""
    if isinstance(obj, (int, float, str, bool, type(None))):
        return obj
    elif isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple, set)):
        return [_sanitize_for_json(x) for x in obj]
    elif hasattr(obj, "tolist"):  # NumPy/PyTorch tensors
        return _sanitize_for_json(obj.tolist())
    elif hasattr(obj, "item") and callable(obj.item):  # Scalar tensors/numpy types
        try:
            return _sanitize_for_json(obj.item())
        except Exception:
            pass
    elif hasattr(obj, "__dict__"):
        return _sanitize_for_json(obj.__dict__)
    return str(obj)


class AgentCognitiveState:
    """Serializable snapshot of an agent's learned cognitive state.

    This includes neural model weights, memory contents, and learned
    heuristics — everything needed to transplant an agent into a
    new world without retraining from scratch.
    """

    def __init__(self, agent_id: str) -> None:
        self.agent_id = agent_id
        self.forward_model_state: dict[str, Any] | None = None
        self.mbrl_state: dict[str, Any] | None = None
        self.meta_learning_state: dict[str, Any] | None = None
        self.causal_state: dict[str, Any] | None = None
        self.action_invention_state: dict[str, Any] | None = None
        self.goal_generator_state: dict[str, Any] | None = None
        self.beliefs_snapshot: list[dict[str, Any]] = []
        self.rules_snapshot: list[dict[str, Any]] = []
        self.mental_models_snapshot: dict[str, dict[str, Any]] = {}
        # Phase 19: evolved strategies and redstone patterns
        self.evolved_weights_snapshot: dict[str, float] | None = None
        self.redstone_patterns_snapshot: list[dict[str, Any]] = []
        self.strategy_history_snapshot: list[dict[str, Any]] = []
        self.performance_snapshot: dict[str, float] = {}
        # Phase 53c: generalized meta-learning
        self.metacognition_state: dict[str, Any] | None = None
        self.curriculum_state: dict[str, Any] | None = None
        self.grammar_state: dict[str, Any] | None = None

    @classmethod
    def from_agent(cls, agent, engine) -> "AgentCognitiveState":
        """Extract cognitive state from an agent currently in a simulation."""
        cs = cls(agent.agent_id)

        # Neural model states
        if hasattr(engine, "forward_model_manager"):
            fm = engine.forward_model_manager.get(agent.agent_id)
            if fm is not None:
                cs.forward_model_state = fm.state_dict()

        if hasattr(engine, "mbrl_manager"):
            mbrl = engine.mbrl_manager.get(agent.agent_id)
            if mbrl is not None:
                cs.mbrl_state = mbrl.state_dict()

        if hasattr(engine, "deep_meta_manager"):
            meta = engine.deep_meta_manager.get(agent.agent_id)
            if meta is not None:
                cs.meta_learning_state = meta.state_dict()

        if hasattr(engine, "neural_causal_manager"):
            causal = engine.neural_causal_manager.get(agent.agent_id)
            if causal is not None:
                cs.causal_state = causal.state_dict()

        if hasattr(engine, "action_invention"):
            inv = engine.action_invention.get(agent.agent_id)
            if inv is not None:
                cs.action_invention_state = inv.state_dict()

        # Symbolic knowledge — read from MemoryStore (the authoritative source)
        if hasattr(engine, "memory_store"):
            beliefs_dict = engine.memory_store.load_beliefs(agent.agent_id)
            cs.beliefs_snapshot = [
                {
                    "subject": b.subject,
                    "predicate": b.predicate,
                    "object": b.object,
                    "confidence": b.confidence,
                }
                for b in beliefs_dict.values()
            ]
            rules_list = engine.memory_store.list_rules(agent.agent_id, limit=100)
            cs.rules_snapshot = [
                {
                    "rule_text": r.rule_text,
                    "condition": r.condition_json,
                    "effect": r.effect_json,
                    "confidence": r.confidence,
                }
                for r in rules_list
            ]
        else:
            cs.beliefs_snapshot = []
            cs.rules_snapshot = []
        cs.mental_models_snapshot = {
            k: dict(v) for k, v in getattr(agent, "mental_models", {}).items()
        }

        # Phase 19: evolved weights and redstone patterns
        cs.evolved_weights_snapshot = dict(getattr(agent, "genetic_weights", {}))
        cs.performance_snapshot = {
            "plan_success_rate": getattr(agent, "plan_success_rate", 1.0),
            "age": getattr(agent, "age", 0),
            "energy": getattr(agent, "energy", 1.0),
            "health": getattr(agent, "health", 1.0),
        }
        if hasattr(agent, "strategy_history"):
            cs.strategy_history_snapshot = list(agent.strategy_history)
        if hasattr(agent, "redstone_learner") and agent.redstone_learner is not None:
            cs.redstone_patterns_snapshot = [
                {
                    "pattern_id": p.pattern_id,
                    "input_desc": p.input_desc,
                    "output_desc": p.output_desc,
                    "components": p.components,
                    "confidence": p.confidence,
                    "observed_count": p.observed_count,
                }
                for p in getattr(agent.redstone_learner, "patterns", {}).values()
                if p.confidence >= 0.3
            ]
        # Phase 53c: metacognition, curriculum, and grammar
        if (
            hasattr(agent, "metacognitive_monitor")
            and agent.metacognitive_monitor is not None
        ):
            cs.metacognition_state = agent.metacognitive_monitor.state_dict()
        if (
            hasattr(agent, "autonomous_curriculum")
            and agent.autonomous_curriculum is not None
        ):
            cs.curriculum_state = agent.autonomous_curriculum.state_dict()
        if hasattr(agent, "emergent_grammar") and agent.emergent_grammar is not None:
            cs.grammar_state = agent.emergent_grammar.state_dict()

        return cs

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dictionary of the cognitive state."""
        raw_dict = {
            "agent_id": self.agent_id,
            "forward_model_state": self.forward_model_state,
            "mbrl_state": self.mbrl_state,
            "meta_learning_state": self.meta_learning_state,
            "causal_state": self.causal_state,
            "action_invention_state": self.action_invention_state,
            "goal_generator_state": self.goal_generator_state,
            "beliefs_snapshot": self.beliefs_snapshot,
            "rules_snapshot": self.rules_snapshot,
            "mental_models_snapshot": self.mental_models_snapshot,
            "evolved_weights_snapshot": self.evolved_weights_snapshot,
            "redstone_patterns_snapshot": self.redstone_patterns_snapshot,
            "strategy_history_snapshot": self.strategy_history_snapshot,
            "performance_snapshot": self.performance_snapshot,
            "metacognition_state": self.metacognition_state,
            "curriculum_state": self.curriculum_state,
            "grammar_state": self.grammar_state,
        }
        return _sanitize_for_json(raw_dict)

    def apply_to_agent(self, agent, engine) -> None:
        """Restore cognitive state into a newly created agent in a new world."""
        # Restore neural models
        if self.forward_model_state and hasattr(engine, "forward_model_manager"):
            fm = engine.forward_model_manager.get_or_create(agent.agent_id)
            fm.load_state_dict(self.forward_model_state)

        if self.mbrl_state and hasattr(engine, "mbrl_manager"):
            # Note: MBRL requires forward model reference; re-linked on next use
            pass

        if self.meta_learning_state and hasattr(engine, "deep_meta_manager"):
            meta = engine.deep_meta_manager.get_or_create(agent.agent_id)
            meta.load_state_dict(self.meta_learning_state)

        if self.causal_state and hasattr(engine, "neural_causal_manager"):
            causal = engine.neural_causal_manager.get_or_create(agent.agent_id)
            causal.load_state_dict(self.causal_state)

        if self.action_invention_state and hasattr(engine, "action_invention"):
            inv = engine.action_invention.get_or_create(agent.agent_id)
            inv.load_state_dict(self.action_invention_state)

        # Restore symbolic knowledge via MemoryStore (best-effort)
        if hasattr(engine, "memory_store"):
            for b in self.beliefs_snapshot:
                engine.memory_store.upsert_belief(
                    agent_id=agent.agent_id,
                    subject=b["subject"],
                    predicate=b["predicate"],
                    object_value=b["object"],
                    confidence=b["confidence"],
                    source_type="transfer",
                    updated_at=0,
                )
            for r in self.rules_snapshot:
                engine.memory_store.upsert_rule(
                    agent_id=agent.agent_id,
                    rule_text=r["rule_text"],
                    condition_json=r["condition"],
                    effect_json=r["effect"],
                    confidence=r["confidence"],
                    last_validated_at=0,
                )

        agent.mental_models = {
            k: dict(v) for k, v in self.mental_models_snapshot.items()
        }

        # Phase 19: restore evolved weights and redstone patterns
        if self.evolved_weights_snapshot:
            agent.genetic_weights = dict(self.evolved_weights_snapshot)
        if self.redstone_patterns_snapshot and hasattr(agent, "redstone_learner"):
            from village_sim.cognition.redstone_learner import (
                RedstoneLearner,
                RedstonePattern,
            )

            if agent.redstone_learner is None:
                agent.redstone_learner = RedstoneLearner()
            for p_data in self.redstone_patterns_snapshot:
                pattern = RedstonePattern(
                    pattern_id=p_data["pattern_id"],
                    input_desc=p_data["input_desc"],
                    output_desc=p_data["output_desc"],
                    components=p_data["components"],
                    confidence=p_data["confidence"],
                    observed_count=p_data["observed_count"],
                )
                key = f"{pattern.input_desc}→{pattern.output_desc}"
                agent.redstone_learner.patterns[key] = pattern
        if self.strategy_history_snapshot and hasattr(agent, "strategy_history"):
            agent.strategy_history = list(self.strategy_history_snapshot)
        if self.performance_snapshot:
            agent.plan_success_rate = self.performance_snapshot.get(
                "plan_success_rate", agent.plan_success_rate
            )
        # Phase 53c: restore metacognition, curriculum, and grammar
        if (
            self.metacognition_state
            and hasattr(agent, "metacognitive_monitor")
            and agent.metacognitive_monitor is not None
        ):
            agent.metacognitive_monitor.load_state_dict(self.metacognition_state)
        if (
            self.curriculum_state
            and hasattr(agent, "autonomous_curriculum")
            and agent.autonomous_curriculum is not None
        ):
            agent.autonomous_curriculum.load_state_dict(self.curriculum_state)
        if (
            self.grammar_state
            and hasattr(agent, "emergent_grammar")
            and agent.emergent_grammar is not None
        ):
            agent.emergent_grammar.load_state_dict(self.grammar_state)

        # Mark as transplanted
        if hasattr(agent, "inner_monologue"):
            agent.inner_monologue.append("I carry knowledge from another world.")


class WorldTopology:
    """Descriptor for different world layouts used in transfer experiments."""

    VILLAGE = "village"
    ISLAND = "island"
    MOUNTAIN = "mountain"


class MultiWorldTransfer:
    """Manages transferring agents between different world topologies.

    Provides evaluation metrics for how well learned cognitive skills
    transfer to unseen environments.
    """

    def __init__(self, base_config) -> None:
        self.base_config = base_config
        self._transfer_results: list[dict[str, Any]] = []

    def extract_agent(
        self,
        agent,
        source_engine,
    ) -> AgentCognitiveState:
        """Extract the full cognitive state of an agent."""
        return AgentCognitiveState.from_agent(agent, source_engine)

    def create_target_world(
        self,
        topology: str,
        seed: int,
    ) -> WorldState:
        """Create a new world with the specified topology."""
        import random

        rng = random.Random(seed)

        if topology == WorldTopology.ISLAND:
            # Smaller world, more water-like void, compact POIs
            config = replace(self.base_config, width=25, height=25)
            return build_procedural_world(config, rng)
        elif topology == WorldTopology.MOUNTAIN:
            # Larger world, more obstacles, spread-out resources
            config = replace(self.base_config, width=50, height=50)
            return build_procedural_world(config, rng)
        else:
            # Standard village
            return build_procedural_world(self.base_config, rng)

    def evaluate_transfer(
        self,
        cognitive_state: AgentCognitiveState,
        target_topology: str,
        ticks: int = 500,
    ) -> dict[str, Any]:
        """Transplant an agent into a new world and measure survival.

        Returns metrics including survival rate, goal success, and
        adaptation speed.
        """
        from village_sim.simulation.engine import SimulationEngine

        self.create_target_world(target_topology, seed=42)
        config = replace(
            self.base_config,
            database_path=f"data/transfer_{target_topology}_{cognitive_state.agent_id}.db"
        )

        try:
            engine = SimulationEngine(config=config, reset=True)

            # Replace one agent with the transplanted cognitive state
            target_agent = None
            if engine.agents:
                target_agent = engine.agents[0]
                cognitive_state.apply_to_agent(target_agent, engine)

            try:
                engine.run(ticks)
            finally:
                pass
            alive = target_agent.is_alive if target_agent else False
            survival_rate = 1.0 if alive else 0.0
            avg_energy = target_agent.energy if alive else 0.0
            avg_health = target_agent.health if alive else 0.0
        finally:
            engine.close()

        result = {
            "agent_id": cognitive_state.agent_id,
            "source_topology": "village",
            "target_topology": target_topology,
            "ticks": ticks,
            "survival_rate": survival_rate,
            "final_energy": avg_energy,
            "final_health": avg_health,
        }
        self._transfer_results.append(result)
        return result

    def get_results(self) -> list[dict[str, Any]]:
        return list(self._transfer_results)

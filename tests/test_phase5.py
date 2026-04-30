from __future__ import annotations


from village_sim.cognition.goal_generation import (
    GoalGeneratorManager,
    IntrinsicGoal,
    OpenEndedGoalGenerator,
)
from village_sim.cognition.self_modification import SelfModifier
from village_sim.cognition.transfer import AgentCognitiveState


# ---------------------------------------------------------------------------
# Open-Ended Goal Generation
# ---------------------------------------------------------------------------


class MockAgentGoal:
    def __init__(self):
        self.agent_id = "a1"
        self.hunger = 0.5
        self.fatigue = 0.3
        self.energy = 0.7
        self.health = 1.0
        self.attachment = {"a2": 0.6}
        self.discovered_macros = []
        self.plan_success_rate = 0.6
        self.efficiency_history = [0.5] * 20
        self.beliefs = {}
        self.mental_models = {}


class MockEvent:
    def __init__(self, event_type):
        self.event_type = event_type


class MockSensoryField:
    def flatten(self):
        return [0.1] * 100


class TestOpenEndedGoalGenerator:
    def test_no_goals_when_boring(self):
        gen = OpenEndedGoalGenerator("a1")
        agent = MockAgentGoal()
        agent.attachment = {}  # no social motivation
        agent.discovered_macros = []  # no competence motivation

        class EmptyNet:
            def get_reputation(self, aid):
                return 0.0

            def get_community(self, aid):
                return None

            def detect_communities(self):
                return {}

        goals = gen.generate_goals(
            agent,
            tick=10,
            recent_events=[],
            sensory_field=None,
            social_network=EmptyNet(),
        )
        assert len(goals) == 0

    def test_information_gain_goal(self):
        gen = OpenEndedGoalGenerator("a1")
        agent = MockAgentGoal()
        events = [MockEvent(f"event_{i}") for i in range(10)]
        sensory = MockSensoryField()
        goals = gen.generate_goals(
            agent,
            tick=10,
            recent_events=events,
            sensory_field=sensory,
            social_network=None,
        )
        info_goals = [g for g in goals if g.motivation_type == "information_gain"]
        assert len(info_goals) > 0

    def test_competence_goal(self):
        gen = OpenEndedGoalGenerator("a1")
        agent = MockAgentGoal()
        agent.discovered_macros = [{"name": "macro1"}, {"name": "macro2"}]
        goals = gen.generate_goals(
            agent, tick=10, recent_events=[], sensory_field=None, social_network=None
        )
        comp_goals = [g for g in goals if g.motivation_type == "competence"]
        assert len(comp_goals) > 0

    def test_social_goal(self):
        gen = OpenEndedGoalGenerator("a1")
        agent = MockAgentGoal()
        agent.attachment = {"a2": 0.8, "a3": 0.7}

        class FakeNet:
            def get_reputation(self, aid):
                return 0.3

            def get_community(self, aid):
                return 0

            def detect_communities(self):
                return {"a1": 0, "a2": 0, "a3": 1}

        goals = gen.generate_goals(
            agent,
            tick=10,
            recent_events=[],
            sensory_field=None,
            social_network=FakeNet(),
        )
        social_goals = [g for g in goals if g.motivation_type == "social"]
        assert len(social_goals) > 0

    def test_goal_timeout_clears_old(self):
        gen = OpenEndedGoalGenerator("a1")
        gen.active_goals = [
            IntrinsicGoal(name="old", motivation_type="test", created_at=0)
        ]
        agent = MockAgentGoal()
        gen.generate_goals(
            agent, tick=300, recent_events=[], sensory_field=None, social_network=None
        )
        assert all(g.name != "old" for g in gen.active_goals)

    def test_select_action_from_goal(self):
        gen = OpenEndedGoalGenerator("a1")
        gen.active_goals = [
            IntrinsicGoal(
                name="g1", motivation_type="test", priority=0.8, target="investigate"
            )
        ]
        action = gen.select_action_from_goal(MockAgentGoal())
        assert action == "investigate"

    def test_state_dict_roundtrip(self):
        gen = OpenEndedGoalGenerator("a1")
        gen.active_goals = [IntrinsicGoal(name="g1", motivation_type="test")]
        state = gen.state_dict()
        gen2 = OpenEndedGoalGenerator("a1")
        gen2.load_state_dict(state)
        assert len(gen2.active_goals) == 1


class TestGoalGeneratorManager:
    def test_lifecycle(self):
        mgr = GoalGeneratorManager()
        g1 = mgr.get_or_create("a1")
        g2 = mgr.get_or_create("a1")
        assert g1 is g2


# ---------------------------------------------------------------------------
# Self-Modification
# ---------------------------------------------------------------------------


class MockAgentMod:
    def __init__(self):
        self.agent_id = "a1"
        self.age = 150
        self.hunger = 0.5
        self.fatigue = 0.3
        self.energy = 0.7
        self.health = 1.0
        self.genetic_weights = {
            "hunger": 1.0,
            "fatigue": 1.0,
            "fear": 1.0,
            "curiosity": 1.0,
            "social": 1.0,
            "altruism": 1.0,
            "calm": 1.0,
        }
        self.plan_success_rate = 0.3
        self.efficiency_history = [0.3] * 20
        self.experiences = [
            {"action": "gather", "outcome": "failure"} for _ in range(10)
        ]
        self.is_alive = True


class TestSelfModifier:
    def test_adjust_cognitive_weights_low_success(self):
        agent = MockAgentMod()
        adj = SelfModifier.adjust_cognitive_weights(agent)
        assert adj is not None
        assert agent.genetic_weights["curiosity"] > 1.0
        assert agent.genetic_weights["fear"] < 1.0

    def test_propose_rule_change_eligible(self):
        agent = MockAgentMod()
        prop = SelfModifier.propose_rule_change(agent, world_tick=100)
        assert prop is not None
        assert prop["type"] == "proposed_rule"
        # Phase 34: action may be the failing action or an alternative
        assert prop["action"] in {"gather", "craft"}

    def test_propose_rule_change_too_young(self):
        agent = MockAgentMod()
        agent.age = 10
        prop = SelfModifier.propose_rule_change(agent, world_tick=100)
        assert prop is None

    def test_vote_on_proposals(self):
        agent = MockAgentMod()
        agent.experiences = [
            {"action": "gather", "outcome": "failure"} for _ in range(5)
        ]
        proposals = [
            {"action": "gather", "proposal": "restrict_gather"},
        ]
        passed = SelfModifier.vote_on_proposals(proposals, [agent])
        assert len(passed) == 1
        assert passed[0]["status"] == "passed"


# ---------------------------------------------------------------------------
# Transfer
# ---------------------------------------------------------------------------


class _MockBeliefRecord:
    def __init__(self, subject, predicate, obj, confidence):
        self.subject = subject
        self.predicate = predicate
        self.object = obj
        self.confidence = confidence


class _MockMemoryStore:
    """Minimal mock of MemoryStore for transfer tests."""

    def __init__(self):
        self._beliefs: dict[str, dict] = {}
        self._rules: dict[str, list] = {}

    def load_beliefs(self, agent_id):
        return self._beliefs.get(agent_id, {})

    def list_rules(self, agent_id, limit=100):
        return self._rules.get(agent_id, [])[:limit]

    def upsert_belief(self, *, agent_id, subject, predicate, object_value,
                      confidence, source_type, updated_at, **kwargs):
        key = (subject, predicate, object_value)
        self._beliefs.setdefault(agent_id, {})[key] = _MockBeliefRecord(
            subject, predicate, object_value, confidence
        )

    def upsert_rule(self, *, agent_id, rule_text, condition_json, effect_json,
                    confidence, last_validated_at, **kwargs):
        self._rules.setdefault(agent_id, []).append(rule_text)


class _MockManager:
    def __init__(self):
        self.requested_id = None

    def get(self, aid):
        return None

    def get_or_create(self, aid):
        self.requested_id = aid
        return type("MockModel", (), {"state_dict": lambda self: {}, "load_state_dict": lambda self, s: None})()


class MockEngineTransfer:
    def __init__(self):
        self.memory_store = _MockMemoryStore()
        self.forward_model_manager = _MockManager()
        self.mbrl_manager = _MockManager()
        self.deep_meta_manager = _MockManager()
        self.neural_causal_manager = _MockManager()
        self.action_invention = _MockManager()


class MockAgentTransfer:
    def __init__(self):
        self.agent_id = "a1"
        self.mental_models = {"a2": {"trust": 0.5}}


class TestAgentCognitiveState:
    def test_from_agent(self):
        agent = MockAgentTransfer()
        engine = MockEngineTransfer()
        # Seed a belief in memory_store so from_agent can pick it up
        engine.memory_store._beliefs["a1"] = {
            ("forest", "is", "dangerous"): _MockBeliefRecord(
                "forest", "is", "dangerous", 0.8
            )
        }
        cs = AgentCognitiveState.from_agent(agent, engine)
        assert cs.agent_id == "a1"
        assert len(cs.beliefs_snapshot) == 1

    def test_apply_to_agent(self):
        agent = MockAgentTransfer()
        agent.mental_models = {}
        engine = MockEngineTransfer()
        cs = AgentCognitiveState("a1")
        cs.beliefs_snapshot = [
            {
                "subject": "field",
                "predicate": "has",
                "object": "abundance",
                "confidence": 0.7,
            }
        ]
        cs.mental_models_snapshot = {"a3": {"trust": 0.9}}
        cs.apply_to_agent(agent, engine)
        assert len(engine.memory_store._beliefs.get("a1", {})) == 1
        assert "a3" in agent.mental_models
    def test_apply_to_agent_transplantation(self):
        # Target agent has a DIFFERENT id from source
        target_agent = MockAgentTransfer()
        target_agent.agent_id = "target_a2"
        target_agent.mental_models = {}
        engine = MockEngineTransfer()
        
        # Source cognitive state
        cs = AgentCognitiveState("source_a1")
        cs.forward_model_state = {"weights": [1, 2, 3]}
        cs.meta_learning_state = {"meta": [4]}
        cs.causal_state = {"causal": [5]}
        cs.action_invention_state = {"action": [6]}
        
        cs.apply_to_agent(target_agent, engine)
        
        # Verify neural managers were queried with target_agent.agent_id
        assert engine.forward_model_manager.requested_id == "target_a2"
        assert engine.deep_meta_manager.requested_id == "target_a2"
        assert engine.neural_causal_manager.requested_id == "target_a2"
        assert engine.action_invention.requested_id == "target_a2"

    def test_json_sanitization(self):
        import json
        class MockTensor:
            def tolist(self):
                return [1.0, 2.0]
                
        class MockScalarTensor:
            def item(self):
                return 42
        
        cs = AgentCognitiveState("a1")
        cs.forward_model_state = {"layer1": MockTensor()}
        cs.performance_snapshot = {"score": MockScalarTensor()}
        
        d = cs.to_dict()
        # Should not raise TypeError during json.dumps
        s = json.dumps(d)
        
        parsed = json.loads(s)
        assert parsed["forward_model_state"]["layer1"] == [1.0, 2.0]
        assert parsed["performance_snapshot"]["score"] == 42

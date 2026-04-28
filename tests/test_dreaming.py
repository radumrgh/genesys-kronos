import pytest
import random
from pathlib import Path
from village_sim.config import SimulationConfig
from village_sim.simulation.engine import SimulationEngine
from village_sim.agents.models import AgentState
from village_sim.cognition.dreaming import DreamEngine
from village_sim.simulation.pipeline import ReflectionPhase

def test_dream_engine_emotional_consolidation():
    config = SimulationConfig(database_path=Path(":memory:"), starting_agents=1)
    engine = SimulationEngine(config, reset=True)
    
    agent = engine.agents[0]
    # Induce high fear and despair
    agent.fear = 0.8
    agent.despair = 0.8
    agent.calm = 0.2
    agent.last_action = "rest"
    
    # Add some dummy experience
    agent.experiences.append({"type": "action", "action_type": "explore", "tick": 1})
    

    
    # Mock recent events
    engine.memory_store.recent_events_for_agent = lambda a, limit=30: [{"dummy": True}]
    
    # Trigger dreaming directly
    engine.dream_engine.process_dreams(agent, engine)
    
    # Check emotional consolidation
    assert agent.fear < 0.8
    assert agent.despair < 0.8
    assert agent.calm > 0.2
    
    assert "I dreamt of my fears and woke up feeling slightly more at peace." in agent.inner_monologue
    assert agent.last_dream_insight is not None

def test_dream_engine_nfm_counterfactual():
    config = SimulationConfig(database_path=Path(":memory:"), starting_agents=1)
    engine = SimulationEngine(config, reset=True)
    
    agent = engine.agents[0]
    agent.last_action = "rest"
    
    # Add some dummy experience
    agent.experiences.append({"type": "action", "action_type": "attack", "tick": 1})
    

    
    # Mock recent events
    engine.memory_store.recent_events_for_agent = lambda a, limit=30: [{"dummy": True}]
    
    # Mock NFM
    class MockNFM:
        is_warm = True
        def predict(self, state, action, loc):
            # If the alternative is not 'attack', it's much better
            return {
                "delta_energy": 0.5,
                "delta_health": 0.5,
                "delta_calm": 0.5,
                "delta_hunger": 0.0,
                "delta_fatigue": 0.0,
                "delta_fear": 0.0
            }
            
    engine.forward_model_manager.get_or_create(agent.agent_id)
    engine.forward_model_manager._models[agent.agent_id].model = MockNFM()
    # Monkey-patch get() to return our mock wrapper
    def mock_get(aid):
        class MockWrapper:
            is_warm = True
            def predict(self, state, action, loc):
                return {
                    "delta_energy": 0.5,
                    "delta_health": 0.5,
                    "delta_calm": 0.5,
                    "delta_hunger": 0.0,
                    "delta_fatigue": 0.0,
                    "delta_fear": 0.0
                }
        return MockWrapper()
    
    engine.forward_model_manager.get = mock_get
    
    # Process dreams
    insight = engine.dream_engine.process_dreams(agent, engine)
    
    assert insight is not None
    assert "I dreamt that instead of attack" in insight
    
    # Check that recurring dream was saved
    assert len(agent.recurring_dreams) > 0
    assert "I dreamt that instead of attack" in agent.recurring_dreams[-1]

def test_tier2_dream_sharing():
    from village_sim.simulation.action_handler import ActionHandler
    config = SimulationConfig(database_path=Path(":memory:"), starting_agents=2)
    engine = SimulationEngine(config, reset=True)
    a1, a2 = engine.agents[0], engine.agents[1]
    
    a1.last_dream_insight = "I dreamt of a great feast."
    a1.trust[a2.agent_id] = 1.0 # high trust to ensure sharing
    
    handler = engine.action_handler
    # Call _exchange_rumors directly
    shared = handler._exchange_rumors(a1, a2)
    
    assert any("shared a dream" in s for s in shared)
    assert any("I heard" in msg and "dreamt: I dreamt of a great feast" in msg for msg in a2.inner_monologue)

def test_tier3_collective_unconscious():
    config = SimulationConfig(database_path=Path(":memory:"), starting_agents=3)
    engine = SimulationEngine(config, reset=True)
    
    # 3 agents -> alive_count = 3 -> threshold = max(3, 3*0.3) = 3
    engine.dream_engine.recurring_themes["regret_idle_try_eat"] = 3
    
    lines = engine.dream_engine.process_collective_unconscious(engine)
    
    # Should trigger myth born
    assert any("myth_born" in l and "regret_idle_try_eat" in l for l in lines)
    # recurring theme should be cleared
    assert "regret_idle_try_eat" not in engine.dream_engine.recurring_themes
    # Check that all living agents got a calm/curiosity boost and a monologue
    for agent in engine.agents:
        assert any("collective dream of regret_idle_try_eat" in msg for msg in agent.inner_monologue)

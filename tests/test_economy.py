import pytest
from village_sim.agents.models import AgentState
from village_sim.world.models import GridPosition, WorldState
from village_sim.simulation.action_handler import ActionHandler
from village_sim.cognition import ActionProposal
from village_sim.simulation.actions.trade import handle_trade
from village_sim.simulation.actions.write import handle_write
from village_sim.simulation.coefficients import COEFFICIENTS
from village_sim.rng import RngStreams
from village_sim.simulation.population import Population
from village_sim.world.grid import SpatialGrid
import random

@pytest.fixture
def mock_handler():
    world = WorldState(width=10, height=10, tick=1, day_length=24, locations={}, resource_levels={})
    # Use real coefficients but in-memory DB if possible
    # For now, we just need the structures
    handler = ActionHandler(
        world=world,
        memory_store=None, # Will mock calls if needed
        belief_engine=None,
        config=None,
        rng=random.Random(42),
        population=Population(world, None, RngStreams(42), SpatialGrid()),
    )
    # Mocking memory store list_beliefs
    class MockStore:
        def list_beliefs(self, aid): return []
        def record_agent_event(self, *args, **kwargs): pass
        def _state_snapshot(self, agent): return {}
    handler.memory_store = MockStore()
    handler._record_agent_event = lambda *args, **kwargs: None
    handler._state_snapshot = lambda a: {}
    handler._action_outcome_metadata = lambda *args: {}
    return handler

def test_starting_coins():
    agent = AgentState(
        agent_id="test", name="Test", home_key="home", role="peasant",
        position=GridPosition(0,0), age=30, energy=1.0, hunger=0.5, 
        fatigue=0.5, fear=0.0, curiosity=0.5, calm=1.0
    )
    # The default factory should now give 20 coins
    assert agent.inventory.get("coins") == 20

def test_write_action_costs_coins(mock_handler):
    agent = AgentState(
        agent_id="test", name="Test", home_key="home", role="peasant",
        position=GridPosition(0,0), age=30, energy=1.0, hunger=0.2, 
        fatigue=0.2, fear=0.0, curiosity=0.8, calm=1.0,
        inventory={"wood": 10, "coins": 10}
    )
    # Mock some beliefs so they can write
    class MockBelief:
        subject, predicate, object, confidence = "well", "is", "safe", 0.9
    mock_handler.memory_store.list_beliefs = lambda aid: [MockBelief()]
    
    decision = ActionProposal(action_type="write", reason="test", predicted_outcome="knowledge")
    res = handle_write(mock_handler, agent, decision)
    
    assert "wrote" in res
    assert agent.inventory["coins"] == 10 - COEFFICIENTS["social"].WRITE_COIN_COST
    assert len(agent.artifacts) == 1

def test_trade_coin_transaction(mock_handler):
    buyer = AgentState(
        agent_id="buyer", name="Buyer", home_key="home", role="peasant",
        position=GridPosition(0,0), age=30, energy=1.0, hunger=0.9, # Very hungry
        fatigue=0.2, fear=0.0, curiosity=0.2, calm=1.0,
        inventory={"food": 0, "coins": 50}
    )
    seller = AgentState(
        agent_id="seller", name="Seller", home_key="home", role="peasant",
        position=GridPosition(1,1), age=30, energy=1.0, hunger=0.1, 
        fatigue=0.1, fear=0.0, curiosity=0.2, calm=1.0,
        inventory={"food": 10, "coins": 10}
    )
    mock_handler.agents = [buyer, seller]
    
    decision = ActionProposal(action_type="trade", target_agent_id="seller", reason="buy food", predicted_outcome="survival")
    res = handle_trade(mock_handler, buyer, decision)
    
    assert "bought 1 food" in res
    assert buyer.inventory["food"] == 1
    assert buyer.inventory["coins"] < 50
    assert seller.inventory["coins"] > 10
    assert seller.inventory["food"] == 9

def test_trade_artifact_transaction(mock_handler):
    buyer = AgentState(
        agent_id="buyer", name="Buyer", home_key="home", role="peasant",
        position=GridPosition(0,0), age=30, energy=1.0, hunger=0.1, 
        fatigue=0.1, fear=0.0, curiosity=1.0, calm=1.0,
        ambition="knowledge",
        inventory={"coins": 100}
    )
    book = {"id": "book1", "type": "manuscript", "title": "Secret Lore", "beliefs": [{"s":"well","p":"is","o":"safe"}]}
    seller = AgentState(
        agent_id="seller", name="Seller", home_key="home", role="peasant",
        position=GridPosition(1,1), age=30, energy=1.0, hunger=0.1, 
        fatigue=0.1, fear=0.0, curiosity=0.2, calm=1.0,
        inventory={"coins": 10},
        artifacts=[book]
    )
    mock_handler.agents = [buyer, seller]
    
    decision = ActionProposal(action_type="trade", target_agent_id="seller", reason="buy book", predicted_outcome="knowledge")
    res = handle_trade(mock_handler, buyer, decision)
    
    assert "purchased 'Secret Lore'" in res
    assert len(buyer.artifacts) == 1
    assert len(seller.artifacts) == 0
    assert buyer.inventory["coins"] < 100

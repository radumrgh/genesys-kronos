import pytest
from village_sim.cognition.utility import UtilityDecisionEngine, DecisionContext
from village_sim.agents.models import AgentState
from village_sim.world.models import GridPosition, WorldState
from village_sim.simulation.coefficients import COEFFICIENTS

@pytest.fixture
def mock_context():
    world = WorldState(width=10, height=10, tick=0, day_length=24, locations={}, resource_levels={})
    return DecisionContext(
        world=world,
        nearby_agents=[],
        recent_events=[],
        beliefs={},
        rules=[],
        nearby_stimuli=[],
        current_location="tavern",
        config=None  # will not be strictly needed for inner methods if mocked carefully
    )

def test_survival_utility_eat_hunger_scaling(mock_context):
    """Verify that the survival utility for eating scales non-linearly with hunger."""
    engine = UtilityDecisionEngine()
    agent = AgentState(
        agent_id="test", name="Test Agent", home_key="home", role="peasant",
        position=GridPosition(0,0), age=30, max_age=100,
        energy=1.0, hunger=0.5, fatigue=0.5, fear=0.0, curiosity=0.0, calm=1.0
    )
    
    # We must mock sufficient resources so _eat_option doesn't return None
    mock_context.world.locations["tavern"] = "dummy"
    mock_context.world.resource_levels["tavern"] = 1.0
    
    # Baseline hunger
    agent.hunger = 0.2
    agent.fear = 0.0
    proposal_low = engine._eat_option(agent, mock_context)
    val_low = proposal_low.score if proposal_low else 0.0
    
    # Critical hunger
    agent.hunger = 0.9
    proposal_high = engine._eat_option(agent, mock_context)
    val_high = proposal_high.score if proposal_high else 0.0
    
    # High hunger should produce significantly higher survival utility
    assert val_high > val_low * 2, "Survival utility must scale heavily for extreme hunger."

def test_survival_utility_rest_scales_with_fatigue(mock_context):
    """Verify that the survival utility for resting scales with fatigue."""
    engine = UtilityDecisionEngine()
    agent = AgentState(
        agent_id="test", name="Test Agent", home_key="home", role="peasant",
        position=GridPosition(0,0), age=30, max_age=100,
        energy=1.0, hunger=0.5, fatigue=0.5, fear=0.0, curiosity=0.0, calm=1.0
    )
    
    from village_sim.world.models import LocationArea, LocationType
    # Add a house to the world
    mock_context.world.locations["house_1"] = LocationArea("house_1", LocationType.HOUSE, "House 1", [])
    mock_context.current_location = "house_1"
    
    # Check low fatigue
    agent.fatigue = 0.1
    agent.energy = 0.9
    agent.fear = 0.0
    proposal_low = engine._rest_option(agent, mock_context)
    val_low = proposal_low.score if proposal_low else 0.0
    
    # Check extreme fatigue
    agent.fatigue = 0.95
    agent.energy = 0.05
    proposal_high = engine._rest_option(agent, mock_context)
    val_high = proposal_high.score if proposal_high else 0.0
    
    assert val_high > val_low, "Rest utility should increase when fatigue is high."

def test_survival_fear_penalty(mock_context):
    """Verify that being terrified reduces the utility of normal eating unless safe."""
    engine = UtilityDecisionEngine()
    agent = AgentState(
        agent_id="test", name="Test Agent", home_key="home", role="peasant",
        position=GridPosition(0,0), age=30, max_age=100,
        energy=1.0, hunger=0.5, fatigue=0.5, fear=0.0, curiosity=0.0, calm=1.0
    )
    mock_context.world.resource_levels["tavern"] = 1.0
    agent.hunger = 0.5
    
    agent.fear = 0.0
    proposal_safe = engine._eat_option(agent, mock_context)
    val_safe = proposal_safe.score if proposal_safe else 0.0
    
    agent.fear = 1.0
    proposal_scared = engine._eat_option(agent, mock_context)
    val_scared = proposal_scared.score if proposal_scared else 0.0
    
    assert val_scared < val_safe, "High fear should reduce standard survival utility (Eat)."

from __future__ import annotations

import pytest

from village_sim.cognition import ActionProposal
from village_sim.cognition.experiment import Recipe


def test_pipeline_preserves_experiment_metadata(mock_engine):
    agent = mock_engine.agents[0]
    for other in mock_engine.agents[1:]:
        other.is_alive = False

    agent.inventory = {"food": 1, "herb": 1}
    mock_engine.planner.get_next_action = lambda *_args, **_kwargs: {
        "action_type": "experiment",
        "metadata": {
            "item1": "food",
            "item2": "herb",
            "reason": "test recipe",
        },
    }

    mock_engine.step()

    assert agent.inventory == {"medicine": 1}
    assert agent.last_action == "experiment"
    experiment_events = mock_engine.memory_store.list_events({"action_experiment"})
    assert len(experiment_events) == 1
    assert experiment_events[0].metadata["inputs"] == ["food", "herb"]
    assert experiment_events[0].metadata["outputs"] == {"medicine": 1}


@pytest.mark.parametrize(
    ("location_key", "resource_key"),
    [("quarry", "stone"), ("meadow", "herb")],
)
def test_special_gather_locations_produce_expected_resources(
    mock_engine, location_key, resource_key
):
    agent = mock_engine.agents[0]
    agent.position = mock_engine.world.locations[location_key].center

    before_resource = agent.inventory.get(resource_key, 0)
    before_food = agent.inventory.get("food", 0)
    result = mock_engine.action_handler.execute(
        agent,
        ActionProposal(action_type="gather", reason="test", predicted_outcome="test"),
    )

    assert resource_key in result
    assert agent.inventory.get(resource_key, 0) > before_resource
    assert agent.inventory.get("food", 0) == before_food


def test_craft_requires_all_duplicate_inputs(mock_engine):
    agent = mock_engine.agents[0]
    agent.inventory = {"food": 1}
    mock_engine.experiment_engine.discovered_recipes["food+food"] = Recipe(
        id="food+food",
        inputs=("food", "food"),
        outputs={"medicine": 1},
        description="Extra food",
        discovered=True,
    )

    result = mock_engine.action_handler.execute(
        agent,
        ActionProposal(
            action_type="craft",
            reason="test",
            predicted_outcome="test",
            target_agent_id="food+food",
        ),
    )

    assert "lacks materials" in result
    assert agent.inventory == {"food": 1}


def test_craft_consumes_every_duplicate_input(mock_engine):
    agent = mock_engine.agents[0]
    agent.inventory = {"food": 2}
    mock_engine.experiment_engine.discovered_recipes["food+food"] = Recipe(
        id="food+food",
        inputs=("food", "food"),
        outputs={"medicine": 1},
        description="Extra food",
        discovered=True,
    )

    result = mock_engine.action_handler.execute(
        agent,
        ActionProposal(
            action_type="craft",
            reason="test",
            predicted_outcome="test",
            target_agent_id="food+food",
        ),
    )

    assert "crafted food+food" in result
    assert agent.inventory == {"medicine": 1}
    assert agent.last_action == "craft"


def test_pray_updates_action_state_and_records_event(mock_engine):
    agent = mock_engine.agents[0]
    agent.inventory = {"wood": 3}

    result = mock_engine.action_handler.execute(
        agent,
        ActionProposal(action_type="pray", reason="test", predicted_outcome="test"),
    )

    assert "builds an altar" in result
    assert agent.last_action == "pray"
    prayer_events = mock_engine.memory_store.list_events({"action_pray"})
    assert len(prayer_events) == 1
    assert prayer_events[0].metadata["altar_built"] is True


def test_force_social_interactions_handles_odd_groups(mock_engine):
    agents = mock_engine.agents[:3]
    shared_position = mock_engine.world.locations["well"].center
    for agent in agents:
        agent.position = shared_position

    seen_pairs: list[tuple[str, str]] = []

    def _capture(first, second):
        seen_pairs.append((first.agent_id, second.agent_id))
        return []

    mock_engine.action_handler._exchange_rumors = _capture
    mock_engine._force_social_interactions()

    involved = {agent_id for pair in seen_pairs for agent_id in pair}
    assert len(seen_pairs) == 2
    assert involved == {agent.agent_id for agent in agents}


def test_planner_action_is_overridden_when_active_rule_vetoes_it(mock_engine):
    agent = mock_engine.agents[0]
    for other in mock_engine.agents[1:]:
        other.is_alive = False

    agent.position = mock_engine.world.locations["forest"].center
    agent.fear = 0.9
    agent.fatigue = 0.8
    agent.energy = 0.35
    agent.hunger = 0.2
    mock_engine.world.tick = 20

    mock_engine.memory_store.upsert_rule(
        agent_id=agent.agent_id,
        rule_text="avoid investigate at forest at night",
        condition_json={"location": "forest", "is_night": True},
        effect_json={
            "avoid_action": "investigate",
            "information_gain_bias": -0.12,
            "predicted_risk_bias": -0.08,
        },
        confidence=0.9,
        last_validated_at=20,
        status="active",
        priority=4,
        specificity_score=0.7,
    )
    mock_engine.planner.get_next_action = lambda *_args, **_kwargs: {
        "action_type": "investigate",
        "metadata": {"reason": "forced investigate"},
    }

    mock_engine.step()

    assert agent.last_action != "investigate"
    assert mock_engine.memory_store.list_events({"action_investigate"}) == []

"""What a real engine run must show about drives, plans, food and talk."""

from __future__ import annotations

import pytest

from village_sim.config import SimulationConfig
from village_sim.simulation.engine import SimulationEngine


@pytest.fixture
def make_engine(tmp_path):
    engines = []

    def make(**overrides):
        settings = {
            "database_path": tmp_path / f"v{len(engines)}.db",
            "seed": 7,
            "persist_interval": 0,  # some tests patch the engine, which cannot be saved
        }
        engine = SimulationEngine(SimulationConfig(**{**settings, **overrides}), reset=True)
        engines.append(engine)
        return engine

    yield make
    for engine in engines:
        engine.close()


def test_a_run_leaves_the_survival_drives_alone(make_engine):
    """Walking scores badly every tick; that must not wear down hunger and fatigue."""
    engine = make_engine()
    before = {
        (a.agent_id, trait): a.genetic_weights[trait]
        for a in engine.agents
        for trait in ("hunger", "fatigue")
    }
    for _ in range(40):  # evolution, the one remaining slow drift, starts at tick 50
        engine.step()
    after = {
        (a.agent_id, trait): a.genetic_weights[trait]
        for a in engine.agents
        for trait in ("hunger", "fatigue")
        if (a.agent_id, trait) in before
    }
    assert after == pytest.approx(before, abs=0.2)


def _act(engine, agent, action_type, **kwargs):
    from village_sim.cognition import ActionProposal

    return engine.action_handler.execute(
        agent, ActionProposal(action_type, "test", "test", **kwargs)
    )


def test_a_failed_action_is_reported_as_failed(make_engine):
    """A failure used to leave the previous action's name and score in place."""
    engine = make_engine()
    handler = engine.action_handler
    agent = engine.agents[0]
    agent.fatigue = agent.hunger = 0.5
    _act(engine, agent, "rest")
    assert handler.last_success[agent.agent_id]
    assert handler.last_outcomes[agent.agent_id] > 0

    agent.inventory["wood"] = 0
    line = _act(engine, agent, "write")

    assert "failure" in line
    assert not handler.last_success[agent.agent_id]
    assert handler.last_outcomes[agent.agent_id] == 0
    assert agent.last_action == "write"


def test_an_attack_leaves_its_own_outcome(make_engine):
    engine = make_engine()
    attacker, victim = engine.agents[:2]
    victim.position = attacker.position
    attacker.energy = attacker.calm = 0.8
    attacker.fatigue = attacker.hunger = 0.5
    _act(engine, attacker, "rest")
    _act(engine, attacker, "attack", target_agent_id=victim.agent_id)
    assert engine.action_handler.last_success[attacker.agent_id]
    assert engine.action_handler.last_outcomes[attacker.agent_id] < 0


def test_metacognition_counts_failures_not_moods(make_engine):
    """'Success' meant a score above -0.2, which a failed action always reached."""
    engine = make_engine(starting_agents=2)
    agent = engine.agents[0]
    engine.planner.get_next_action = lambda *_a, **_k: {
        "action_type": "write",
        "metadata": {},
    }
    agent.inventory["wood"] = 0
    engine.step()
    stats = agent.metacognitive_monitor.strategies["cognitive"]
    assert (stats.success_count, stats.failure_count) == (0, 1)


def _stand_at(engine, agent, location_key):
    agent.position = engine.world.locations[location_key].center


def test_eating_takes_food_from_somewhere(make_engine):
    """Scavenging used to feed an agent at any named place, even an empty one."""
    engine = make_engine()
    world = engine.world
    agent = engine.agents[0]
    agent.inventory["food"] = 0

    def scavenge(location, level):
        _stand_at(engine, agent, location)
        world.resource_levels[location] = level
        agent.hunger = 0.9
        _act(engine, agent, "eat")
        return 0.9 - agent.hunger, level - world.resource_levels[location]

    full_meal, full_cost = scavenge("field", 1.0)
    assert full_meal > 0 and full_cost > 0
    half_meal, half_cost = scavenge("field", full_cost / 2)
    assert half_cost == pytest.approx(full_cost / 2)
    assert half_meal == pytest.approx(full_meal / 2)

    assert scavenge("field", 0.0) == (0, 0)
    assert not engine.action_handler.last_success[agent.agent_id]
    assert scavenge("well", 1.0) == (0, 0)  # water, not food


def test_a_harvest_is_no_larger_than_the_crop(make_engine):
    engine = make_engine()
    world = engine.world
    agent = engine.agents[0]
    _stand_at(engine, agent, "field")

    def harvest(level):
        world.resource_levels["field"] = level
        agent.inventory["food"] = 0
        _act(engine, agent, "gather")
        return agent.inventory["food"], level - world.resource_levels["field"]

    full, cost = harvest(1.0)
    some, taken = harvest(cost * 0.7)
    assert 0 < some < full
    assert taken == pytest.approx(cost * 0.7)
    assert harvest(0.0) == (0, 0)
    assert not engine.action_handler.last_success[agent.agent_id]


def _walk(goal):
    yield goal
    for sub in goal.subgoals:
        yield from _walk(sub)


def test_self_made_goals_reach_their_maker_and_get_acted_on(make_engine):
    """All agents shared one queue, and no method knew how to pursue the goals."""
    engine = make_engine()
    submitted, worked_on = {}, {}
    submit = engine.planner.submit_intrinsic_goal

    def record(agent_id, goal_data, weight):
        submitted.setdefault(agent_id, set()).add(goal_data["name"])
        submit(agent_id, goal_data, weight)

    engine.planner.submit_intrinsic_goal = record
    for _ in range(60):
        engine.step()
        for agent in engine.agents:
            for goal in _walk(agent.goal_stack[0]) if agent.goal_stack else ():
                if goal.metadata.get("intrinsic"):
                    assert goal.name in submitted[agent.agent_id]
                    if any(g.name.startswith("op_") for g in _walk(goal)):
                        worked_on.setdefault(agent.agent_id, set()).add(goal.name)
    assert len(worked_on) >= 4, "most agents pursue goals of their own"


def _alone(engine, agent):
    for other in engine.agents:
        if other is not agent:
            other.is_alive = False


def test_a_plan_whose_step_fails_has_failed(make_engine):
    """Any step that had been tried counted as done, so every goal succeeded."""
    from village_sim.agents.models import Goal

    engine = make_engine()
    agent = engine.agents[0]
    _alone(engine, agent)
    agent.energy, agent.fatigue, agent.hunger = 0.9, 0.0, 0.2
    agent.inventory.update(food=0, wood=0)
    engine.world.resource_levels["field"] = 0.0
    _stand_at(engine, agent, "field")
    root = Goal(name="survive")
    get_food = Goal(name="get_food")
    gather = Goal(name="op_gather", metadata={"type": "food"})
    eat = Goal(name="op_eat")
    root.add_subgoal(get_food)
    get_food.add_subgoal(gather)
    get_food.add_subgoal(eat)
    agent.goal_stack = [root, get_food, gather]
    engine.world.resource_shortages["field"] = 10_000
    before = agent.plan_success_rate = 0.9

    engine.step()
    assert agent.last_action == "gather"
    engine.step()

    assert get_food.status == "failed"
    assert eat.status == "pending", "nothing was gathered, so there is no meal"
    assert agent.plan_success_rate < before


def test_a_step_the_agent_did_not_take_is_still_ahead(make_engine):
    from village_sim.agents.models import Goal

    engine = make_engine()
    agent = engine.agents[0]
    root, rest, step = Goal(name="survive"), Goal(name="rest"), Goal(name="op_rest")
    root.add_subgoal(rest)
    rest.add_subgoal(step)
    agent.goal_stack = [root, rest, step]
    assert engine.planner.get_next_action(agent, engine.agents)["action_type"] == "rest"
    engine.planner.record_step(step, taken=False, success=True)
    assert engine.planner.get_next_action(agent, engine.agents)["action_type"] == "rest"
    engine.planner.record_step(step, taken=True, success=True)
    engine.planner.get_next_action(agent, engine.agents)
    assert rest.status == "completed"


def test_no_tick_is_spent_walking_to_where_one_stands(make_engine):
    from village_sim.agents.models import Goal

    engine = make_engine()
    agent = engine.agents[0]
    _stand_at(engine, agent, "field")
    root, wealth = Goal(name="survive"), Goal(name="accumulate_wealth")
    move = Goal(name="op_move", metadata={"target": "field"})
    root.add_subgoal(wealth)
    wealth.add_subgoal(move)
    wealth.add_subgoal(Goal(name="op_gather"))
    agent.goal_stack = [root, wealth, move]
    action = engine.planner.get_next_action(agent, engine.agents)
    assert action["action_type"] == "gather"


def test_village_roles_do_their_work(make_engine):
    """Craft, build and welfare steps were expanded into themselves and dropped."""
    engine = make_engine()
    agent, elder = engine.agents[:2]
    _alone(engine, agent)
    elder.is_alive, elder.role = True, "elder"  # or the artisan would be elected
    agent.role = "artisan"
    agent.inventory["wood"] = 5
    agent.hunger = agent.fatigue = 0.0
    agent.goal_stack = []
    for _ in range(3):
        engine.step()
    assert any(a.get("type") == "tool" for a in agent.artifacts)


def test_a_reloaded_plan_is_one_tree(make_engine):
    """Stack entries came back as copies, so finishing one never told its parent."""
    from village_sim.agents.models import AgentState, Goal

    engine = make_engine()
    agent = engine.agents[0]
    root, rest, step = Goal(name="survive"), Goal(name="rest"), Goal(name="op_rest")
    root.add_subgoal(Goal(name="explore"))
    root.add_subgoal(rest)
    rest.add_subgoal(step)
    agent.goal_stack = [root, rest, step]
    loaded = AgentState.from_dict(agent.to_persisted_dict()).goal_stack
    assert loaded[1] is loaded[0].subgoals[1]
    assert loaded[2] is loaded[1].subgoals[0]


def _pursued(agent):
    return agent.goal_stack[1].name


def _plan(agent, *goals):
    """Give the agent a to-do list and make it busy with the first item."""
    from village_sim.agents.models import Goal

    root = Goal(name="survive")
    for name, priority, step in goals:
        goal = Goal(name=name, priority=priority)
        goal.add_subgoal(Goal(name=step))
        root.add_subgoal(goal)
    first = root.subgoals[0]
    first.subgoals[0].status = "active"
    agent.goal_stack = [root, first, first.subgoals[0]]


def test_the_next_goal_answers_the_need_of_now(make_engine):
    """A plan was a to-do list worked through whatever had changed meanwhile."""
    engine = make_engine()
    agent = engine.agents[0]
    _plan(
        agent,
        ("rest", 1.0, "op_rest"),
        ("explore", 0.9, "op_investigate"),
        ("get_food", 0.4, "op_eat"),
    )
    agent.hunger, agent.fatigue = 0.6, 0.0
    engine.planner.get_next_action(
        agent, engine.agents, engine._build_context(agent)
    )
    assert _pursued(agent) == "get_food"


def test_the_most_urgent_need_comes_first_even_while_resting(make_engine):
    engine = make_engine()
    agent = engine.agents[0]
    _plan(agent, ("rest", 1.0, "op_rest"), ("get_food", 0.4, "op_eat"))
    agent.goal_stack[-1].status = "pending"
    agent.hunger, agent.fatigue = 0.95, 0.3
    engine.planner.get_next_action(
        agent, engine.agents, engine._build_context(agent)
    )
    assert _pursued(agent) == "get_food"


def test_no_pastime_is_repeated_before_the_others_had_a_turn(make_engine):
    engine = make_engine()
    agent = engine.agents[0]
    agent.role, agent.ambition = "guard", "none"
    engine.agents[1].role = "elder"  # an election would dismiss a guard without ambition
    turns = []
    for _ in range(120):
        agent.hunger = agent.fatigue = agent.fear = 0.0
        agent.energy = 1.0
        engine.step()
        name = _pursued(agent) if len(agent.goal_stack) > 1 else None
        if name and (not turns or turns[-1] != name):
            turns.append(name)
    assert {"op_enforce", "explore", "socialize"} <= set(turns)
    enforcing = [i for i, name in enumerate(turns) if name == "op_enforce"]
    assert all(b - a >= 3 for a, b in zip(enforcing, enforcing[1:]))


def _farthest_from_home(engine, agent):
    home = engine.world.locations[agent.home_key].center
    return max(
        (loc.center for loc in engine.world.locations.values()), key=home.distance_to
    )


def test_an_exhausted_agent_rests_where_it_stands(make_engine):
    """It used to walk home first, getting more tired at every step."""
    engine = make_engine()
    agent = engine.agents[0]
    _alone(engine, agent)
    agent.position = _farthest_from_home(engine, agent)
    agent.fatigue, agent.hunger, agent.fear, agent.goal_stack = 0.9, 0.1, 0.0, []
    engine.step()
    assert agent.last_action == "rest"
    assert agent.fatigue < 0.5


def test_a_tired_agent_near_home_goes_home_to_rest(make_engine):
    engine = make_engine()
    agent = engine.agents[0]
    home = engine.world.locations[agent.home_key]
    agent.position = type(home.center)(home.center.x + 4, home.center.y)
    assert engine.world.location_key_at(agent.position) not in {agent.home_key, "tavern"}
    agent.fatigue, agent.hunger, agent.goal_stack = 0.4, 0.0, []
    engine.planner._generate_high_level_goals(
        agent, engine.agents, forced_goal_name="rest"
    )
    action = engine.planner.get_next_action(
        agent, engine.agents, engine._build_context(agent)
    )
    assert action["action_type"] == "move"
    assert action["metadata"]["target"] in {agent.home_key, "tavern"}


def _scholar(engine, **inventory):
    agent = engine.agents[0]
    _alone(engine, agent)
    agent.ambition, agent.curiosity, agent.artifacts = "knowledge", 0.2, []
    agent.inventory = {"food": 9, "wood": 0, "coins": 0, **inventory}
    agent.position = _farthest_from_home(engine, agent)
    return agent


def _actions(engine, agent, ticks):
    taken = []
    for _ in range(ticks):
        engine.step()
        taken.append((agent.last_action, engine.world.location_key_at(agent.position)))
    return taken


def test_a_scholar_goes_to_the_archive_only_with_something_to_do_there(make_engine):
    """It used to walk there, find nothing, and set out again: 440 moves, no book."""
    engine = make_engine()
    agent = _scholar(engine)
    for _ in range(60):
        engine.step()
        assert not any(g.name == "seek_knowledge" for g in agent.goal_stack)


def test_what_one_agent_writes_another_can_read(make_engine):
    engine = make_engine()
    agent = _scholar(engine)
    claim = {"s": "herb", "p": "reacts_with", "o": "stone", "c": 1.0}
    book = {"id": "b", "type": "manuscript", "title": "t", "author_id": agent.agent_id,
            "author_name": agent.name, "beliefs": [claim]}
    agent.artifacts = [book]
    engine.belief_engine.observe(
        agent=agent, subject="herb", predicate="reacts_with", object_value="stone",
        confidence=0.9, current_tick=0,
    )
    _actions(engine, agent, 90)
    assert book in engine.world.shared_manuscripts
    assert book not in agent.artifacts

    reader = engine.agents[1]
    reader.is_alive, reader.ambition, reader.artifacts = True, "knowledge", []
    reader.inventory.update(food=9, wood=0)
    taken = _actions(engine, reader, 140)  # the archive is two rests away
    assert ("read", "archive") in taken
    known = engine.memory_store.load_beliefs(reader.agent_id)
    assert any(
        all((c["s"], c["p"], c["o"]) in known for c in shared["beliefs"])
        for shared in engine.world.shared_manuscripts
    )
    assert taken.count(("read", "archive")) < 5, "nobody rereads what they know"


def test_agreements_do_not_pile_up_on_top_of_survival(make_engine):
    """An agent once ran 16 errands agreed while it was resting, and starved."""
    engine = make_engine(seed=1)
    for _ in range(120):
        engine.step()
        for agent in engine.agents:
            for upper, lower in zip(agent.goal_stack, agent.goal_stack[1:]):
                assert any(sub is lower for sub in upper.subgoals)


def test_a_joint_plan_waits_for_neither_need_nor_another_plan(make_engine):
    from village_sim.agents.models import Goal
    from village_sim.cognition.cooperation import CooperationManager

    one, two, tired = make_engine().agents[:3]
    root, rest = Goal(name="survive"), Goal(name="rest")
    root.add_subgoal(rest)
    tired.goal_stack = [root, rest]
    agree = CooperationManager.create_joint_plan
    assert not agree(one, tired, "exploration")
    assert agree(one, two, "exploration")
    assert [_pursued(one), _pursued(two)] == ["investigate", "investigate"]
    assert not agree(one, two, "shared_gathering")


def _quarrel(engine, agent, other):
    """Two who do not trust each other talk, and it goes badly."""
    agent.trust[other.agent_id] = other.trust[agent.agent_id] = 0.1
    _act(engine, agent, "talk", target_agent_id=other.agent_id)


def _rules(engine):
    return {norm.rule for norm in engine.emergent_norms_engine.get_active_norms()}


def test_norms_record_what_acts_led_to(make_engine):
    engine = make_engine()
    one, two = engine.agents[:2]
    one.trust[two.agent_id] = two.trust[one.agent_id] = 0.9
    for _ in range(3):
        _act(engine, one, "talk", target_agent_id=two.agent_id)
    assert _rules(engine) == {"Do talk for positive outcomes"}
    for _ in range(9):
        _quarrel(engine, one, two)
    assert _rules(engine) == {"Don't talk"}


def test_only_breaking_a_norm_is_punished(make_engine):
    """Doing the approved thing used to frighten, and guards sanctioned it."""
    engine = make_engine()
    guard, citizen = engine.agents[:2]
    guard.role, guard.corruption_tendency = "guard", 0.0
    guard.position = citizen.position
    norms = engine.emergent_norms_engine
    for _ in range(3):
        norms.observe_interaction("talk", "success", [])
        norms.observe_interaction("attack", "conflict", [])
    assert _rules(engine) == {"Do talk for positive outcomes", "Don't attack"}

    citizen.last_action = "talk"
    _act(engine, guard, "enforce")
    assert citizen.norm_violations == []
    citizen.last_action = "attack"
    _act(engine, guard, "enforce")
    assert citizen.norm_violations == ["Don't attack"]


def test_norms_favour_what_they_ask_for(make_engine):
    from village_sim.cognition import ActionProposal

    engine = make_engine()
    agent = engine.agents[0]
    norms = engine.emergent_norms_engine
    for _ in range(3):
        norms.observe_interaction("talk", "success", [])
        norms.observe_interaction("attack", "conflict", [])

    def bias(action):
        proposal = ActionProposal(action_type=action, reason="", predicted_outcome="")
        return engine.planner._norm_compliance_bias(agent, proposal)

    assert bias("talk") > 0 > bias("attack")
    assert bias("explore") == 0


def test_norms_survive_a_reload_without_doubling(make_engine):
    from village_sim.cognition.cultural_evolution import EmergentNormsEngine

    norms = EmergentNormsEngine()
    for _ in range(3):
        norms.observe_interaction("talk", "success", [])
    loaded = EmergentNormsEngine()
    loaded.load_state_dict(norms.state_dict())
    loaded.observe_interaction("talk", "success", [])
    assert [n.rule for n in loaded.get_active_norms()] == ["Do talk for positive outcomes"]
    # saves from before norms knew their action
    loaded.load_state_dict(
        {"crystallized": [{"rule": "Do trade for positive outcomes", "observed": 4}]}
    )
    assert loaded.get_active_norms()[0].action == "trade"


def test_breaking_a_norm_frightens_the_one_who_does_it(make_engine, monkeypatch):
    engine = make_engine()
    agent, victim = engine.agents[:2]
    victim.position = agent.position
    for _ in range(3):
        engine.emergent_norms_engine.observe_interaction("attack", "conflict", [])
        engine.emergent_norms_engine.observe_interaction("talk", "success", [])
    choice = {"action_type": "talk", "metadata": {"target_agent_id": victim.agent_id}}
    monkeypatch.setattr(
        engine.planner, "get_next_action", lambda who, *_: choice if who is agent else None
    )
    engine.step()
    assert agent.last_action == "talk" and agent.norm_violations == []
    choice["action_type"] = "attack"
    engine.step()
    assert agent.last_action == "attack"
    assert agent.norm_violations == ["Don't attack"]


def test_talking_plants_no_made_up_beliefs(make_engine):
    """Every talk used to teach the listener a random "observation" as its own."""
    engine = make_engine(enable_rumor_propagation=False)
    one, two = engine.agents[:2]
    before = set(engine.memory_store.load_beliefs(two.agent_id))
    for _ in range(5):
        _act(engine, one, "talk", target_agent_id=two.agent_id)
    learned = set(engine.memory_store.load_beliefs(two.agent_id)) - before
    assert {(s, p) for s, p, _ in learned} == {(one.agent_id, "is")}


def test_nobody_talks_with_the_dead(make_engine):
    """The talk was carried out, trust grew, and it counted for the norm on talking."""
    engine = make_engine()
    agent, late = engine.agents[:2]
    agent.trust[late.agent_id] = late.trust[agent.agent_id] = 0.9
    late.is_alive = False
    before = agent.trust_of(late.agent_id)
    _act(engine, agent, "talk", target_agent_id=late.agent_id)
    assert not engine.action_handler.last_success[agent.agent_id]
    assert agent.trust_of(late.agent_id) == before
    assert not engine.emergent_norms_engine.outcomes


def test_one_drop_in_plan_success_undoes_one_change(make_engine):
    """The drop stayed on record, so every later review wiped what evolution had done."""
    engine = make_engine()
    agent = engine.agents[0]
    modifier = engine.self_modifier

    def review(tick, plan_success):
        agent.plan_success_rate = plan_success
        agent.efficiency_history = [1.0] * 20  # doing well, so weights change
        return modifier.adjust_cognitive_weights(agent, tick=tick) or {}

    born_with = agent.genetic_weights["social"]
    assert review(25, 0.9)["social"] > 0
    assert "__rollback__" in review(50, 0.6)
    assert agent.genetic_weights["social"] == born_with

    agent.genetic_weights["social"] += 0.05  # evolution, meanwhile
    assert "__rollback__" not in review(75, 0.6)
    assert agent.genetic_weights["social"] >= born_with + 0.05


def test_a_learned_rule_does_not_keep_an_agent_from_its_meal(make_engine, monkeypatch):
    """Rules drew agents away from every planned meal; one starved with 3 in hand."""
    from village_sim.cognition import ActionProposal

    engine = make_engine()
    agent = engine.agents[0]
    _alone(engine, agent)

    def backed_by_a_rule(*_args, **_kwargs):
        favourite = ActionProposal("move", "habit", "habit", target_location="well")
        favourite.base_score, favourite.rule_modifier = 5.0, 0.5
        return favourite

    monkeypatch.setattr(engine.decision_engine, "choose_action", backed_by_a_rule)

    def does_instead_of(step, **needs):
        agent.hunger = agent.fatigue = 0.1
        agent.energy, agent.fear, agent.inventory["food"] = 0.9, 0.0, 3
        for need, value in needs.items():
            setattr(agent, need, value)
        plan = {"action_type": step, "metadata": {}}
        monkeypatch.setattr(engine.planner, "get_next_action", lambda *_: plan)
        engine.step()
        return agent.last_action

    assert does_instead_of("eat", hunger=0.7) == "eat"
    assert does_instead_of("rest", fatigue=0.8) == "rest"
    assert does_instead_of("enforce", fatigue=0.95) == "enforce", "too tired for habits"
    assert does_instead_of("enforce") == "move", "a pastime gives way"

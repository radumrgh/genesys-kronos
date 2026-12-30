# Genesys Kronos — Agent Reference

Quick reference for working with villagers ("agents"), their state and their
lifecycle. The Python examples run in `tests/test_docs.py`; `engine` is a
`SimulationEngine` and `agent` is one of `engine.agents`.

Rules for changes are in [CONTRIBUTING.md](CONTRIBUTING.md), the structure of the
code in [ARCHITECTURE.md](ARCHITECTURE.md).

---

## AgentState Fields

### Biological
| Field | Range | Description |
|-------|-------|-------------|
| `energy` | 0.0–1.0 | Drains every tick, faster when hungry; restored by rest |
| `hunger` | 0.0–1.0 | Rises every tick; lowered by eating |
| `fatigue` | 0.0–1.0 | Rises every tick; lowered by rest |
| `health` | 0.0–1.0 | Falls while a need is extreme; death at ≤0 |
| `fear` | 0.0–1.0 | Response to threats nearby |
| `calm` | 0.0–1.0 | Lowered by threats and conflicts |
| `curiosity` | 0.0–1.0 | Weighs towards exploring and investigating |
| `grief` | 0.0–1.0 | Rises when someone the agent is attached to dies |
| `joy` | 0.0–1.0 | Positive emotional state |
| `despair` | 0.0–1.0 | Hopelessness |
| `anger` | 0.0–1.0 | Makes attacks an option |
| `age` | int | Increments every tick; health falls from 80% of `max_age` on, and faster past it |

### Combat & Corruption
| Field | Range | Description |
|-------|-------|-------------|
| `combat_skill` | 0.0–1.0 | Fighting proficiency |
| `violence_tendency` | 0.0–1.0 | Likelihood of attacking |
| `corruption_tendency` | 0.0–1.0 | Likelihood that a guard abuses the role |
| `combat_wins` | int | Number of fights won |
| `combat_losses` | int | Number of fights lost |

### Social (per-agent maps)
| Map | Key | Value | Meaning |
|-----|-----|-------|---------|
| `trust` | agent_id | 0.0–1.0 | Reliability belief |
| `familiarity` | agent_id | 0.0–1.0 | Exposure frequency |
| `resentment` | agent_id | 0.0–1.0 | Grudge strength |
| `attachment` | agent_id | 0.0–1.0 | Emotional bond |

### Cognitive
| Field | Type | Description |
|-------|------|-------------|
| `goal_stack` | list[Goal] | Active goals and their remaining steps |
| `mental_models` | dict | What the agent assumes about others |
| `strategy` | str | `balanced`, `independent` or `explorer`; changed when plans keep failing. Not the controller |
| `lexicon` | dict | Learned word meanings |
| `genetic_weights` | dict | How much each need counts when goals are chosen |
| `controller_type` | str | Who decides: `cognitive`, `random`, `greedy`, `oracle` or `homebody` |

Beliefs and rules are **not** fields of the agent. They are in
`engine.memory_store`; see *Query beliefs and rules* below.

### Experimental modules
Attached to the agent or the engine, and called during a run. An audit in
December 2026 found that none of these changed what agents did in ordinary runs,
except through `ego_strength`. Do not describe them as working features without
a comparison (`simulation/ablation.py`).

| Attribute | Type | Description |
|-----------|------|-------------|
| `agent.metacognitive_monitor` | MetacognitiveMonitor | Counts how often the controller's actions succeed. Meant to switch controllers; it never has, because it only knows the current one |
| `agent.narrative_self` | NarrativeSelf | `identity_traits`, for example `ego_strength`; ego shifts fear and curiosity when goals are chosen |
| `agent.autonomous_curriculum` | AutonomousCurriculum | Meant to list knowledge gaps; almost always empty |
| `engine.myth_engine` | MythEngine | Meant to hold shared stories; none has appeared in an ordinary run |
| `engine.coalition_negotiator` | CoalitionNegotiator | Alliances, formed when one agent trusts another enough (the other is not asked); membership has no effect |
| `engine.cultural_revolution` | CulturalRevolutionEngine | Meant to resolve conflicts between norms |

Everyone in the village has the `agent.` modules, whether founder, child or
migrant: `Population.add` equips whoever joins, from the list `AGENT_MODULES` in
`simulation/population.py`. An `AgentState` that has not joined has `None` instead.

---

## Controller Types

| Type | When to Use | Implementation |
|------|-------------|----------------|
| `cognitive` | Default | Planner, utility scoring, beliefs and rules |
| `random` | Baseline | A random action |
| `greedy` | Baseline | Addresses the most urgent need |
| `oracle` | Baseline | Rules that read the true state of the world; not an upper bound |
| `homebody` | Baseline | Eats when hungry, rests when tired, otherwise gathers food until stocked |

Agents could also switch by themselves through `MetacognitiveMonitor`, where a
high `ego_strength` makes them persist longer. In practice they never do, because
it only knows the controller in use.

The baselines are in `simulation/baselines.py`. To compare controllers, run
`python -m village_sim.simulation.ablation controllers`. A child starts with the
controller of its parent.

---

## Agent Lifecycle

```
Spawn (factory.py)
  → Joins the village (Population.add): modules, setups of an experiment
  → once per tick, while alive:
      Needs and ageing
      Perception (5×5 cells around the agent)
      Models of other agents, goals
      Planning and choice of an action (depends on the controller)
      Action (simulation/actions/)
      Learning from the outcome
  → Reflection, every few ticks: beliefs and rules are revised
  → Reproduction is an action, possible between compatible agents close to each other;
    the child joins with the controller of the parent who acted
  → Death (Population.kill) at health ≤ 0, in a fight or by suicide: recorded with its
    cause, mourned by friends; the agent stays in engine.agents with is_alive False
```

---

## Key Files

Paths are relative to `village_sim/`.

| File | Purpose |
|------|---------|
| `agents/models.py` | `AgentState` dataclass, needs, serialization |
| `agents/factory.py` | `create_initial_agents()`, `create_child_agent()` |
| `agents/social_network.py` | `SocialNetworkGraph`: PageRank, communities |
| `cognition/planning/` | Goals and plans |
| `cognition/utility.py` | Scoring of possible actions |
| `cognition/reflection.py` | Revision of beliefs and rules |
| `cognition/narrative_identity.py` | `NarrativeSelf`, `IdentityInfluence` |
| `cognition/metacognition.py` | `MetacognitiveMonitor`, `StrategySwitcher` |
| `cognition/myth.py` | `MythEngine` |
| `cognition/cultural_evolution.py` | `EmergentNormsEngine`, `CulturalRevolutionEngine`, rituals, language drift |
| `cognition/coalition.py` | `CoalitionNegotiator` |
| `cognition/curriculum.py` | `AutonomousCurriculum` |
| `cognition/transfer.py` | `AgentCognitiveState`: extract and restore |
| `memory/store.py` | `MemoryStore`: events, beliefs, rules, saved state |
| `simulation/pipeline.py` | Order of the steps in a tick |
| `simulation/population.py` | `Population`: how agents join and die |
| `simulation/baselines.py` | The baseline controllers |
| `simulation/checkpoint.py` | Saving and restoring the whole engine |
| `simulation/ablation.py` | Paired comparisons of controllers and modules |

---

## Common Operations

### Create and run an engine
```python
from pathlib import Path

from village_sim.config import SimulationConfig
from village_sim.simulation.engine import SimulationEngine

engine = SimulationEngine(SimulationConfig(database_path=Path("data/demo/village.db"), seed=7), reset=True)
for _ in range(3):
    engine.step()
agent = engine.agents[0]
```
Call `engine.close()` when you are done. For scripts, prefer `village_sim.sdk`,
shown in the README.

### Query beliefs and rules
```python
beliefs = engine.memory_store.load_beliefs(agent.agent_id)
for (subject, predicate, obj), belief in beliefs.items():
    print(subject, predicate, obj, round(belief.confidence, 2))

for rule in engine.memory_store.list_rules(agent.agent_id, limit=20):
    print(rule.rule_text, rule.confidence)
```

### Query Identity Traits
```python
traits = agent.narrative_self.identity_traits
print("ego:", traits["ego_strength"])
if traits["is_in_crisis"] > 0.5:
    print(agent.name, "is in a crisis")
```

### Query myths
```python
for myth in engine.myth_engine.get_resonant_myths():
    print(myth)
```

### Extract agent cognitive state
```python
from village_sim.cognition.transfer import AgentCognitiveState

state = AgentCognitiveState.from_agent(agent, engine)
state.beliefs_snapshot          # list of dicts
state.evolved_weights_snapshot  # dict
state.performance_snapshot      # dict
```
`state.apply_to_agent(other_agent, other_engine)` restores it.

### Switch controller manually
```python
agent.controller_type = "greedy"  # this agent
engine.set_controller("homebody")  # all agents, and everyone who joins later
engine.step()
```
`engine.set_controller` and the SDK's `agent.set_controller` reject unknown names.

### Access metacognitive status
```python
monitor = agent.metacognitive_monitor
print(monitor.uncertainty_report())
print(monitor.current_strategy, monitor.is_well_calibrated)
```

### Access autonomous curriculum
```python
objective = agent.autonomous_curriculum.get_next_learning_objective()
if objective:
    print(objective.topic, objective.estimated_difficulty)
```

### Query norms
```python
for norm in engine.emergent_norms_engine.get_active_norms():
    print(norm.rule, norm.strength)  # "Do talk for positive outcomes", or "Don't ..."
```
Norms follow from how talks, trades and attacks end. The planner leans towards
what they ask for, and breaking one frightens the agent and may be punished.

### Query active alliances
```python
for alliance in engine.coalition_negotiator.get_active_alliances_for(agent.agent_id):
    print(alliance.members, round(alliance.trust_pool, 2))
```

---

## Testing Agents

```bash
# What CI runs on every change
python -m pytest tests -q -m "not slow"

# Same seed, same run
python -m pytest tests/test_determinism.py -v

# A village that is closed and reopened goes on exactly
python -m pytest tests/test_resume.py -v

# Who joins, who dies, and which modules they have
python -m pytest tests/test_lifecycle.py -v

# Baseline controllers
python -m pytest tests/test_controllers.py -v

# Decisions, and survival over hundreds of ticks
python -m pytest tests/test_decisions.py tests/test_survival.py -v

# The examples in this file
python -m pytest tests/test_docs.py -v
```

Tests run in a temporary folder, so they may use the default database path.

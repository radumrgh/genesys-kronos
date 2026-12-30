# Genesys Kronos — Agent Reference

Quick reference for working with agents, their cognitive state, and lifecycle.

---

## AgentState Fields

### Biological
| Field | Range | Description |
|-------|-------|-------------|
| `energy` | 0.0–1.0 | Physical stamina; drains with actions |
| `hunger` | 0.0–1.0 | Food need; increases over time |
| `fatigue` | 0.0–1.0 | Rest need; increases with activity |
| `health` | 0.0–1.0 | Overall vitality; death at ≤0 |
| `fear` | 0.0–1.0 | Threat response from stimuli |
| `calm` | 0.0–1.0 | Inverse of stress |
| `curiosity` | 0.0–1.0 | Drive to explore and experiment |
| `grief` | 0.0–1.0 | Loss of attachment targets |
| `joy` | 0.0–1.0 | Positive emotional state |
| `despair` | 0.0–1.0 | Hopelessness; reduces agency |
| `anger` | 0.0–1.0 | Aggression drive; triggers combat |
| `age` | 0–max_age | Increments every tick |

### Combat & Corruption
| Field | Range | Description |
|-------|-------|-------------|
| `combat_skill` | 0.0–1.0 | Fighting proficiency |
| `violence_tendency` | 0.0–1.0 | Likelihood of initiating combat |
| `corruption_tendency` | 0.0–1.0 | Likelihood of rule-breaking |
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
| `goal_stack` | list[Goal] | Active HTN goals |
| `mental_models` | dict | "I believe that you believe..." structures |
| `beliefs` | list[BeliefRecord] | Learned facts with confidence |
| `rules` | list[RuleRecord] | Induced heuristics |
| `strategy` | str | Current strategy name |
| `lexicon` | dict | Learned word meanings |
| `controller_type` | str | Decision architecture: `cognitive`, `random`, `greedy`, `oracle`, `homebody` |

### Phase 20-50 Extensions
| Field | Type | Description |
|-------|------|-------------|
| `metacognitive_monitor` | MetacognitiveMonitor | Tracks strategy performance, switches controllers |
| `redstone_learner` | RedstoneLearner | Observed circuit patterns with confidence |
| `narrative_self` | NarrativeSelf | Ego identity, success magnification, and resonance filter |
| `myth_engine` | MythEngine | Subscribed collective legends and ritual history |
| `is_in_crisis` | bool | True if ego shattered; triggers narrative collapse |
| `narrative_death` | bool | Final stage of crisis; complete loss of agency |
| `autonomous_curriculum` | AutonomousCurriculum | Self-assessed knowledge gaps and learning sequences |
| `coalition_negotiator` | CoalitionNegotiator | (Engine-level) Alliance negotiation and defection detection |
| `cultural_revolution` | CulturalRevolutionEngine | (Engine-level) Norm conflict → upheaval → new norm synthesis |

---

## Controller Types

| Type | When to Use | Implementation |
|------|-------------|----------------|
| `cognitive` | Default | HTNPlanner + UtilityDecisionEngine + BeliefEngine |
| `random` | Baseline | Uniform random valid action |
| `greedy` | Baseline | Always address most urgent need |
| `oracle` | Baseline | Reads true resource levels and acts early; not a proven upper bound |
| `homebody` | Baseline | Eats, rests, gathers food until stocked |

`mbrl` cannot run in the engine and raises an error when selected.

Switching: `MetacognitiveMonitor` is biased by `ego_strength`. High-ego agents persist longer in failing strategies (Phase 48).

---

## Agent Lifecycle

```
Spawn (factory.py)
  → Biological drift (hunger+, energy-)
  → Sensory perception (5×5 grid + 11×11 CNN)
  → Goal generation (HTN + intrinsic goals + myth sync)
  → Planning & action (controller-dependent; goal locking if ego high)
  → Learning recording (NFM, MBRL, causal, metacognition, narrative)
  → Reflection (belief revision, myth defense, semantic consolidation, macro promotion)
  → Reproduction (if conditions met)
  → Crisis Detection (ego collapse check)
  → Death (health ≤ 0 or age ≥ max_age or narrative_death)
```

---

## Key Files

| File | Purpose |
|------|---------|
| `agents/models.py` | `AgentState` dataclass + serialization |
| `agents/factory.py` | `create_initial_agents()` |
| `agents/social_network.py` | `SocialNetworkGraph` — PageRank, communities |
| `cognition/metacognition.py` | `MetacognitiveMonitor`, `StrategySwitcher` |
| `cognition/narrative_identity.py`| `NarrativeSelf`, `IdentityInfluence`, Crisis logic |
| `cognition/cultural_evolution.py`| `MythEngine`, `NormsEngine`, `CulturalRevolutionEngine`, rituals |
| `cognition/coalition.py` | `CoalitionNegotiator` — alliance negotiation, defection detection |
| `cognition/curriculum.py` | `AutonomousCurriculum` — gap assessment, learning plans |
| `cognition/transfer.py` | `AgentCognitiveState` — extract/restore |

---

## Common Operations

### Query Identity Traits
```python
traits = agent.narrative_self.get_traits()
ego = traits.get("ego_strength", 0.5)
if agent.is_in_crisis:
    print("Agent is paralyzed by existential dread.")
```

### Check Myth Resonance
```python
myth = engine.myth_engine.get_active_myth()
if myth and agent.narrative_self.is_myth_resonant(myth):
    # Apply myth-based biases
    pass
```

### Extract agent cognitive state
```python
from village_sim.cognition.transfer import AgentCognitiveState

cs = AgentCognitiveState.from_agent(agent, engine)
cs.evolved_weights_snapshot       # dict
cs.redstone_patterns_snapshot     # list
cs.performance_snapshot           # dict
```

### Switch controller manually
```python
engine.set_controller("homebody")  # all agents, and everyone who joins later
```

### Access metacognitive status
```python
agent.metacognitive_monitor.strategies  # dict[str, CognitiveStrategy]
agent.metacognitive_monitor.current_strategy  # str
agent.metacognitive_monitor.is_well_calibrated  # bool
```

### Query redstone patterns
```python
agent.redstone_learner.patterns  # dict[str, RedstonePattern]
agent.redstone_learner.query("piston extends")  # list[components]
```

### Access autonomous curriculum
```python
if hasattr(agent, "autonomous_curriculum"):
    objective = agent.autonomous_curriculum.get_next_learning_objective()
    if objective:
        print(f"Next learning goal: {objective.topic} (difficulty={objective.estimated_difficulty})")
```

### Query active alliances
```python
alliances = engine.coalition_negotiator.get_active_alliances_for(agent.agent_id)
for a in alliances:
    print(f"Alliance with {a.members}: trust_pool={a.trust_pool:.2f}")
```

---

## Testing Agents

```bash
# Test metacognition
python -m pytest tests/test_phase20_22.py::TestMetacognition -v

# Test redstone learning
python -m pytest tests/test_phase20_22.py::TestEngineIntegration::test_redstone_pattern_discovery -v

# Test persistence
python -m pytest tests/test_persistence.py -v
```

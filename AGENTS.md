# Genesys World — Agent Reference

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
| `age` | 0–max_age | Increments every tick |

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
| `controller_type` | str | Decision architecture: `cognitive`, `mbrl`, `random`, `greedy`, `oracle` |

### Phase 20+ Extensions
| Field | Type | Description |
|-------|------|-------------|
| `metacognitive_monitor` | MetacognitiveMonitor | Tracks strategy performance, switches controllers |
| `redstone_learner` | RedstoneLearner | Observed circuit patterns with confidence |

---

## Controller Types

| Type | When to Use | Implementation |
|------|-------------|----------------|
| `cognitive` | Default | HTNPlanner + UtilityDecisionEngine + BeliefEngine |
| `mbrl` | Learned planning | Actor-Critic + Neural Forward Model imagination |
| `random` | Baseline | Uniform random valid action |
| `greedy` | Baseline | Always address most urgent need |
| `oracle` | Upper bound | Near-optimal with perfect world knowledge |

Switching: `MetacognitiveMonitor` auto-switches from `cognitive` to `mbrl` when success rate drops.

---

## Agent Lifecycle

```
Spawn (factory.py)
  → Biological drift (hunger+, energy-)
  → Sensory perception (5×5 grid + 11×11 CNN)
  → Goal generation (HTN + intrinsic goals)
  → Planning & action (controller-dependent)
  → Learning recording (NFM, MBRL, causal, metacognition)
  → Reflection (belief revision, macro promotion, self-mod)
  → Reproduction (if conditions met)
  → Death (health ≤ 0 or age ≥ max_age)
```

---

## Key Files

| File | Purpose |
|------|---------|
| `agents/models.py` | `AgentState` dataclass + serialization |
| `agents/factory.py` | `create_initial_agents()` |
| `agents/social_network.py` | `SocialNetworkGraph` — PageRank, communities |
| `cognition/metacognition.py` | `MetacognitiveMonitor`, `StrategySwitcher` |
| `cognition/redstone_learner.py` | `RedstoneLearner` — pattern observation |
| `cognition/transfer.py` | `AgentCognitiveState` — extract/restore |

---

## Common Operations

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
agent.controller_type = "mbrl"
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

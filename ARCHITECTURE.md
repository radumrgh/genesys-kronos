# Genesys Kronos — Architecture

This document describes the system architecture, data flows, module boundaries, and extension patterns of Genesys Kronos.

---

## Design Philosophy

Genesys Kronos is a **hybrid cognitive architecture**: hand-crafted symbolic systems (HTN planning, belief revision, theory of mind) are paired with lightweight learned neural components (forward models, RL planners, meta-learning, causal discovery). The goal is to study how far an explicit multi-agent system can progress toward proto-AGI without relying on LLMs for core reasoning.

Key architectural principles:
- **Modularity**: each cognitive capability is a self-contained module with a clear interface
- **Composability**: agents can switch between decision architectures (`cognitive`, `mbrl`, `random`, `greedy`, `oracle`) via `controller_type`
- **Online Learning**: all neural components train continuously from the agent's own experience
- **Testability**: every module has focused unit tests; integration tests validate tick-level behavior
- **Stable Surface**: external consumers use `village_sim.sdk` — internal refactoring does not break CLI/TUI/Web UI/tests

---

## System Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         Genesys Kronos Stack                                  │
├─────────────────────────────────────────────────────────────────────────────┤
│  Entry Points (CLI / TUI / Web / SDK / Benchmarks)                          │
├─────────────────────────────────────────────────────────────────────────────┤
│  Public SDK (village_sim.sdk)                                               │
│  Simulation | AgentHandle | ConfigBuilder | WorldView | Metrics | Snapshot  │
├─────────────────────────────────────────────────────────────────────────────┤
│                         SimulationEngine                                     │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐                  │
│  │  WorldState │  │  AgentState │  │   MemoryStore       │                  │
│  │  (grid+POIs)│  │  (needs+bio)│  │   (SQLite+Caches)   │                  │
│  └──────┬──────┘  └──────┬──────┘  └─────────────────────┘                  │
│         │                │                                                    │
│  ┌──────▼────────────────▼────────────────────────────────────────────┐     │
│  │              Tick Pipeline (6 phases)                               │     │
│  │  WorldEvent → Political → Social → AgentCognition → Reflection     │     │
│  └─────────────────────────────────────────────────────────────────────┘     │
│         │                                                                     │
│  ┌──────▼──────────────────────────────────────────────────────────────┐    │
│  │              Cognitive Engine Stack                                  │    │
│  │  ┌─────────────┐ ┌─────────────┐ ┌───────────────┐ ┌─────────────┐  │    │
│  │  │ HTN Planner │ │ Utility     │ │ Belief Engine │ │ Attention   │  │    │
│  │  │ + Plan Repair│ │ Decision    │ │ + Rule Inducer│ │ + Cross-Mod │  │    │
│  │  └─────────────┘ └─────────────┘ └───────────────┘ └─────────────┘  │    │
│  │  ┌─────────────┐ ┌─────────────┐ ┌───────────────┐ ┌─────────────┐  │    │
│  │  │ MBRLPlanner │ │ Extended    │ │ CausalEngine  │ │ Counterfact │  │    │
│  │  │ (learned)   │ │ World Model │ │ + Abstraction │ │ Engine      │  │    │
│  │  └─────────────┘ └─────────────┘ └───────────────┘ └─────────────┘  │    │
│  │  ┌─────────────┐ ┌─────────────┐ ┌───────────────┐ ┌─────────────┐  │    │
│  │  │ Deep Meta   │ │ Neural      │ │ Hierarchical  │ │ Global      │  │    │
│  │  │ Learning    │ │ Causal      │ │ Memory        │ │ Workspace   │  │    │
│  │  └─────────────┘ │ Discovery   │ │ + Forgetting  │ └─────────────┘  │    │
│  │                  └─────────────┘ └───────────────┘                  │    │
│  │  ┌─────────────┐ ┌─────────────┐ ┌───────────────┐ ┌─────────────┐  │    │
│  │  │ Social      │ │ Recursive   │ │ Open-Ended    │ │ Structural  │  │    │
│  │  │ Network     │ │ ToM         │ │ Goal Gen      │ │ Analogy     │  │    │
│  │  └─────────────┘ └─────────────┘ └───────────────┘ └─────────────┘  │    │
│  │  ┌─────────────┐ ┌─────────────┐ ┌───────────────┐ ┌─────────────┐  │    │
│  │  │ Self-Mod    │ │ + Safety    │ │ Multi-World   │ │ Visual      │  │    │
│  │  │ + History   │ │ Constraints │ │ Transfer      │ │ Perception  │  │    │
│  │  └─────────────┘ └─────────────┘ └───────────────┘ └─────────────┘  │    │
│  │  ┌─────────────┐ ┌─────────────┐ ┌───────────────┐ ┌─────────────┐  │    │
│  │  │ Narrative   │ │ MythEngine  │ │ Cultural      │ │ Coalition   │  │    │
│  │  │ Self + Crisis│ │ + Evolution │ │ Revolution    │ │ Negotiator  │  │    │
│  │  └─────────────┘ └─────────────┘ └───────────────┘ └─────────────┘  │    │
│  │  ┌─────────────┐ ┌─────────────┐ ┌───────────────┐                  │    │
│  │  │ Experiment  │ │ Autonomous  │ │ Redstone      │                  │    │
│  │  │ Designer    │ │ Curriculum  │ │ Learning      │                  │    │
│  │  └─────────────┘ └─────────────┘ └───────────────┘                  │    │
│  └──────────────────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Data Flows

### Per-Agent Tick Flow

```
AgentCognitionPhase.run(engine)
  └─ for each alive agent:
       ├─ _step_init()        → biology drift, goal lifetime, belief decay
       ├─ _step_perception()  → sensory field (5x5), CNN (11x11), voxel (8³)
       ├─ _step_social_modeling() → ToM, norm violations, ritual sync
       ├─ _step_metacognition()   → strategy evaluation, ego bias
       ├─ _step_planning()        → HTN / utility / MBRL controller selection
       ├─ _step_action_execution()→ ActionHandler.dispatch → world mutation
       ├─ _step_learning()        → NFM, MBRL, causal, experiment recording
       ├─ _step_advanced_cognition() → attention, causal, counterfactual
       └─ _step_curriculum()      → gap assessment, learning objective
```

### Memory Flow

```
Events (episodic)
  → EventRepository (SQLite, LRU cache 512)
  → SemanticConsolidator.apply_forgetting()   [Tier 2: time decay]
  → SemanticConsolidator.consolidate()        [pattern matching]
  → semantic_facts table                       [semantic layer]
  → KnowledgeRepository (rules, candidates)    [procedural layer]
```

### Neural Training Flow (Staggered)

```
PopulationTrainingPhase (every tick)
  ├─ forward_model_manager.train_all()   if tick % 2 == 0
  ├─ mbrl_manager.train_all()            if tick % 3 == 0
  ├─ deep_meta_manager.train_all()       if tick % 5 == 0
  └─ neural_causal_manager.train_all()   if tick % 7 == 0
```

---

## Module Boundaries

### World (`village_sim/world/`)
- **Responsibility**: Spatial grid, locations, resources, pathfinding, physics
- **Key classes**: `WorldState`, `SpatialGrid`, `GridPosition`
- **No dependencies on**: agents, cognition, memory

### Agents (`village_sim/agents/`)
- **Responsibility**: Agent state, factory (birth/reproduction), roles, social network
- **Key classes**: `AgentState`, `Goal`, `SocialNetworkGraph`
- **No dependencies on**: simulation pipeline, specific cognition modules

### Cognition (`village_sim/cognition/`)
- **Responsibility**: All decision-making, learning, reasoning, social modeling
- **Key classes**: `HTNPlanner`, `CausalEngine`, `AttentionEngine`, `NarrativeSelf`, etc.
- **Dependencies**: may read `AgentState` and `WorldState`; must not mutate engine directly

### Memory (`village_sim/memory/`)
- **Responsibility**: Persistence, event storage, knowledge repositories, consolidation
- **Key classes**: `MemoryStore`, `EventRepository`, `KnowledgeRepository`, `SemanticConsolidator`
- **Dependencies**: only SQLite + `MemoryEvent` models

### Simulation (`village_sim/simulation/`)
- **Responsibility**: Orchestration, pipeline phases, action dispatch, metrics, snapshots
- **Key classes**: `SimulationEngine`, `ActionHandler`, `SimulationPhase`
- **Dependencies**: imports and composes all other modules

---

## Extension Patterns

### Adding a New Action Type

1. Add handler in `village_sim/simulation/actions/<action>.py`
2. Register in `ActionHandler.__init__`
3. Add HTN decomposer if goal-driven: `cognition/planning/decomposers/<domain>.py`
4. Add utility scorer if reactive: `cognition/utility.py`
5. Add test in `tests/test_actions.py`

### Adding a New Cognitive Phase

1. Implement method in `AgentCognitionPhase` (e.g., `_step_my_phase`)
2. Call it from `AgentCognitionPhase.run()`
3. Use `hasattr(engine, "my_engine")` guards for optional modules
4. Log with consistent prefix: `"my_phase -> {agent.name} | ..."`

### Adding a New Scenario

1. Define in `village_sim/simulation/scenarios.py`
2. Use `apply_scenario_config(base_config, "my_scenario")`
3. Hook into `SimulationEngine._apply_scenario()` if world setup needed

---

## Performance Characteristics

| Bottleneck | Cost | Mitigation |
|------------|------|------------|
| Per-agent CNN forward (11x11) | ~2ms/agent | Batched evaluation; skipped if `visual_perception_manager` absent |
| Per-agent NFM training | ~5ms/agent | Staggered (every 2 ticks) |
| SQLite writes (per tick) | ~3ms | `persist_interval` config; WAL mode |
| Social network rebuild | ~1ms | Every 20 ticks, not every tick |
| HTN planning | ~0.5ms/agent | Decomposers are pure Python; cached weights |

Comfortable scale: **~20 agents** on a 40×40 grid with all modules enabled.
For larger populations, consider:
- Disabling voxel world (`use_voxel_world=False`)
- Increasing `persist_interval`
- Using `ProcessPoolExecutor` for CNN/NFM phases

---

## Persistence Model

### SQLite Schema (simplified)

```
events              → tick, location, agents_involved, event_type, summary, metadata
agent_state         → tick, agent_id, state_blob (JSON)
beliefs             → agent_id, subject, predicate, object, confidence, source_type
rules               → agent_id, rule_text, confidence, usage_count, status
candidates          → agent_id, candidate_key, rule_text, confidence, status
relationships       → agent_id, target_id, trust, familiarity, resentment, attachment
semantic_facts      → agent_id, subject, predicate, object, confidence, supporting_events
```

### Neural Checkpoints

- Saved to `data/checkpoints/<agent_id>/`
- Files: `forward_model.pt`, `mbrl.pt`, `meta.pt`, `voxel_cnn.pt`
- Managed by `NeuralCheckpointManager`
- Loaded on engine startup if `persist=True`

---

## Security & Safety Notes

- **Self-modification bounds**: `genetic_weights` clamped to `[0.1, 2.0]`
- **Safety layer** (Tier 2): rate limits, rollback on degradation, constitutional rules
- **No external network calls**: all knowledge is generated internally
- **No LLM inference**: all text generation is template-based or symbolic
- **SQLite injection**: all queries use parameterized statements

---

## Version History

| Version | Date | Key Changes |
|---------|------|-------------|
| v0.1 | 2024 | Phases 1–10: basics, neural forward model, MBRL |
| v0.2 | 2024 | Phases 11–22: redstone, cultural evolution, metacognition |
| v0.3 | 2025 | Phases 23–35: multi-world transfer, voxel perception, self-modification |
| v0.4 | 2025 | Phases 36–42: causal reasoning, concept formation, global workspace |
| v0.5 | 2025 | Phases 43–50: narrative identity, crisis, goal locking |
| v0.6 | 2026-04 | Tier 2 & 3: myth evolution, plan repair, coalition, curriculum, revolution + SDK |
| v0.6.1 | 2026-04 | Code audit: 48 bug fixes across agents, cognition, world, memory, crafting, tests |
| v0.6.2 | 2026-04 | Config validation, A* 3D pathfinder, pipeline_debug indentation fix |

# Genesys World — Project Architecture

This document describes the high-level architecture, data flows, and module boundaries of the Genesys World simulation.

## Design Philosophy

Genesys World is built as a **hybrid cognitive architecture**: hand-crafted symbolic systems (HTN planning, belief revision, theory of mind) are paired with lightweight learned neural components (forward models, RL planners, meta-learning, causal discovery). The goal is to study how far an explicit multi-agent system can progress toward proto-AGI without relying on LLMs for core reasoning.

Key architectural principles:
- **Modularity**: each cognitive capability is a self-contained module with a clear interface
- **Composability**: agents can switch between decision architectures (`cognitive`, `mbrl`, `random`, `greedy`, `oracle`) via `controller_type`
- **Online Learning**: all neural components train continuously from the agent's own experience
- **Testability**: every module has focused unit tests; integration tests validate tick-level behavior

---

## System Overview

```
┌─────────────────────────────────────────────────────────────┐
│                     SimulationEngine                        │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐  │
│  │  WorldState │  │  AgentState │  │   MemoryStore       │  │
│  │  (grid+POIs)│  │  (needs+bio)│  │   (SQLite+Caches)   │  │
│  └──────┬──────┘  └──────┬──────┘  └─────────────────────┘  │
│         │                │                                   │
│  ┌──────▼────────────────▼─────────────────────────────┐    │
│  │              Tick Pipeline (6 phases)                │    │
│  │  WorldEvent → Political → Social → AgentCognition   │    │
│  │  → Reflection → Biological                           │    │
│  └─────────────────────────────────────────────────────┘    │
│         │                                                   │
│  ┌──────▼──────────────────────────────────────────────┐   │
│  │              Cognitive Engine Stack                  │   │
│  │  ┌─────────────┐ ┌─────────────┐ ┌───────────────┐  │   │
│  │  │ HTN Planner │ │ Utility     │ │ Belief Engine │  │   │
│  │  │ (symbolic)  │ │ Decision    │ │ + Rule Inducer│  │   │
│  │  └─────────────┘ └─────────────┘ └───────────────┘  │   │
│  │  ┌─────────────┐ ┌─────────────┐ ┌───────────────┐  │   │
│  │  │ MBRLPlanner │ │ Neural      │ │ Hierarchical  │  │   │
│  │  │ (learned)   │ │ Forward     │ │ Memory        │  │   │
│  │  └─────────────┘ │ Model       │ └───────────────┘  │   │
│  │                  └─────────────┘                     │   │
│  │  ┌─────────────┐ ┌─────────────┐ ┌───────────────┐  │   │
│  │  │ Deep Meta   │ │ Neural      │ │ Sensory Field │  │   │
│  │  │ Learning    │ │ Causal      │ │ Generator     │  │   │
│  │  └─────────────┘ │ Discovery   │ └───────────────┘  │   │
│  │                  └─────────────┘                     │   │
│  │  ┌─────────────┐ ┌─────────────┐ ┌───────────────┐  │   │
│  │  │ Social      │ │ Recursive   │ │ Open-Ended    │  │   │
│  │  │ Network     │ │ ToM         │ │ Goal Gen      │  │   │
│  │  └─────────────┘ └─────────────┘ └───────────────┘  │   │
│  │  ┌─────────────┐ ┌─────────────┐                     │   │
│  │  │ Self        │ │ Multi-World │                     │   │
│  │  │ Modification│ │ Transfer    │                     │   │
│  │  └─────────────┘ └─────────────┘                     │   │
│  │  ┌─────────────┐ ┌─────────────┐ ┌───────────────┐  │   │
│  │  │ Visual      │ │ Continuous  │ │ Knowledge     │  │   │
│  │  │ Perception  │ │ Actions     │ │ Base + Tools  │  │   │
│  │  └─────────────┘ └─────────────┘ └───────────────┘  │   │
│  │  ┌─────────────┐ ┌─────────────┐                     │   │
│  │  │ 3D Voxel    │ │ Complex     │                     │   │
│  │  │ World       │ │ Crafting    │                     │   │
│  │  └─────────────┘ └─────────────┘                     │   │
│  └──────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

---

## Core Data Models

### WorldState

Immutable-ish (rebuilds indexes on mutation) world container:
- `width`, `height`: grid dimensions
- `locations`: dict of `LocationArea` keyed by name
- `resource_levels`: current resource availability per location
- `active_stimuli`: list of `WorldStimulus` with expiration
- `_stimuli_grid`: lazy `SpatialGrid` for O(1) radius queries
- `_position_to_location_key`: reverse index for fast location lookup

### AgentState

Mutable dataclass representing a single agent:
- **Biological**: `hunger`, `fatigue`, `energy`, `health`, `fear`, `calm`, `curiosity`, `age`
- **Social**: `trust`, `familiarity`, `resentment`, `attachment` (per-agent maps)
- **Cognitive**: `goal_stack`, `beliefs`, `rules`, `mental_models`, `strategy`
- **Epistemic**: `lexicon`, `manuscripts`, `artifacts`, `experiences`
- **Phase 1–3 additions**: `controller_type`, `discovered_macros`, `recent_primitive_actions`
- **Phase 4–5 additions**: `intrinsic_goals` (self-generated), `cognitive_state_archive` (for transfer)
- **Phase 6 additions**: `use_continuous_movement` (physics-based locomotion), `physics_body` (`PhysicsBody` instance), `visual_features` (64-dim CNN output)
- **Perception**: `sensory_field` (attached each tick by `SensoryFieldGenerator`), `visual_features` (attached by `VisualPerception`)

### MemoryStore

SQLite-backed persistence layer with in-memory caches:
- `events`: `EventRepository` with `deque` cache (512 recent)
- `knowledge`: `KnowledgeRepository` for beliefs, rules, candidates
- `state`: `StateRepository` for world/agent serialization
- `hierarchical`: `HierarchicalMemory` facade (Phase 1)

---

## Tick Pipeline

The simulation advances one tick at a time through 6 phases. Each phase is a class implementing `SimulationPhase.run(engine)`.

### 1. WorldEventPhase
- Generates environmental stimuli (`noise`, `resource_shortage`, `weather_change`)
- Updates world resources (continuous regeneration)
- Decays expired stimuli

### 2. PoliticalPhase
- Handles elder election when the current elder dies or abdicates
- Updates village-level political state

### 3. SocialSystemsPhase
- Propagates rumors between agents
- Updates trust and reputation views
- Processes social exchanges (gifts, insults)

### 4. AgentCognitionPhase (the heaviest phase)
For each alive agent, in order:
1. **Biological drift** — apply passive hunger/fatigue/energy changes
2. **Belief decay** — reduce confidence of old beliefs
3. **Sensory Field generation** (Phase 2) — build 5×5 perception grid
4. **Visual Perception** (Phase 6) — render local 11×11 view and encode with CNN (every tick)
5. **Social modeling** — update Theory of Mind for nearby agents
6. **Meta-cognition** — strategy evaluation (every 5 ticks)
7. **Deep Meta-Learning** (Phase 3) — modulate genetic weights from context (every 10 ticks)
8. **Recursive ToM** (Phase 4) — simulate alliances and update mental models (every 15 ticks)
9. **Open-Ended Goal Generation** (Phase 5) — spawn intrinsic goals from info/competence/social signals
10. **Tool Use** (Phase 7) — generate and execute tool-call sequences (every 20 ticks)
11. **Reputation update** (every 10 ticks)
12. **Planning & Action** — depending on `controller_type`:
    - `continuous` (Phase 6): `ContinuousActionSpace.choose_action()` outputs force vector
    - `mbrl`: `MBRLPlanner.choose_action()` via imagination + policy network
    - `cognitive`: `HTNPlanner.get_next_action()` with utility override
    - baseline: `RandomController`, `GreedyController`, or `OracleController`
13. **Action execution** — `ActionHandler.execute()` for discrete; `ContinuousMovement.apply_action()` for continuous
10. **Learning recording** (all controller types):
    - Neural Forward Model: record (state_before, state_after, action, location)
    - MBRL: record (state_vec, action, reward) for Actor-Critic training
    - Neural Causal: record (state_before_vec, state_delta) for GNN training
    - Action Invention: record (primitive, outcome_score) for macro discovery
12. **Goal sync** — update UI-visible goal labels
13. **Evolution** — `EvolutionEngine.reflect_and_evolve()`
14. **Meta-learning** (legacy) — `SGDClassifier` weight adjustment
15. **Curiosity** — hypothesis testing every 10 ticks if curiosity > 0.5
16. **Causal/Counterfactual** — record outcomes and generate explanations
17. **Self-monitoring** — record action success and generate inner commentary

### 5. ReflectionPhase
- Runs `PatternReflector` for belief dissonance and long-term adaptation
- **Semantic consolidation** (Phase 1): extract facts from recent events
- **Macro-action promotion** (Phase 2): promote repeated sequences to `MacroAction`
- **Social network rebuild** (Phase 4): reconstruct graph from agent relationships (every 20 ticks)
- **Self-modification** (Phase 5): adjust cognitive weights based on recent performance (every 25 ticks)
- **Democratic voting** (Phase 5): vote on proposed rule changes (every 100 ticks)

### 6. BiologicalPhase
- Kept as a boundary; most biology happens in AgentCognitionPhase

### Post-phase training (end of AgentCognitionPhase)
- **Neural Forward Model**: mini-batch SGD step for all agents
- **MBRL Planner**: Actor-Critic update for all agents with ≥15 transitions
- **Deep Meta-Learning**: context-modulation network training
- **Neural Causal Discovery**: GNN adjacency training with sparsity penalty

---

## Cognitive Modules

### HTNPlanner (Symbolic)
- Hierarchical Task Network with root goal `survive`
- Subgoals: `get_food`, `rest`, `socialize`, `experiment`, `pray`, `compound_form_family`
- Interrupts long-term plans when biological needs become critical
- Decomposes goals into primitive actions with metadata traces

### UtilityDecisionEngine (Symbolic)
- Scores all available actions against agent needs
- Critical thresholds produce sharply increasing urgency
- Reactive override can veto planned actions when local signals are salient

### MBRLPlanner (Learned, Phase 3)
- **StateEncoder**: 124-dim fixed vector from agent state + sensory field + beliefs + location
- **PolicyNetwork**: MLP → softmax over 8 discrete actions
- **ValueNetwork**: MLP → scalar return estimate
- **Imagination**: when NFM is warm, simulates 3-step rollouts for each action
- **Training**: Actor-Critic with discounted returns, updates every 20 transitions

### NeuralForwardModel (Learned, Phase 1)
- Small MLP (input → 64 → 32 → 7 outputs)
- Predicts deltas for: hunger, energy, fatigue, health, fear, calm, curiosity
- Input: state features + action one-hot + location one-hot
- Training: mini-batch Adam from replay buffer (max 512, batch 32)

### HierarchicalMemory (Phase 1)
- **Episodic**: raw `MemoryEvent` records from SQLite
- **Semantic**: `SemanticConsolidator` extracts facts via pattern matching (e.g., 3+ `noise_in_forest` → `"forest is dangerous"`)
- **Procedural**: validated rules from the rules table

### SensoryFieldGenerator (Phase 2)
- Builds a `5×5` grid centered on agent position
- Each cell: terrain code, agent presence, stimulus intensity, resource level
- Flattened to 100-dim vector for neural consumption

### ActionInventionTracker (Phase 2)
- Sliding window of last 20 primitive actions
- Non-overlapping scan for repeated sequences of length 3–5
- Promotion threshold: ≥3 repetitions with avg outcome score >0.15
- Max 8 macro-actions per agent

### AStarPathfinder (Phase 2)
- Standard A* on 4-connected grid
- Obstacles: quarry border cells
- Danger cost: beliefs about "dangerous" cells multiply edge cost by up to 4×
- Goal tolerance: allows reaching target inside obstacle zones

### DeepMetaLearner (Phase 3)
- `_ContextEmbeddingNet`: MLP(6 → 32 → 7, sigmoid)
- Input context: is_night, population, avg_hunger, avg_energy, field_resource, forest_resource
- Output: 7 modulation weights for genetic traits
- Training: online supervised learning from (context, observed_weights) pairs

### NeuralCausalDiscovery (Phase 3)
- `_CausalGNN`: vectorized graph neural network
- Nodes: 7 biological variables
- Edges: learned soft adjacency matrix via attention
- Message passing: weighted aggregation of neighbor messages
- Training: MSE on predicted deltas + sparsity penalty on adjacency

---

## Action System

Actions are implemented as handler functions in `village_sim/simulation/actions/`:
- `move`: A* pathfinding with danger beliefs (replaced Manhattan stepping)
- `eat`, `rest`, `gather`: standard resource/need interactions
- `talk`, `trade`: social actions with token-based language
- `investigate`, `experiment`: curiosity-driven discovery
- `craft`, `build`: recipe-based production (v10)
- `write`, `read`: manuscript creation and consumption
- `tax`, `enforce`, `welfare`: political actions (v10)
- `pray`, `reproduce`: ritual and family formation

Each handler receives `(ActionHandler, AgentState, ActionProposal)` and returns a log line string.

---

## Benchmarking

Two benchmark modes:
1. **Standard benchmark** (`run_benchmark.py`): runs cognitive agents across scenarios C, E, F, G with multiple seeds
2. **Baseline comparison** (`run_baseline_comparison()`): runs the same scenarios with `cognitive`, `random`, `greedy`, and `oracle` controllers for head-to-head comparison

Metrics collected:
- `survival_rate`
- `rule_influence_rate`
- `curiosity_precision`
- `goal_churn_rate`
- `plan_success_rate`

---

## Module Dependencies

```
engine.py
├── world/
│   ├── models.py          # WorldState, LocationArea, GridPosition
│   ├── generator.py       # Procedural world builder
│   ├── pathfinding.py     # AStarPathfinder
│   └── physics.py         # PhysicsBody + ContinuousMovement (Phase 6)
├── agents/
│   ├── models.py          # AgentState
│   ├── factory.py         # create_initial_agents
│   ├── social_network.py      # SocialNetworkGraph (Phase 4)
│   └── social_network_builder.py # SocialNetworkBuilder (Phase 4)
├── cognition/
│   ├── planner.py         # HTNPlanner
│   ├── utility.py         # UtilityDecisionEngine
│   ├── belief.py          # BeliefRevisionEngine
│   ├── rules.py           # DirectExperienceRuleInducer
│   ├── tom.py             # TheoryOfMind
│   ├── strategy.py        # StrategyManager
│   ├── evolution.py       # EvolutionEngine
│   ├── meta_learning.py   # Legacy SGD meta-learning
│   ├── curiosity.py       # CuriosityEngine
│   ├── experiment.py      # ExperimentEngine
│   ├── attention.py       # AttentionEngine
│   ├── working_memory.py  # WorkingMemoryEngine
│   ├── causal.py          # CausalEngine (symbolic)
│   ├── counterfactual.py  # CounterfactualEngine
│   ├── self_monitoring.py # SelfMonitoringEngine
│   ├── analogical.py      # AnalogyEngine
│   ├── forward_model.py   # NeuralForwardModel (Phase 1)
│   ├── perception.py      # SensoryFieldGenerator (Phase 2)
│   ├── action_invention.py# ActionInventionTracker (Phase 2)
│   ├── mbrl_planner.py    # MBRLPlanner (Phase 3)
│   ├── deep_meta_learning.py # DeepMetaLearner (Phase 3)
│   ├── neural_causal.py   # NeuralCausalDiscovery (Phase 3)
│   ├── recursive_tom.py   # RecursiveTheoryOfMind (Phase 4)
│   ├── goal_generation.py # OpenEndedGoalGenerator (Phase 5)
│   ├── self_modification.py # SelfModifier (Phase 5)
│   ├── transfer.py        # MultiWorldTransfer (Phase 5)
│   ├── visual_perception.py # VisualRenderer + VisualPerception CNN (Phase 6)
│   ├── continuous_actions.py # ContinuousActionSpace (Phase 6)
│   ├── phase7_tools.py    # KnowledgeBase + ToolExecutor + ProgramGenerator (Phase 7)
│   ├── tool_affordances.py # AgentEquipment + EquipmentManager + TOOL_PROPERTIES (Phase 8.6)
│   ├── world_wiki.py      # WorldWiki + WikiEntry curated encyclopedia (Phase 9)
│   ├── symbolic_nl.py     # SymbolicNLGenerator + SimpleNLParser + ParsedIntent (Phase 9.5)
│   ├── voxel_embodiment.py # VoxelEmbodiment: spawn on terrain, harvest, place (Phase 10)
│   ├── mobility.py        # MobilityEngine + ElytraEquipment: swim/climb/glide (Phase 10.5)
│   └── redstone_engine.py # RedstoneEngine + AutomationSystem: circuits + automation (Phase 11)
├── voxel/
│   └── __init__.py        # VoxelWorld + FirstPersonPerception + BlockType (Phase 8)
├── crafting/
│   └── __init__.py        # RecipeDatabase + ToolInventionEngine + CraftingRecipe (Phase 8)
├── world/
│   ├── models.py          # GridPosition, LocationArea, WorldState, WorldStimulus
│   ├── grid.py            # SpatialGrid
│   ├── physics.py         # PhysicsBody + ContinuousMovement
│   ├── pathfinding.py     # AStarPathfinder
│   └── building.py        # BuildingEngine + PlacementValidator + StructureBlueprint (Phase 8.6)
├── memory/
│   ├── store.py           # MemoryStore facade
│   ├── models.py          # MemoryEvent, BeliefRecord, etc.
│   ├── hierarchical_memory.py # SemanticConsolidator (Phase 1)
│   └── repositories/      # SQLite CRUD layers
└── simulation/
    ├── engine.py          # SimulationEngine
    ├── pipeline.py        # Tick phases
    ├── action_handler.py  # Action dispatch
    ├── actions/           # Individual action handlers
    ├── benchmark.py       # Benchmark + baseline comparison
    ├── baselines.py       # Random/Greedy/Oracle controllers (Phase 1)
    └── scenarios.py       # Scenario definitions
```

---

## Persistence & Serialization

### SQLite Schema
- `events`: tick, location, agents_involved, event_type, emotional_intensity, summary, metadata
- `beliefs`: agent_id, subject, predicate, object, confidence, source_type, evidence_count
- `rules`: agent_id, rule_text, condition_json, effect_json, confidence, usage_count, status
- `semantic_facts` (Phase 1): agent_id, subject, predicate, object, confidence, supporting_events
- `village_history`: tick, event_type, summary, importance, metadata

### Snapshots
`SimulationEngine.snapshot()` produces a JSON-serializable dict with:
- Full `WorldState` (locations, resources, stimuli, manuscripts)
- All `AgentState` objects (including Phase 1–3 fields)
- Computed metrics (population, cooperation, innovation indices)

### Save/Load
`SimulationEngine.save()` writes world + agents to SQLite.
`SimulationEngine.load()` restores from the database on init.

---

## Testing Architecture

- **Unit tests**: isolated module tests for each cognitive component
- **Integration tests**: full tick-level tests via `SimulationEngine.step()`
- **Regression tests**: long-run survival (`test_survival.py`) and population stability
- **Phase tests**: `test_phase1.py`, `test_phase2.py`, `test_phase3.py`, `test_phase3_meta_causal.py`

Test philosophy: mock external state (engine, world, context) and verify behavior invariants.

---

## Performance Considerations

### Hot Paths
1. **Neural training per tick** (NFM, MBRL, GNN): scales with agent count
2. **SQLite writes**: event recording, rule updates, belief persistence
3. **Movement scoring**: location lookups and option generation
4. **A* search**: pathfinding cost grows with obstacle density and map size

### Optimizations Applied
- In-memory event cache (`deque`, 512 items) avoids repeated SQLite reads
- Vectorized GNN message passing (Phase 3) replaced nested Python loops
- Spatial grid (`SpatialGrid`) gives O(1) radius queries for agents and stimuli
- Target cell caching in `WorldState` avoids recomputing nearest cells

### Scalability Limits
- Comfortable up to ~20 agents on a 40×40 grid
- Neural components add 20–40% overhead depending on model warm-up state
- Long runs (>1000 ticks) are feasible but slower due to accumulated SQLite state

---

## Future Architecture (Phase 8+)

### Completed Phases
- **Phase 6** ✅: Visual Perception (CNN on rendered pixels), Continuous Actions (force vectors), Physics Engine (inertia, friction, collision)
- **Phase 7** ✅: Knowledge Base (bag-of-words search), Tool Use (composed tool-call sequences), Program Generation (need-based templates)
- **Phase 8** ✅: 3D Voxel World (32 block types, procedural terrain, first-person raycast perception), Complex Crafting + Tool Invention (120+ recipes with discovery mechanics)
- **Phase 8.5** ✅: 3D Foundation — GridPosition z, PhysicsBody gravity, 5D continuous actions, jump mechanics, 3D SpatialGrid
- **Phase 8.6** ✅: Tool Affordances + Building — equipped tools modify harvesting speed, durability/ breakage, armor defense; agents place blocks to build houses, farms, furnaces, towers with real gameplay effects
- **Phase 9** ✅: World Wiki — curated 20+ entry encyclopedia with biomes, blocks, recipes, survival tips; no internet required
- **Phase 9.5** ✅: Symbolic Natural Language — template-based English generation and regex parsing for trade, alliance, observation, inventory; no LLMs
- **Phase 10** ✅: True Embodiment — agents spawn on terrain, harvest blocks with tools, place blocks, fully integrated in engine
- **Phase 10.5** ✅: Advanced Mobility — swimming buoyancy, ladder/vine climbing, elytra gliding
- **Phase 11** ✅: Redstone Logic — circuit simulation (torch, repeater, observer), automation (hopper, dispenser, piston)

### Phase 12: Internet & Multi-Modal Grounding
- **Real API tool use**: query Wikipedia, weather, maps
- **Multi-modal perception**: audio + text + image together
- **Real-world data**: learn from internet-scale knowledge

---

## License

MIT

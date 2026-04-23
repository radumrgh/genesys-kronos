# Genesys World Technical Notes

This document captures the current architecture, execution model, and engineering constraints behind the Genesys World simulation.

## Version Context

- `v11.0`: Proto-AGI Phases 10–11 Complete — True Embodiment (agents spawn on voxel terrain, harvest blocks with tool multipliers, place blocks), Advanced Mobility (swimming buoyancy, ladder/vine climbing, elytra gliding), Redstone Logic (circuit simulation with torch/repeater/observer, automation via hopper/dispenser/piston). All 259 tests passing.
- `v10.9`: Proto-AGI Phases 8.5–9.5 Complete — 3D Foundation (GridPosition z, PhysicsBody gravity, 5D continuous actions, jump), Tool Affordances (durability, harvest multipliers, armor defense), Building System (house/farm/furnace/tower detection + effects), World Wiki (curated 20+ entry encyclopedia), Symbolic NL (template-based generation + parsing, no LLMs). All 235 tests passing.
- `v10.8`: Proto-AGI Phase 8 Complete — Added 3D Voxel World (Minecraft-like block environment with first-person raycast perception, procedural terrain, 19 block types) and Complex Crafting + Tool Invention (120+ recipes with discovery mechanics, experimentation engine). All 173 tests passing.
- `v10.7`: Proto-AGI Phases 1–7 Complete — All roadmap phases implemented: Neural Forward Model, Hierarchical Memory, Sensory Perception, Action Invention, A* Pathfinding, Model-Based RL Planner, Deep Meta-Learning, Neural Causal Discovery, Social Network Graph, Recursive ToM, Open-Ended Goal Generation, Self-Modification, Multi-World Transfer, Visual Perception, Continuous Actions, Physics Engine, Knowledge Base, Tool Use, Program Generation.
- `v10.1`: Technocracy & Industrialization - recipe-based crafting, Archive infrastructure, and public works.
- `v9`: Modern state - dynamic succession, diverse naming, and stable reproduction gating.
- `v8.1`: Meta-learning uses a real online classifier (`SGDClassifier`).
- Current stability pass: survival-first reproduction gating, guaranteed core POIs on compact procedural maps, and Level 11 cognitive stack integration.

## System Architecture

The simulation engine coordinates a modular per-tick pipeline.

### Tick Phases

| Phase | Purpose |
|------|---------|
| `WorldEventPhase` | Generates environmental stimuli and world pressure |
| `PoliticalPhase` | Handles elder election and village-level status updates |
| `SocialSystemsPhase` | Updates rumors, trust, rules, and social exchanges |
| `AgentCognitionPhase` | Runs planning, decision selection, execution, and learning |
| `ReflectionPhase` | Processes beliefs, dissonance, semantic consolidation, macro-action promotion |
| `BiologicalPhase` | Kept as a phase boundary, although most survival logic lives elsewhere |

### Persistence

The simulation persists into SQLite through `memory/store.py`.

Primary record types:

- `beliefs`
- `rules`
- `relationships`
- `events`
- `semantic_facts` (Phase 1 — extracted via `SemanticConsolidator`)
- serialized world and agent state

## Cognitive Stack

### Utility Layer

`UtilityDecisionEngine` scores actions against immediate needs such as hunger, fatigue, fear, and social pressure. Critical values produce sharply increasing urgency so survival behavior can override softer goals.

### HTN Planner

`HTNPlanner` builds a root `survive` goal and adds weighted siblings such as:

```text
survive
|- get_food
|- rest
|- socialize
|- experiment
|- pray
`- compound_form_family
```

Important planner properties:

- high hunger, fatigue, or low energy can interrupt longer-term plans
- reproduction urgency scales with population pressure instead of a hard tier switch
- reproduction is suppressed when survival pressure is critical
- goal decomposition tracks reasoning depth and chain information

### Model-Based RL Planner (Phase 3)

`MBRLPlanner` replaces or augments the HTN planner when `controller_type == "mbrl"`.

Architecture:
- **StateEncoder**: 124-dim vector (biological 7, social aggregates 3, sensory field 100, belief summary 4, location one-hot 10)
- **PolicyNetwork**: MLP → softmax over 8 actions
- **ValueNetwork**: MLP → scalar expected return
- **Imagination**: when the Neural Forward Model is warm, the planner simulates each action for 3 steps and picks the one with the best imagined return (immediate reward + γ × value(next_state))
- **Training**: Actor-Critic updates every 20 transitions using discounted returns

### Neural Forward Model (Phase 1)

Each agent owns a small online MLP (`NeuralForwardModel`) that predicts state deltas:
- Input: state vector (hunger, fatigue, energy, health, fear, calm, curiosity, age, is_night) + action one-hot + location one-hot
- Output: predicted deltas for the 7 biological variables
- Training: mini-batch SGD from a replay buffer of 512 experiences, with 10-step warmup

### Hierarchical Memory (Phase 1)

Three-tier system managed by `HierarchicalMemory`:

1. **Episodic**: raw `MemoryEvent` records from the SQLite events table (last 100)
2. **Semantic**: `SemanticConsolidator` extracts facts from patterns (e.g., 5× `noise_in_forest` → `"forest is dangerous"`). Stored in `semantic_facts` table with confidence and supporting-event counts.
3. **Procedural**: validated `RuleRecord` heuristics from the existing rules table

### Sensory Perception (Phase 2)

`SensoryFieldGenerator` produces a `5×5` local grid for each agent every tick:
- Terrain code (0–9 for location types)
- Agent presence (0.0 or 1.0)
- Stimulus intensity (max intensity at cell)
- Resource level (normalized)

The grid is flattened to a 100-dim vector and consumed by the MBRL state encoder.

### Action Invention (Phase 2)

`ActionInventionTracker` scans an agent's recent primitive action history (non-overlapping windows) for repeated sequences of length ≥3. If a sequence repeats ≥3 times with average outcome score >0.15, it is promoted to a `MacroAction` and stored in `agent.discovered_macros`.

### Pathfinding (Phase 2)

`AStarPathfinder` replaces the old Manhattan `step_toward()`:
- 4-directional grid search with Manhattan heuristic
- Obstacles: quarry border cells treated as impassable
- Danger beliefs: cells labeled "dangerous" or "scarcity" in the agent's beliefs receive up to 4× path cost
- Goal tolerance: allows reaching a cell even if it is inside an obstacle zone

### Deep Meta-Learning (Phase 3)

`DeepMetaLearner` replaces the old SGD-based meta-learning:
- `_ContextEmbeddingNet`: MLP(6 → 32 → 7, sigmoid) maps world context to modulation weights
- Context features: is_night, alive_count/20, avg_hunger, avg_energy, resource_field/2, resource_forest/2.5
- Every 10 ticks, each agent's `genetic_weights` are nudged toward the predicted modulation
- Trained online by recording (context, observed_best_weights) pairs

### Neural Causal Discovery (Phase 3)

`NeuralCausalDiscovery` learns causal graphs over state variables:
- Nodes: 7 biological variables (hunger, fatigue, energy, health, fear, calm, curiosity)
- `_CausalGNN`: vectorized GNN with learned soft adjacency matrix
- Forward pass: node embeddings + attention-based adjacency → message passing → delta prediction
- Sparsity penalty (0.01) encourages interpretable edge structures
- Every tick, the top learned causal edges are logged to the simulation output

### Social Network Graph (Phase 4)

`SocialNetworkGraph` maintains a dynamic directed graph of agent relationships:
- **PageRank reputation**: weighted propagation of trust/attachment scores across the network
- **Community detection**: label propagation algorithm groups agents into clans/alliances
- **Clustering coefficient**: local measure of how tightly knit an agent's neighborhood is
- Rebuilt every 20 ticks from agent trust, attachment, resentment, and family ties

### Recursive Theory of Mind (Phase 4)

`RecursiveTheoryOfMind` enables strategic social reasoning:
- **Negotiation simulation**: predicts acceptance probability and counter-offers based on trust and goal alignment
- **Deception simulation**: estimates belief adoption vs. detection risk given target's suspicion level
- **Alliance simulation**: evaluates value/risk tradeoffs for forming partnerships
- **Recursive model update**: maintains "I believe that you believe that I..." models from observed actions

### Open-Ended Goal Generation (Phase 5)

`OpenEndedGoalGenerator` produces self-generated intrinsic goals:
- **Information gain**: novelty from diverse events + sensory field variance
- **Competence gain**: macro-action discovery + plan success rate
- **Social connection**: PageRank centrality + community belonging + attachment strength
- Goals override HTN stack when priority > 0.5; expire after 200 ticks

### Self-Modification (Phase 5)

`SelfModifier` enables autonomous cognitive adjustment:
- **Weight adjustment**: genetic_weights nudged based on recent efficiency, plan success, survival
- **Rule proposals**: agents with age > 100 and systematic failures propose village rule changes
- **Democratic voting**: majority vote among agents who experienced similar failures
- Runs every 25 ticks for weight adjustment; every 100 ticks for voting

### Multi-World Transfer (Phase 5)

`MultiWorldTransfer` supports cross-topology agent transplantation:
- `AgentCognitiveState`: serializable snapshot of all neural models, beliefs, rules, mental models
- Extract/restore pipeline preserves learned knowledge across world types (village, island, mountain)
- Evaluation framework measures survival rate in first 500 ticks post-transfer

### Visual Perception (Phase 6)

`VisualPerception` replaces the symbolic SensoryField with raw pixel processing:
- `VisualRenderer`: produces 6-channel tensors (RGB terrain, agents, stimuli, resources)
- `_VisualEncoder`: small CNN (Conv2d → ReLU → MaxPool → AdaptiveAvgPool → Linear) outputs 64-dim features
- Local view: 11×11 patch centered on agent; padding for edge cases
- Training: online MSE loss predicting observed outcomes from rendered views

### Physics Engine (Phase 6)

`PhysicsBody` enables continuous movement:
- Position (x, y) as floats; velocity (vx, vy); acceleration (ax, ay)
- Euler integration with friction (0.85/tick) and speed clamping (max 3.0, min 0.05)
- World boundary collision with bounce damping (0.3)
- `ContinuousMovement.apply_action()`: applies force vectors and integrates physics

### Continuous Action Space (Phase 6)

`ContinuousActionSpace` replaces discrete actions with force vectors:
- Policy network: MLP(128 → 64 → 4, tanh) outputs [fx, fy, interact_gate, rest_gate]
- Agents with `use_continuous_movement=True` receive continuous actions instead of HTN/MBRL
- Pipeline integrates force into `PhysicsBody` and syncs integer `position` for compatibility

### Knowledge Base (Phase 7)

`KnowledgeBase` provides external fact storage:
- Entries stored as (topic, text) pairs
- Query uses bag-of-words overlap: score = |query ∩ entry| / |query ∪ entry|
- Top-k results returned ordered by similarity
- Seeded at init with survival/crafting/social/danger facts

### Tool Use & Program Generation (Phase 7)

`ToolExecutor` and `ProgramGenerator` enable composed tool sequences:
- Tools: `query_kb`, `inspect_inventory`, `check_location`
- `ProgramGenerator.generate()`: selects template based on dominant need (hunger → food query, curiosity → discovery query)
- Executed every 20 ticks in AgentCognitionPhase; results logged

### 3D Voxel World (Phase 8)

`VoxelWorld` replaces the 2D grid with a Minecraft-like block environment:
- **Chunks**: 16³ blocks, sparse allocation via dict of `VoxelChunk`
- **Terrain generation**: procedural grass/dirt/stone layers with random trees (seeded)
- **19 block types**: AIR, DIRT, STONE, GRASS, WOOD, LEAVES, WATER, SAND, ORE_COAL, ORE_IRON, CRAFTING_TABLE, FURNACE, TORCH, DOOR, GLASS, BRICK, WOOL, CACTUS, FLOWER, TALL_GRASS
- **Raycasting**: DDA-style raycast for block interaction and first-person vision
- **First-person perception**: `FirstPersonPerception` casts 8×6 rays across 90° FOV, encodes hit color + distance through a small MLP → 32-dim feature vector

### Complex Crafting + Tool Invention (Phase 8)

`RecipeDatabase` and `ToolInventionEngine` provide open-ended crafting:
- **120+ recipes**: tools, armor, utility blocks, food, redstone components, decorations
- **Discovery mechanics**: recipes start undiscovered; agents must experiment to unlock them
- `can_craft()`: checks inventory + discovery status
- `craft()`: consumes inputs, produces output
- `ToolInventionEngine.try_combine(item_a, item_b, inventory)`: 30% chance to discover a recipe if both items are inputs to an undiscovered recipe
- `suggest_experiment(inventory)`: ranks item pairs by how many undiscovered recipes they could unlock

### Social and Epistemic Systems

- belief revision tracks confidence and evidence sources
- rule induction turns repeated experience into reusable heuristics
- theory of mind models the reliability and reputation of other agents
- trust and attachment influence cooperation, grief, rumor spread, and family formation

### Curiosity and Experimentation

Curiosity forms hypotheses from observations and decides when information gain is worth the cost of acting.

Meta-learning (legacy) uses online classification from `scikit-learn` to estimate whether an action context is likely to succeed and then nudges trait weights accordingly.

### Level 11: Advanced Cognition

- **Attention Engine**: Computes environmental salience to focus processing on the most relevant stimuli.
- **Causal Engine**: Models event outcomes and observes relationships between actions and effects to generate explanations.
- **Counterfactual Engine**: Analyzes failures by considering alternative actions and their potential outcomes ("what-if" scenarios).
- **Working Memory**: Tracks active goals and transient state, clearing expired tasks.
- **Self-Monitoring**: Records action success rates and generates inner commentary on performance.
- **Analogy Engine**: Identifies similarities between novel situations and past experiences.

## World Model

Procedural generation creates a village plus resource POIs.

Core locations guaranteed by the generator:

- `well`
- `tavern`
- `field`
- `forest`
- `quarry`
- `meadow`

On compact maps, large POIs are placed before houses so the resource topology remains valid for downstream systems and tests.

## Simulation Interfaces

### Official Terminal CLI

The packaged terminal dashboard lives in `village_sim/cli_app.py` and is exposed as:

```bash
genesys-world-cli --ticks 200
```

### Web UI Server (API Bridge)

A Flask-based bridge that serves the `web_ui` and provides real-time control over the simulation:

```bash
python server.py
```

Endpoints:
- `GET /api/state`: Returns the current snapshot.
- `POST /api/tick`: Advances the simulation by 1 tick.
- `POST /api/reset`: Resets the world with a chosen scenario.

### Main Runner

Use `main.py` for standard runs:

```bash
python main.py --reset --ticks 200
```

Useful flags:

- `--scenario`
- `--snapshot`
- `--quiet`
- `--benchmark`
- `--disable-reflection`
- `--disable-rumors`
- `--disable-rules`
- `--disable-roles`

### Benchmark Runner

Use `run_benchmark.py` for reproducible scenario batches:

```bash
python run_benchmark.py --ticks 200 --scenarios C,E,F,G
```

Benchmark summaries are written to `data/benchmarks/summary.json` by default.

Baseline comparison (cognitive vs random vs greedy vs oracle):

```python
from village_sim.simulation.benchmark import run_baseline_comparison
from village_sim.config import SimulationConfig
from dataclasses import replace

base = replace(SimulationConfig(), starting_agents=10)
results = run_baseline_comparison(base, ticks=200, seeds=[7, 11, 13])
```

## Verification Status

Current local validation:

- standard suite: `python -m pytest tests -q`
- result: **154 passed**
- Phase-specific suites:
  - `tests/test_phase1.py` — NFM, Hierarchical Memory, Baselines (12 tests)
  - `tests/test_phase2.py` — Sensory Field, Action Invention, A* Pathfinding (13 tests)
  - `tests/test_phase3.py` — MBRL Planner (14 tests)
  - `tests/test_phase3_meta_causal.py` — Deep Meta-Learning & Neural Causal Discovery (12 tests)
  - `tests/test_phase4.py` — Social Network Graph, Recursive ToM (14 tests)
  - `tests/test_phase5.py` — Goal Generation, Self-Modification, Transfer (14 tests)
  - `tests/test_phase6.py` — Visual Perception, Continuous Actions, Physics (5 tests)
  - `tests/test_phase7.py` — Knowledge Base, Tool Use, Program Generation (9 tests)

What the tests currently cover:

- HTN planning and survival interrupts
- utility scoring and action selection
- economy and trading behavior
- language and rumor mechanics
- experiment and crafting flows
- long-run survival and immigration recovery
- neural forward model prediction and training
- hierarchical memory consolidation
- baseline controller behavior
- sensory field generation and flattening
- action invention and macro-action promotion
- A* pathfinding with obstacles and danger costs
- MBRL planner state encoding, imagination, and training
- meta-learning context modulation
- GNN causal graph learning
- social network graph construction, PageRank, community detection
- recursive theory of mind simulation (negotiation, deception, alliance)
- open-ended goal generation from intrinsic motivation
- self-modification weight adjustment and democratic voting
- cognitive state extraction and transfer
- visual renderer channel output shapes and local view cropping
- CNN visual encoder feature vector generation
- physics body position/velocity/acceleration integration
- friction, boundary collision, and speed clamping
- continuous action space policy output shapes
- knowledge base add/query with bag-of-words similarity
- tool executor query_kb, inspect_inventory, unknown tool handling
- program generator hungry/curious/default template selection

`tests/test_survival.py` remains part of the standard suite on purpose. It is the project's current long-run regression check for population stability and collapse recovery.

## Recent Profiling Snapshot

A local `cProfile` run over 200 ticks highlighted the current hotspots after the latest neural stack pass:

- neural training steps (NFM, MBRL, GNN) per tick
- movement option generation and location lookups
- SQLite `execute` volume during writes and rule reads
- rule lookup and belief decay work
- state persistence, especially agent snapshot writes

The last optimization pass vectorized the GNN message-passing loops and moved recent-event reads onto an in-memory cache. That shifted the bottleneck away from recent event fetches and toward neural compute, write-heavy paths, movement scoring, and persistence.

### 3D Foundation (Phase 8.5)

All spatial types now support a z-axis with backward compatibility:
- **GridPosition**: `z=0` default; `distance_to()`, `clamp()`, and `step_toward()` all operate in 3D Manhattan space
- **PhysicsBody**: full `(x, y, z, vx, vy, vz, ax, ay, az)` with per-tick gravity (`GRAVITY = -0.5`) and ground collision
- **SpatialGrid**: buckets keyed by `(x, y, z)`; `query_radius` iterates a 3D Manhattan ball
- **ContinuousActionSpace**: `ACTION_DIM = 5` (`[fx, fy, fz, interact, rest]`); jump impulse when `fz > 0.5` and grounded

### Tool Affordances + Building (Phase 8.6)

`AgentEquipment` manages main-hand tools and four armor slots:
- Tools define `harvest_speed_multiplier` for effective block categories (pickaxe → stone/ore, axe → wood, shovel → dirt/sand)
- Durability depletes with use; tool breaks when durability reaches 0
- Armor provides `defense_bonus` that stacks across helmet/chestplate/leggings/boots

`BuildingEngine` scans voxel regions for connected blocks that match structure blueprints:
- **House**: ≥20 wood/stone/brick blocks → 50% faster fatigue recovery when inside
- **Farm**: ≥10 dirt/grass blocks → passive food generation
- **Furnace room**: ≥8 stone + furnace → smelting speed bonus
- **Crafting room**: ≥8 wood + crafting table → crafting output bonus
- **Tower**: ≥30 stone/brick → extended vision range

`PlacementValidator` ensures agents can only place blocks within reach (Manhattan distance ≤ 2) and have the material in inventory.

### World Wiki (Phase 9)

`WorldWiki` is a curated, structured encyclopedia (no internet required):
- 20+ entries across categories: `biomes`, `blocks`, `recipes`, `survival`, `weather`
- Query uses Jaccard similarity on tokenized text + tags
- Agents can request `random_tip(category)` for exploratory learning

### Symbolic Natural Language (Phase 9.5)

`SymbolicNLGenerator` produces English utterances from template slots:
- Intents: `observation`, `intention`, `request_trade`, `request_alliance`, `offer_help`, `greeting`, `question`, `response_yes/no`, `emote`
- `SimpleNLParser` extracts structured `ParsedIntent` objects from template-based text using regex patterns
- Supports roundtrip: generate → parse → intent (for trade and alliance)

### True Embodiment (Phase 10)

`VoxelEmbodiment` connects agents to the voxel world:
- `spawn_on_terrain(x, z)`: finds highest solid block and places agent on top
- `harvest_at(position, equipment)`: harvests the actual block, applies tool multipliers from `AgentEquipment`, consumes durability
- `place_block(position, block, inventory)`: places a block if position is AIR and agent has material
- `_handle_voxel_gather` in action handler: replaces abstract resource gathering with physical block harvesting when `voxel_world` is present
- Engine init: when `config.use_voxel_world=True`, creates `VoxelWorld` and respawns agents on terrain surface

### Advanced Mobility (Phase 10.5)

`MobilityEngine` modifies `PhysicsBody` behavior based on voxel context:
- **Swimming**: when inside WATER block, buoyancy (`+0.4`) counters gravity, movement is 50% slower, max speed reduced
- **Climbing**: when adjacent to LADDER or VINE blocks, vertical force translates directly to climb speed (no gravity)
- **Elytra Gliding**: when equipped and deployed during fall, gravity reduces to `-0.08` (vs. `-0.5`), horizontal momentum preserved with slight forward boost
- `ElytraEquipment`: tracks elytra durability (432 ticks), deploys only when falling

### Redstone Logic (Phase 11)

`RedstoneEngine` simulates redstone circuits:
- **Two-pass tick**: first computes all component powers, second detects observers
- **Sources**: lever (constant), button/pressure plate (5-tick pulse), redstone torch (inverted — ON when no input)
- **Conductors**: redstone dust propagates with -1 decay per block
- **Repeaters**: amplify back to max power with 1-tick delay
- **Observers**: output max power when any neighbor's power changes between ticks
- **Actuators**: piston extends, dispenser fires, hopper locks when powered > 0

`AutomationSystem` manages item transfer:
- **Hoppers**: transfer 1 item downward per tick when unlocked (unpowered)
- **Dispensers**: eject 1 item when powered

## Current Constraints

- Performance at scale is still limited by cognition-heavy per-agent work, neural training per tick, event creation, and repeated memory queries.
- Neural components add ~20–40% overhead per tick depending on agent count and model warm-up state.
- Seed sensitivity remains noticeable in long runs and benchmark scenarios.
- Browser and Godot interfaces are prototypes and should be treated as consumers around the simulation, not as the core surface area.

## Extending the Project

When adding a new capability:

1. Implement the behavior in `village_sim/cognition/`, `village_sim/simulation/`, or `village_sim/world/`.
2. Wire it into the engine or pipeline in a way that preserves tick order.
3. Add focused tests under `tests/`.
4. Update docs only after the behavior and tests agree.
5. Update `plan.md` if the change advances the proto-AGI roadmap.

# Genesys Kronos — Project Architecture

This document describes the high-level architecture, data flows, and module boundaries of the Genesys Kronos simulation.

## Design Philosophy

Genesys Kronos is built as a **hybrid cognitive architecture**: hand-crafted symbolic systems (HTN planning, belief revision, theory of mind) are paired with lightweight learned neural components (forward models, RL planners, meta-learning, causal discovery). The goal is to study how far an explicit multi-agent system can progress toward proto-AGI without relying on LLMs for core reasoning.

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
│  │  ┌─────────────┐ ┌─────────────┐ ┌───────────────┐  │   │
│  │  │ 3D Voxel    │ │ Complex     │ │ Metacognition │  │   │
│  │  │ World       │ │ Crafting    │ │ + Cultural    │  │   │
│  │  └─────────────┘ └─────────────┘ │   Evolution   │  │   │
│  │  ┌─────────────┐ ┌─────────────┐ └───────────────┘  │   │
│  │  │ Redstone    │ │ Adaptive    │                     │   │
│  │  │ Cooperation │ │ Perception  │                     │   │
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
- **Phase 20 additions**: `metacognitive_monitor` (`MetacognitiveMonitor` instance), `redstone_learner` (`RedstoneLearner` instance)
- **Phase 29 additions**: `norm_violations` (list of broken norm rules), `internalized_norms` (set of adopted norms)
- **Phase 31 additions**: `completed_intrinsic_goals` (list of finished intrinsic goal names for progress feedback)
- **Phase 32 additions**: `causal_dag` (in `CausalEngine` — learned DAG from neural + symbolic links), `_interventional_estimates` (cache for do-calculus estimates)
- **Phase 39 additions**: `tom_manager` (`ToMManager` instance — per-target learned predictors)
- **Phase 43 additions**: `narrative_self` (`NarrativeSelf` instance — ego_strength, agency traits, resonance filter)
- **Phase 44 additions**: `counterfactual_engine` (`CounterfactualEngine` instance — agency attribution)
- **Phase 45 additions**: `norms_engine` (`NormsEngine` instance — taboos and scandal propagation)
- **Phase 46 additions**: `myth_engine` (`MythEngine` instance — collective legends and rituals)
- **Phase 47-49 additions**: Biased `BeliefRevisionEngine`, `MetacognitiveMonitor` sticks, `HTNPlanner` goal locking
- **Phase 50 additions**: `is_in_crisis` (bool), `narrative_death` (bool) — existential collapse flags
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
- **Phase 21**: Observes interactions for norm crystallization (every 10 ticks)
- **Phase 21**: Records lexicon tokens for language drift
- **Phase 23**: Auto-detects and registers cooperative redstone projects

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
  9. **Open-Ended Goal Generation** (Phase 5/31) — spawn intrinsic goals from info/competence/social signals; bridge composable intrinsic goals into HTN stack with dynamic targets
  10. **Tool Use** (Phase 7) — generate and execute tool-call sequences (every 20 ticks)
  11. **Reputation update** (every 10 ticks)
  12. **Adaptive Voxel Perception** (Phase 17) — extract local `8³` volume, train `AdaptiveVoxelCNN` (every 20 ticks when buffer ≥16)
  13. **Redstone Planning** (Phase 18) — inject `build_redstone_circuit` goal if patterns and materials available
  14. **Planning & Action** — depending on `controller_type`:
    - `continuous` (Phase 6): `ContinuousActionSpace.choose_action()` outputs force vector
    - `mbrl`: `MBRLPlanner.choose_action()` via imagination + policy network
    - `cognitive`: `HTNPlanner.get_next_action()` with utility override
    - baseline: `RandomController`, `GreedyController`, or `OracleController`
13. **Action execution** — `ActionHandler.execute()` for discrete; `ContinuousMovement.apply_action()` for continuous
  15. **Learning recording** (all controller types):
    - Neural Forward Model: record (state_before, state_after, action, location)
    - MBRL: record (state_vec, action, reward) for Actor-Critic training
    - Neural Causal: record (state_before_vec, state_delta) for GNN training
    - Action Invention: record (primitive, outcome_score) for macro discovery
    - **Metacognition** (Phase 20): record outcome (success/failure, reward) per strategy
    - **Redstone Learning** (Phase 12/16): observe power transitions, extract patterns
  16. **Goal sync** — update UI-visible goal labels
  17. **Evolution** — `EvolutionEngine.reflect_and_evolve()`
  18. **Meta-learning** (legacy) — `SGDClassifier` weight adjustment
  19. **Curiosity** — hypothesis testing every 10 ticks if curiosity > 0.5
  20. **Causal/Counterfactual** (Phase 28) — record outcomes; `CounterfactualEngine` uses NFM predictions for regret when model is warm
  21. **Self-monitoring** — record action success and generate inner commentary
  22. **Strategy Switching** (Phase 20) — evaluate and switch `controller_type` if underperforming (every 10 ticks)
  23. **Norm enforcement** (Phase 29) — pre-action violation check against `EmergentNormsEngine`; apply fear/calm penalties for norm-breaking actions
  24. **Attention feedback** (Phase 30) — apply relevance feedback to per-agent salience weights based on outcome of attended focus
  25. **Intrinsic goal progress** (Phase 31) — read `completed_intrinsic_goals` from agent and update `OpenEndedGoalGenerator` progress
  26. **Interventional causal recording** (Phase 32) — mark causal observations as interventional when agent pursues "experiment" goals; `CausalEngine` gives 3x weight to interventional evidence
  27. **Belief-conditioned monologue** (Phase 33) — `SelfMonitoringEngine` generates narratives from agent needs, beliefs, goals, social state, and performance trend; pipeline passes `memory_store.list_beliefs()`, `goal_stack`, and `mental_models`
  28. **Self-modification outcome tracking** (Phase 34) — store perf snapshot before adjustment, update `outcome_delta` after 25 ticks for meta-gradient learning
  29. **Token-based talk** (Phase 35) — speaker generates grounded tokens via `CompositionalTokenGenerator.generate_grounded_token()`; listener parses with `TokenParser` and infers beliefs; lexicons expand bidirectionally
   30. **Extended world model recording** (Phase 36) — pipeline enriches state snapshots with terrain type, resource density, nearby agent count, avg trust, inventory size; `ExtendedWorldModel` trains shared encoder + 4 heads with curriculum auto-advance
   31. **Concept formation** (Phase 38) — ingest beliefs into `ConceptFormationEngine` every 50 ticks; formed concepts modulate HTN evaluation
   32. **Learned ToM** (Phase 39) — predict nearby agents' actions with `ToMPredictor`, record outcomes, train online every 10 ticks; surprise triggers attention spike
   33. **Global Workspace** (Phase 40) — decision sources and meta-reasoner submit `CognitiveBid`s; `CoalitionSelector` picks winning coalition; ignition overrides action and generates eureka monologue
   34. **Structural analogy** (Phase 41) — build `RelationalStructure` from beliefs every 50 ticks; attempt cross-domain transfer between agent domains
   35. **Narrative identity** (Phase 42a) — record interpreted events with valence after each action; derive traits (optimist/pessimist/explorer); bias HTN weights via `IdentityInfluence`
   36. **Experiment design** (Phase 42b) — `ExperimentDesigner` creates A/B designs from curiosity hypotheses; runs lifecycle (pending → running → completed); compare outcomes and draft conclusions
   37. **Meta-reasoner bid** (Phase 42c) — `MetaReasoner` classifies problem type, selects strategy, and submits bid to Global Workspace; records strategy outcomes for empirical success rates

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
- **Adaptive VoxelCNN** (Phase 17): online training step when buffer ≥16 samples
- **Redstone Engine** (Phase 11): two-pass power propagation, observer detection
- **Redstone Learner** (Phase 12): pattern extraction from power transitions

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

### MetacognitiveMonitor (Phase 20)
- Tracks decision outcomes per `controller_type`: success count, failure count, avg reward
- Records prediction error from Neural Forward Model
- `should_switch_strategy()`: recommends switch after sustained poor performance
- `StrategySwitcher.apply()`: mutates `agent.controller_type` in-place
- Calibration score: compares success rate vs. average confidence

### RedstoneLearner (Phase 12)
- Observes `prev_power` → `curr_power` transitions per tick
- Extracts causal patterns: input_desc → output_desc with component list
- Confidence increases with repetition; decays with contradictions
- `query(output_desc)` returns component list for circuit design

### RedstoneProjectManager (Phase 16)
- Registers multi-agent projects: pattern_id, components, leader, members
- `assign_roles()`: gatherer/builder/tester via PageRank + inventory
- `record_placement()`: tracks blocks placed per agent
- `check_circuit()`: validates via `RedstoneEngine` power state
- `distribute_reward()`: energy/joy/trust boost on completion

### AdaptiveVoxelCNN (Phase 17)
- Three-headed 3D CNN: features, prediction, value
- `OnlinePerceptionTrainer`: soft target updates, replay buffer
- Trains every 20 ticks when buffer has ≥16 samples
- Per-agent instance managed by `engine.adaptive_perception_manager`

### ConceptFormationEngine (Phase 38)
- Embeds beliefs into deterministic vectors from S/P/O token hashes
- Clusters beliefs by cosine similarity; crystallizes concepts when coherence ≥ threshold
- `ConceptHierarchy` supports subsumption links and pattern matching
- Concepts modulate HTN action evaluation via `_concept_modulation()`

### ToMPredictor / ToMManager (Phase 39)
- Small MLP (12 → 32 → 16 → 4) predicts action distribution: cooperate, compete, ignore, deceive
- Trains online via cross-entropy after every social interaction
- `ToMManager` owns per-target predictors keyed by `target_id`
- Recursive ToM falls back to learned predictions when warm; surprise > 0.6 triggers attention spike

### GlobalWorkspace / CoalitionSelector (Phase 40)
- `CognitiveBid`: module_name, proposed_action, confidence, utility_estimate, urgency
- `CoalitionSelector.select()`: picks top-3 bids from distinct modules with maximal combined score
- `GlobalWorkspace.run_cycle()`: clears blackboard, selects coalition, returns broadcast dict with ignition flag
- Integrated into pipeline after decision resolution; ignition can override action type

### StructuralAnalogyEngine / AlignmentMapper (Phase 41)
- `RelationalStructure`: typed graph of beliefs (nodes = entities, edges = typed relations)
- `AlignmentMapper.align()`: greedy node matching by relation-pattern overlap; scores node coverage + relation preservation
- `cross_domain_transfer()`: projects candidate inferences from source to target when alignment score ≥ 0.4
- Pipeline registers per-agent belief domains and attempts transfers every 50 ticks

### NarrativeSelf / IdentityInfluence (Phase 42a)
- `NarrativeEvent`: tick, event_type, interpretation, emotional_valence (-1 to +1)
- Derives traits from recent 20 events: optimism (mean valence), explorer (type diversity)
- `IdentityInfluence.apply()`: returns curiosity/fear biases based on traits; HTN adds to explore weight

### ExperimentDesigner (Phase 42b)
- `ExperimentalDesign`: hypothesis, variable, condition_a/b, control_variables, steps, status, results
- `design_from_hypothesis()`: naive parsing of "X causes Y" into A/B conditions
- `record_outcome()`: appends scalar dicts per condition; `compare()` averages and computes diffs
- `complete()`: changes status to completed and drafts a conclusion string

### MetaReasoner (Phase 42c)
- `ProblemType` enum: exploitation, exploration, social_dilemma, resource_allocation, causal_discovery
- `classify()`: maps biological + context features to problem type
- `select_strategy()`: picks best strategy per problem type from empirical success rates (with default priors)
- `make_bid()`: produces a `CognitiveBid` for the Global Workspace with recommended strategy and confidence

### LanguageDrift (Phase 21)
- Records token frequency from agent utterances
- Advances generation every 100 ticks
- Replaces rare tokens with drifted variants

### EmergentNormsEngine (Phase 21)
- Observes `(action_type, outcome)` interactions
- Crystallizes norms after 5+ successes on same action
- Tracks violations on conflict outcomes
- `get_active_norms()` returns norms with strength > 0.5

### RitualTransmission (Phase 21)
- Creates rituals with named steps
- Transmits across generations with mutation (swap/duplicate/delete)
- Tracks transmission count per ritual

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

Three benchmark modes:
1. **Standard benchmark** (`run_benchmark.py`): runs cognitive agents across scenarios C, E, F, G with multiple seeds
2. **Baseline comparison** (`run_baseline_comparison()`): runs the same scenarios with `cognitive` and with every baseline (`random`, `greedy`, `oracle`, `homebody`)
3. **Ablation** (`python -m village_sim.simulation.ablation`): paired seeds, bootstrap confidence intervals and the first tick of divergence

Metrics collected:
- `survival_rate` (founders alive / all founders), `births`, `immigrants`
- `wellbeing` (accumulated every tick; dead founders count as 0)
- `rule_influence_rate`
- `curiosity_precision`
- `goal_churn_rate`
- `plan_success_rate`
- **Phase 20-22 additions**:
  - `strategy_switch_rate` — controller switches per living agent and tick
  - `norm_crystallization_count` — emergent norms formed
  - `language_drift_tokens` — tokens that drifted
  - `redstone_patterns_discovered` — learned circuit patterns
  - `metacognitive_calibration_score` — share of agents succeeding at least 15% of the time
  - `cultural_transmission_count` — ritual transmissions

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
│   ├── redstone_engine.py # RedstoneEngine + AutomationSystem: circuits + automation (Phase 11)
│   ├── redstone_learner.py # RedstoneLearner: pattern observation (Phase 12)
│   ├── evolutionary_pressure.py # EvolutionaryPressure + ResourceDepletion (Phase 13)
│   ├── voxel_perception.py # VoxelPerception: 8³ volume extraction (Phase 14)
│   ├── evolutionary_memory.py # EvolutionaryMemory: cross-gen transfer (Phase 15)
│   ├── redstone_cooperation.py # RedstoneProjectManager (Phase 16)
│   ├── adaptive_perception.py # AdaptiveVoxelCNN + OnlinePerceptionTrainer (Phase 17)
│   ├── redstone_planner.py # RedstonePlanner: HTN goal injection (Phase 18)
   │   ├── metacognition.py   # MetacognitiveMonitor + StrategySwitcher (Phase 20)
   │   ├── cultural_evolution.py # LanguageDrift + EmergentNormsEngine + RitualTransmission (Phase 21)
   │   ├── concept_formation.py # ConceptFormationEngine + ConceptHierarchy (Phase 38)
   │   ├── learned_tom.py     # ToMPredictor + ToMManager (Phase 39)
   │   ├── global_workspace.py # GlobalWorkspace + CognitiveBid + CoalitionSelector (Phase 40)
   │   ├── structural_analogy.py # StructuralAnalogyEngine + RelationalStructure + AlignmentMapper (Phase 41)
   │   ├── narrative_identity.py # NarrativeSelf + IdentityInfluence (Phase 42a)
   │   ├── experiment_designer.py # ExperimentDesigner + ExperimentalDesign (Phase 42b)
   │   ├── meta_reasoner.py   # MetaReasoner + ProblemTypeClassifier (Phase 42c)
   │   └── transfer.py        # AgentCognitiveState + MultiWorldTransfer (Phase 5/19)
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
    ├── baselines.py       # random/greedy/oracle/homebody controls
    ├── ablation.py        # Paired experiments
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
- `engine_cognitive_state` (Phase 22): id, payload (JSON snapshot of language_drift, norms, rituals, projects)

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
- **Phase tests**: `test_phase1.py` through `test_phase42.py`
- **Benchmark tests**: `test_benchmark_v2.py`, `test_benchmark_metrics.py`
- **Persistence tests**: `test_persistence.py` (save/load roundtrip)
- **Long integration tests**: `test_integration_long.py` (100–500 ticks, `@pytest.mark.slow`)
- **TUI tests**: `test_tui.py` (command handlers)
- **Web UI tests**: `test_web_ui.py` (snapshot structure)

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

### Completed Phases (1–27)
- **Phase 1–5** ✅: Neural Forward Model, Hierarchical Memory, Sensory Perception, Action Invention, A* Pathfinding, MBRL Planner, Deep Meta-Learning, Neural Causal Discovery, Social Network Graph, Recursive ToM, Open-Ended Goal Generation, Self-Modification, Multi-World Transfer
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
- **Phase 12** ✅: Redstone Learning — causal pattern observation from circuit ticks
- **Phase 13** ✅: Evolutionary Pressure — finite resources, fitness selection, genetic mutation
- **Phase 14** ✅: 3D VoxelCNN Perception — local `8³` volume feature extraction
- **Phase 15** ✅: Evolutionary Memory — cross-generational belief/rule inheritance
- **Phase 16** ✅: Redstone Cooperation — multi-agent projects with role assignment
- **Phase 17** ✅: Adaptive Voxel Perception — online 3D CNN training with soft targets
- **Phase 18** ✅: Redstone Planning — HTN goal injection for learned circuits
- **Phase 19** ✅: Transfer Learning v2 — full cognitive state extraction
- **Phase 20** ✅: Metacognition — strategy switching, confidence calibration, self-modeling
- **Phase 21** ✅: Cultural Evolution — language drift, norm emergence, ritual transmission
- **Phase 22** ✅: Engine Integration — wire modules 16–19 into live engine and pipeline
- **Phase 23** ✅: Multi-Agent Redstone Execution — auto-form cooperative construction projects
- **Phase 24** ✅: Proto-AGI Scorecard v2 — self-modeling + cultural transmission targets
- **Phase 25** ✅: Real-Time UI Extensions — collective mind payload, metacognitive status
- **Phase 26** ✅: Performance Optimizations — configurable checkpointing interval
- **Phase 27** ✅: Interactive TUI — slash commands, live dashboard, benchmark runner
- **Phase 28** ✅: Counterfactual NFM — NFM-driven counterfactual simulation with state snapshots
- **Phase 29** ✅: Norm Enforcement — HTN compliance, pre-action violation penalties, internalization
- **Phase 30** ✅: Learned Attention — per-agent salience weights with relevance feedback
- **Phase 31** ✅: Goal-HTN Bridge — composable intrinsic goals with dynamic targets
- **Phase 32** ✅: Interventional Causal Reasoning — DAG + do-calculus + backdoor criterion
- **Phase 33** ✅: Belief-Conditioned Inner Monologue — template-based self-narrative
- **Phase 34** ✅: Learned Self-Modification — meta-gradient, causal proposals, counterfactual check
- **Phase 35** ✅: Compositional Language + Grounding — type-checked, belief-grounded tokens
- **Phase 36** ✅: Extended World Model — multi-head prediction with curriculum training
- **Phase 37** ✅: Abductive Causal Reasoning — Pearl rung 3 counterfactuals
- **Phase 38** ✅: Emergent Concept Formation — clustering, hierarchy, HTN modulation
- **Phase 39** ✅: Learned Theory of Mind — online MLP predicts other agents' actions
- **Phase 40** ✅: Global Workspace — cognitive coalition arbitration between modules
- **Phase 41** ✅: Structural Analogy — Gentner-like structure mapping + cross-domain transfer
- **Phase 42** ✅: Meta-Reasoning & Experiment Design
- **Phase 43** ✅: Narrative Resonance & Ego Inflation
- **Phase 44** ✅: Causal Counterfactual Imagination & Attribution
- **Phase 45** ✅: Social Norm Propagation & Taboo Formation
- **Phase 46** ✅: Collective Ritual & Myth-making
- **Phase 47** ✅: Cognitive Dissonance & Belief Defense
- **Phase 48** ✅: Metacognitive Strategy Switching (Advanced)
- **Phase 49** ✅: Self-Fulfilling Prophecy & Goal Locking
- **Phase 50** ✅: Emergent Existential Crisis & Narrative Death
- **Phase 51** ✅: Dreaming & Memory Consolidation (Counterfactual replay, emotional healing, dream sharing, and collective unconscious)
- **Phase 52** ✅: Multi-Village Federation, Emergent Grammar, WebSocket Streaming, Multi-threading
- **Phase 53** ✅: Linguistic Recursion, Inter-Village Trade (Caravans), Cognitive Generalization, Cultural Upheaval

### Future Directions
- **Internet grounding**: query real APIs (Wikipedia, weather) for agent knowledge
- **Multi-modal perception**: audio + text + image together
- **Advanced Grammar**: full recursive CFG for complex proto-AGI communication

---

## License

MIT

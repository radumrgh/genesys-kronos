# Genesys Kronos

Genesys Kronos is a multi-agent simulation sandbox focused on emergent behavior from hybrid cognitive systems. The project combines hand-built symbolic architectures (HTN planning, belief revision, theory of mind) with learned neural components (forward models, model-based RL, meta-learning, causal discovery) — without relying on LLMs for core cognition.

## What It Does

- **Agents** manage hunger, fatigue, fear, curiosity, and social needs through a utility engine.
- **HTN Planner** decomposes goals such as `get_food`, `rest`, `socialize`, `experiment`, and `compound_form_family`.
- **Neural Forward Model** (Phase 1): each agent trains an online MLP that predicts state deltas from `(state, action, location)`, enabling imagination-based planning.
- **Hierarchical Memory** (Phase 1): three-tier memory — episodic events, semantic facts extracted via pattern consolidation, and procedural rules.
- **Sensory Field** (Phase 2): agents perceive a raw `5×5` local grid with terrain codes, agent presence, stimulus intensity, and resource levels.
- **Action Invention** (Phase 2): agents discover macro-actions by composing primitive sequences that repeat with success.
- **A* Pathfinding** (Phase 2): obstacle-aware 3D navigation with danger-belief cost weighting, z-axis movement, and configurable max iterations.
- **Model-Based RL Planner** (Phase 3): Actor-Critic network that imagines action outcomes via the forward model and selects the best imagined trajectory.
- **Deep Meta-Learning** (Phase 3): a context-embedding network modulates genetic trait weights from world state (night, population, resources).
- **Neural Causal Discovery** (Phase 3): a GNN learns soft causal graphs over biological variables from observed transitions.
- **Social Network Graph** (Phase 4): PageRank reputation propagation, label-propagation community detection, and dynamic relationship graphs.
- **Recursive Theory of Mind** (Phase 4): depth-2/3 mental simulations for negotiation, deception detection, and alliance evaluation.
- **Open-Ended Goal Generation** (Phase 5): intrinsic motivation from information gain, competence gain, and social connection — agents spawn their own goals.
- **Self-Modification** (Phase 5): agents introspect and adjust cognitive weights; democratic rule proposal and voting.
- **Multi-World Transfer** (Phase 5): extract and restore full cognitive state for transplanting agents across world topologies.
- **Visual Perception** (Phase 6): CNN processes raw rendered pixel input (6-channel: RGB terrain, agents, stimuli, resources) producing 64-dim visual features.
- **Continuous Actions** (Phase 6): policy network outputs force vectors `[fx, fy, interact, rest]` replacing discrete action types with physics-based locomotion.
- **Physics Engine** (Phase 6): `PhysicsBody` with continuous position, velocity, acceleration, friction, and boundary collision.
- **Knowledge Base** (Phase 7): external encyclopedia with bag-of-words similarity search that agents query for informed decisions.
- **Tool Use** (Phase 7): agents compose tool-call sequences (`query_kb`, `inspect_inventory`, `check_location`) into simple programs.
- **3D Voxel World** (Phase 8): Minecraft-like block environment with first-person raycast perception, 19 block types, and procedural terrain generation.
- **Complex Crafting + Tool Invention** (Phase 8): 120+ recipes with discovery mechanics; agents experiment by combining items to unlock new recipes procedurally.
- **3D Foundation** (Phase 8.5): GridPosition with z-axis, PhysicsBody with gravity, 5D continuous action space `[fx, fy, fz, interact, rest]`, 3D SpatialGrid, jump mechanics.
- **Tool Affordances** (Phase 8.6): equipped tools modify agent capabilities — pickaxes mine stone faster, axes chop wood faster, armor provides defense. Durability system with tool breakage.
- **Building System** (Phase 8.6): agents place blocks to construct houses (fatigue recovery), farms (food generation), furnaces (smelting), towers (vision range). BuildingEngine detects structures from connected blocks.
- **World Wiki** (Phase 9): curated in-game encyclopedia with 20+ entries across biomes, blocks, recipes, survival tips, and weather. Agents query for informed decisions without internet access.
- **True Embodiment** (Phase 10): agents spawn on voxel terrain surface, harvest actual blocks with equipped tools (pickaxe → faster stone mining), place blocks to build, fully integrated into `SimulationEngine` via `use_voxel_world` config.
- **Advanced Mobility** (Phase 10.5): swimming with buoyancy physics in water blocks, climbing adjacent ladders/vines, elytra gliding with reduced gravity and forward momentum preservation.
- **Redstone Logic** (Phase 11): circuit simulation engine with power propagation, torch inversion, repeater delay, observer change detection. Automation: hoppers transfer items, dispensers eject, pistons extend when powered.
- **Redstone Learning** (Phase 12): agents observe `RedstoneEngine` ticks and learn causal patterns ("lever ON → piston extends", "torch inverts input"). Patterns accumulate confidence with repetition and can be queried to design new circuits.
- **Evolutionary Pressure** (Phase 13): finite resources, carrying-capacity penalties, fitness-based reproduction selection, genetic mutation of `genetic_weights` in offspring. Open-ended evolution of strategies.
- **Symbolic Natural Language** (Phase 9.5): template-based English generation and parsing for trade proposals, alliance requests, observations, and inventory announcements. No LLMs — pure symbolic NL.
- **3D VoxelCNN Perception** (Phase 14): per-agent 3D CNN processes local `8³` voxel volumes for spatial feature extraction.
- **Evolutionary Memory** (Phase 15): agents inherit learned beliefs, rules, and mental models from parents; cross-generational knowledge accumulation.
- **Redstone Cooperation** (Phase 16): `RedstoneProjectManager` forms multi-agent construction projects with gatherer/builder/tester roles assigned via PageRank and inventory analysis.
- **Adaptive Voxel Perception** (Phase 17): `AdaptiveVoxelCNN` with three heads (features, prediction, value) trains online via `OnlinePerceptionTrainer` with soft target updates.
- **Redstone Planning** (Phase 18): `RedstonePlanner` injects `build_redstone_circuit` goals into HTN stacks when agents have learned patterns and materials.
- **Transfer Learning v2** (Phase 19): `AgentCognitiveState` captures evolved weights, redstone patterns, and performance snapshots for cross-world agent transplantation.
- **Metacognition** (Phase 20): `MetacognitiveMonitor` tracks decision outcomes per strategy, records prediction errors, and auto-switches `controller_type` (cognitive ↔ mbrl ↔ baseline) when performance degrades.
- **Cultural Evolution** (Phase 21): `LanguageDrift` (token usage → generational drift), `EmergentNormsEngine` (norm crystallization from observed interactions), `RitualTransmission` (inter-generational ritual mutation and spread).
- **Engine Integration** (Phase 22): all modules 16–19 wired into `SimulationEngine` and `pipeline.py`; per-agent redstone learners, adaptive perception trainers, and metacognitive monitors run automatically every tick.
- **Multi-Agent Redstone Execution** (Phase 23): `SocialSystemsPhase` auto-detects agents with matching `build_redstone_circuit` goals and registers cooperative `RedstoneProject`s with role assignment.
- **Behaviour checks** (Phase 24): the benchmark reports whether behaviours such as rule use, strategy switching and norm formation occurred in a run. They are not a score of intelligence.
- **Real-Time UI Extensions** (Phase 25): `build_snapshot()` exposes per-agent metacognitive status, redstone patterns, and collective mind state (norms, language drift, rituals, projects). Web UI now shows strategy badges, emergent norms, and the behaviour checks.
- **Performance Optimizations** (Phase 26): configurable `persist_interval` (default 1, can be raised to N) to reduce per-tick SQLite write overhead.
- **Interactive TUI** (Phase 27): terminal UI with slash commands (`/run`, `/runlive`, `/test`, `/benchmark`, `/reset`, `/snapshot`, `/config`, `/help`, `/quit`). Live dashboard updates during simulation.
- **Counterfactual NFM** (Phase 28): `CounterfactualEngine` uses the `NeuralForwardModel` to simulate alternative actions instead of utility proxies. State snapshots are captured before every action and fed into NFM-based regret computation.
- **Norm Enforcement** (Phase 29): crystallized norms now constrain behavior — HTN planner applies compliance bonuses, pipeline applies pre-action violation penalties, and `handle_enforce()` performs graduated sanctions proportional to norm strength. Agents internalize norms via trust-based adoption.
- **Learned Attention** (Phase 30): `AttentionEngine` salience weights become per-agent (initialized from `genetic_weights`) and update via relevance feedback. Integrates `SensoryField` for spatial salience, uses NFM prediction error as a surprise signal, and selects focus via softmax with curiosity-driven temperature.
- **Goal-HTN Bridge** (Phase 31): `IntrinsicGoal` gains composable subgoals (`AND`/`THEN`/`OR`) and dynamic target resolution from context. `OpenEndedGoalGenerator.to_htn_goal()` bridges into `HTNPlanner.submit_intrinsic_goal()`, integrating self-generated goals into the hierarchical stack with progress feedback.
- **Interventional Causal Reasoning** (Phase 32): `CausalEngine` now maintains a `causal_dag` built from `NeuralCausalDiscovery` adjacency + observed links. Supports `do()` operator for intervention simulation (with NFM when warm), interventional flag on observations (3x weight), and simplified backdoor-criterion interventional effect estimation. HTN planner prefers interventional over observational causal bias.
- **Belief-Conditioned Inner Monologue** (Phase 33): `SelfMonitoringEngine.generate_self_commentary()` replaced 3 hardcoded strings with template-based narratives driven by agent state: need state (hunger/fatigue/energy/fear), beliefs (high-confidence world beliefs), goal progress (top of goal_stack), social assessment (attachment/trust), and temporal context (performance trend). Bugfix: missing `return` on "Things didn't go as expected" line.
- **Learned Self-Modification** (Phase 34): `SelfModifier` gains `SelfModificationHistory` for meta-gradient learning (least-squares linear model), counterfactual NFM check before applying adjustments, and causal rule proposals with diverse types (restrict, encourage, conditional, temporal) using `CausalEngine`.
- **Compositional Language + Grounding** (Phase 35): `CompositionalTokenGenerator` adds type signatures (AGENT/LOCATION/RESOURCE/STATE/RELATION) and type-checked composition. Atoms are grounded from agent beliefs, sensory field, and social context. `SymbolicNLGenerator.generate_from_tokens()` composes utterances from lexicon tokens. `TokenParser` parses agent-generated tokens into S/P/O for belief inference. `handle_talk()` now generates grounded tokens, shares them with listener, and creates beliefs from parsed semantics.
- **Extended World Model** (Phase 36): Replaces the `NeuralForwardModel` with `ExtendedWorldModel` — shared encoder + 4 prediction heads (`self_delta`, `terrain_delta`, `agent_delta`, `resource_delta`). Curriculum training auto-advances through phases as each head converges. `imagine_rollout()` supports 5-10 step prediction with uncertainty accumulation. Pipeline enriches state snapshots with terrain type, resource density, nearby agent count, avg trust, and inventory size.
- **Abductive Causal Reasoning** (Phase 37): `CausalEngine` now supports Pearl's rung 3 — `abduct()` infers exogenous noise variables from prediction error, `what_if()` performs full counterfactual queries (abduction → do → prediction), and `deep_regret()` computes utility difference between counterfactual and actual outcomes. `CounterfactualEngine.analyze_failure()` uses deep regret when `CausalEngine` and actual deltas are available.
- **Emergent Concept Formation** (Phase 38): `ConceptFormationEngine` clusters beliefs by cosine similarity on S/P/O embeddings, crystallizes concepts when coherence exceeds threshold, and maintains a hierarchy (e.g., "pericol" subsumes "agent_periculos"). Concepts modulate HTN action evaluation and can be shared via talk.
- **Learned Theory of Mind** (Phase 39): `ToMPredictor` trains a small MLP online to predict another agent's action distribution from relationship state and context. `ToMManager` owns per-target predictors. Recursive ToM falls back to learned predictions when warm. Prediction surprise triggers attention spikes.
- **Global Workspace** (Phase 40): `GlobalWorkspace` with `CognitiveBid` competition and `CoalitionSelector` arbitrates between cognitive modules (HTN, MBRL, meta-reasoner). Winning coalitions broadcast to all modules; strong ignition triggers eureka moments in inner monologue.
- **Structural Analogy** (Phase 41): `StructuralAnalogyEngine` replaces Jaccard overlap with Gentner-like structure mapping. `RelationalStructure` builds typed graphs from beliefs; `AlignmentMapper` finds node-to-node mappings preserving relation topology. Cross-domain transfer projects inferences from source to target.
- **Narrative Identity** (Phase 43): `NarrativeSelf` maintains interpreted events with emotional valence and derives identity traits (ego_strength, agency, optimism) via a resonance filter that magnifies success and dampens failure.
- **Causal Attribution** (Phase 44): `CounterfactualEngine` evaluates agent agency vs environmental luck. Agents internalize success (boost ego) and externalize failure (protect ego) based on causal attribution.
- **Social Taboos** (Phase 45): `NormsEngine` detects violations in others' behavior, forming emotional "Taboos" that heavily penalize actions in the HTN planner. Scandal propagation lowers trust and increases communal fear.
- **Collective Myths** (Phase 46): `MythEngine` crystallizes shared experiences into "The Legend of..." stories. Rituals (synchronized actions) boost myth resonance and population-wide alignment.
- **Cognitive Dissonance** (Phase 47): `BeliefRevisionEngine` detects contradictions between observations and resonant myths. Agents experience stress (fear spikes) and high-ego agents "defend" beliefs by discounting contradictory evidence.
- **Advanced Metacognition** (Phase 48): `MetacognitiveMonitor` is now biased by ego. High-ego agents exhibit "denial bias," requiring significantly more failure to admit a strategy isn't working.
- **Goal Locking** (Phase 49): `HTNPlanner` implements "Self-Fulfilling Prophecies" where agents with high ego and myth-alignment lock their goals, ignoring minor survival signals to persist in their mission.
- **Existential Crisis** (Phase 50): Agents experience "Narrative Death" if their ego is shattered by repeated failures and myth debunking. Triggers extreme withdrawal, panic, and permanent loss of agency.
- **Dreaming & Memory Consolidation** (Phase 51): Agents imagine counterfactual alternative actions using NFM during sleep. Generates intrinsic goals, consolidates emotional trauma (fear/despair reduction), enables morning dream sharing (social bonding), and triggers collective myths from recurring population themes.
- **Federated Architecture** (Phase 52): `FederationBus` enables multi-village simulation with automatic discovery, agent migration, and WebSocket-based real-time state streaming.
- **Recursive Proto-AGI Communication** (Phase 53): `EmergentGrammar` now supports recursive clause composition ("I believe that..."), enabling complex cognitive signaling and linguistic evolution across federated nodes.
- **Inter-Village Trade & Caravans** (Phase 53): Economic scarcity-driven caravans move resources between villages, carrying myths and norms across simulation boundaries.
- **Belief revision** and **rule induction** let agents learn from signals, rumors, and repeated outcomes.
- **Theory of mind**, reputation, and trust shape cooperation and information flow.
- **Manuscripts** and **artifacts** allow cultural knowledge to outlive individual agents.
- **Specialized roles** (Artisan, Scholar, Elder) influence economic and social output.
- **Industrialization v10**: Archive infrastructure, specialized tool crafting, and productivity bonuses.
- **Technocracy v10**: Public works (house building), formalized science via manuscript sharing, and recipe-based crafting.
- **Population collapse recovery** introduces migrants when the village drops below a viable threshold.

### Tier 2 & 3 Enhancements (Post-Phase 50)

- **Myth Evolution** (`MythEngine`): myths mutate over generations, die when prevalence drops to zero, and compete with conflicting myths for population mindshare.
- **Multi-Variable Experiments** (`ExperimentDesigner`): factorial A/B designs with effect-size (Cohen's d) and Welch t-test approximations. Agents remember completed results and can attempt replication.
- **Forgetting Curves** (`SemanticConsolidator`): episodic memories decay exponentially over time; high emotional intensity rescues important events, and semantic consolidation boosts rescued facts.
- **Self-Modification Safety** (`SelfModificationSafety`): rate limits per window, automatic rollback when performance degrades beyond threshold, and constitutional rules that protect core survival traits.
- **Cross-Modal Attention Binding** (`AttentionEngine`): visual, spatial, and social salience signals are fused into a unified saliency map via multiplicative gain when modalities agree.
- **Plan Repair** (`HTNPlanner`): when a plan step fails, the planner attempts targeted repair (alternative routes, fallback locations, substitute actions) instead of regenerating the entire goal stack.
- **Causal Abstraction & Transfer** (`CausalEngine`): agents abstract causal subgraphs into schemas and transfer them to novel domains via structural mapping.
- **Coalition Negotiation** (`CoalitionNegotiator`): agents form explicit alliances with negotiated terms (mutual defense, resource sharing), detect defection, and distribute benefits.
- **Autonomous Curriculum** (`AutonomousCurriculum`): agents identify knowledge gaps from failure patterns, generate structured learning sequences, and track progress toward mastery.
- **Cultural Revolution** (`CulturalRevolutionEngine`): detects norm conflicts, triggers upheaval periods, and synthesizes new conditional norms from the ashes of old ones.

### Public SDK

- **`village_sim.sdk`** provides a stable, versioned API for all external consumers (CLI, TUI, Web UI, benchmarks, tests). Includes `Simulation`, `AgentHandle`, `ConfigBuilder`, `WorldView`, `Metrics`, `Snapshot`, and `BenchmarkRunner`.

## Repository Layout

```text
village_sim/
|-- agents/        # agent state, roles, factory, relationships, social network
|   |-- social_network.py         # Phase 4: PageRank + community detection
|   |-- social_network_builder.py # Phase 4: graph rebuild from agent relations
|-- cognition/     # planner, utility, belief revision, strategy, curiosity, ML
|   |-- forward_model.py          # Phase 1: per-agent neural forward model
|   |-- perception.py             # Phase 2: sensory field generator
|   |-- action_invention.py       # Phase 2: macro-action discovery
|   |-- mbrl_planner.py           # Phase 3: model-based RL planner
|   |-- deep_meta_learning.py     # Phase 3: contextual weight modulation
|   |-- neural_causal.py          # Phase 3: GNN causal discovery
|   |-- recursive_tom.py          # Phase 4: recursive theory of mind
|   |-- goal_generation.py        # Phase 5/31: intrinsic motivation goals + HTN bridge
|   |-- self_modification.py      # Phase 5: cognitive weight adjustment + voting
|   |-- transfer.py               # Phase 5: multi-world cognitive state transfer
|   |-- counterfactual.py         # Phase 28: NFM-based counterfactual reasoning
|   |-- norms.py                  # Phase 29: norm detection + compliance
|   |-- attention.py              # Phase 30: learned attention with feedback
|   |-- self_monitoring.py        # Phase 33: belief-conditioned inner monologue
|   |-- causal.py                 # Phase 32: causal DAG + do-calculus + interventional inference
|   |-- language.py               # Phase 35: compositional token generation + grounding
|   |-- symbolic_nl.py            # Phase 35: token-driven NL generation + TokenParser
|   |-- extended_world_model.py   # Phase 36: multi-head world model with curriculum training
|   |-- concept_formation.py      # Phase 38: emergent concept clustering + hierarchy
|   |-- learned_tom.py            # Phase 39: online learned theory of mind
|   |-- global_workspace.py       # Phase 40: cognitive bid competition + broadcast
|   |-- structural_analogy.py     # Phase 41: Gentner-like structure mapping
|   |-- narrative_identity.py     # Phase 43: narrative identity + trait derivation
|   |-- experiment_designer.py    # Phase 42b: autonomous A/B experiment design
|   |-- meta_reasoner.py          # Phase 42c: problem classification + strategy selection
|   |-- cultural_evolution.py     # Phase 21/45: norms & rituals
|   |-- myth.py                   # Phase 46: collective myth engine
|   |-- visual_perception.py      # Phase 6: CNN on rendered pixel views
|   |-- continuous_actions.py     # Phase 6: force-vector action space
|   |-- phase7_tools.py           # Phase 7: knowledge base + tool use + program gen
|   |-- ... (existing cognitive modules)
|-- memory/        # SQLite-backed persistence and event history
|   |-- hierarchical_memory.py    # Phase 1: semantic consolidation
 |-- simulation/    # engine, pipeline phases, actions, benchmarking, snapshots
 |   |-- baselines.py              # controls: random/greedy/oracle/homebody
 |   |-- benchmark.py              # benchmark suite + baseline comparison
 |   |-- ablation.py               # paired experiments with confidence intervals
 |   |-- snapshot.py               # Phase 25: real-time UI payload with collective mind
|-- world/         # world model, procedural generation, locations, grid, physics
    |-- pathfinding.py            # Phase 2: A* with danger beliefs
    |-- physics.py                # Phase 6: continuous movement physics
|-- voxel/         # 3D block world and first-person perception
    |-- __init__.py             # Phase 8: VoxelWorld, FirstPersonPerception, BlockType
|-- crafting/      # Complex crafting system and tool invention
    |-- __init__.py             # Phase 8: RecipeDatabase, ToolInventionEngine, CraftingRecipe

plan.md            # Proto-AGI roadmap (Phases 1–42)
tui.py             # Interactive TUI entry point
tests/             # unit, integration, and long-running tests (607+ passing)
web_ui/            # Browser UI with collective mind, behaviour checks, strategy badges
godot_ui/          # Godot prototype UI
```

## Quick Start

```bash
# Install the package in editable mode
pip install -e .

# Run the standard test suite
python -m pytest tests -q

# --- Interactive TUI (recommended) ---
genesys-kronos-tui              # Full interactive terminal UI
python tui.py                  # Direct TUI entry point
python tui.py --scenario C     # Start with scenario C

# Inside TUI:
#   /run 10          — advance 10 ticks
#   /runlive 100 5   — live simulation with dashboard refresh every 5 ticks
#   /test tests/     — run pytest
#   /benchmark 200   — run benchmark suite
#   /reset           — reset simulation
#   /snapshot        — save JSON snapshot
#   /help            — show all commands

# --- Classic CLI ---
genesys-kronos-cli --ticks 200
python cli.py --ticks 200

# --- Direct simulation ---
python main.py --reset --ticks 200
python main.py --reset --ticks 200 --snapshot data/snapshot.json
python main.py --reset --ticks 1000 --persist-interval 10

# --- Web UI ---
python server.py               # Start Flask API bridge
# Open browser to http://127.0.0.1:5000
# Features: live grid, agent inspector, collective mind panel,
#           behaviour checks, strategy badges

# --- Benchmarks ---
python run_benchmark.py --ticks 200
python -c "from village_sim.simulation.benchmark import run_baseline_comparison; ..."
python -m village_sim.simulation.ablation controllers --workers 2   # is the agent better than simple rules?
python -m village_sim.simulation.ablation culture --workers 2       # does the culture layer change anything?
```

## Supported Entry Points

| Entry Point | Type | Description |
|-------------|------|-------------|
| `genesys-kronos-tui` | TUI | **Interactive terminal UI** with slash commands (`/run`, `/runlive`, `/test`, `/benchmark`, etc.) |
| `genesys-kronos-cli` | CLI | Classic auto-running dashboard |
| `main.py` | Script | Direct simulation control with flags |
| `run_benchmark.py` | Script | Multi-scenario benchmark batches |
| `server.py` | Server | Flask API bridge for Web UI |
| `cli.py` | Wrapper | Thin compatibility wrapper |

**Web UI** (`web_ui/`) is now a functional interface (not just a prototype) with:
- Real-time spatial grid with animated agent tokens
- Per-agent inspector with vitals, beliefs, metacognition, redstone patterns
- Collective Mind panel (emergent norms, language drift, rituals, projects)
- Behaviour checks passed, and founder wellbeing over time
- Strategy color badges per agent

**Godot UI** (`godot_ui/`) remains a prototype.

## Agent Controller Types

Agents can be configured with different decision architectures via `controller_type`:

| Controller | Description |
|-----------|-------------|
| `cognitive` (default) | Full HTN planner + utility engine + belief/reasoning stack |
| `random` | Random valid actions (baseline) |
| `greedy` | Always addresses most urgent need (baseline) |
| `oracle` | Acts earlier than greedy and reads true resource levels (baseline; not a proven upper bound) |
| `homebody` | Eats when hungry, rests when tired, gathers food until stocked, then rests (baseline) |

`mbrl` cannot run in the engine and is refused when selected.

## Current Status

- Standard `pytest` suite is green: **607+ passing** (including tests for phases 1–53).
- The terminal dashboard is now an explicit supported surface via `genesys-kronos-cli` and `cli.py`.
- Procedural worlds guarantee the core points of interest: `well`, `tavern`, `field`, `forest`, `quarry`, and `meadow`.
- Reproduction pressure is population-aware, but survival needs take precedence over family formation.
- Immigration recovery prevents total collapse when the village falls below three living agents.
- **Metrics:** `survival_rate` is founders alive over all founders; births and migrants are reported apart. `wellbeing` averages energy, satiety, restedness and health over every founder and tick, with the dead as 0. Behaviour checks count events, so they pass more easily in longer runs.

## Testing Notes

```bash
# Standard suite used for day-to-day validation
python -m pytest tests -q

# Phase-specific test suites
python -m pytest tests/test_phase1.py -v   # NFM, memory, baselines
python -m pytest tests/test_phase2.py -v   # Perception, action invention, pathfinding
python -m pytest tests/test_phase3.py -v   # MBRL planner
python -m pytest tests/test_phase3_meta_causal.py -v  # Meta-learning & causal discovery
python -m pytest tests/test_phase4.py -v   # Social network, recursive ToM
python -m pytest tests/test_phase5.py -v   # Goal generation, self-modification, transfer
python -m pytest tests/test_phase6.py -v   # Visual perception, continuous actions, physics
python -m pytest tests/test_phase7.py -v   # Knowledge base, tool use, program generation
python -m pytest tests/test_voxel_crafting.py -v  # 3D voxel world + complex crafting
python -m pytest tests/test_phase8_5.py -v   # 3D foundation: GridPosition, PhysicsBody, SpatialGrid
python -m pytest tests/test_phase8_6.py -v   # Tool affordances + building system
python -m pytest tests/test_phase9.py -v     # World Wiki curated knowledge base
python -m pytest tests/test_phase9_5.py -v   # Symbolic natural language
python -m pytest tests/test_phase10_11.py -v # True embodiment + mobility + redstone
python -m pytest tests/test_phase14_15.py -v # VoxelCNN perception + evolutionary memory
python -m pytest tests/test_phase16_19.py -v # Redstone cooperation, adaptive perception, planner, transfer
python -m pytest tests/test_phase20_22.py -v # Metacognition, cultural evolution, engine integration
python -m pytest tests/test_benchmark_v2.py -v      # Phase 20-22 benchmark metrics
python -m pytest tests/test_persistence.py -v       # Save/load for cognitive state
python -m pytest tests/test_integration_long.py -v  # Slow integration tests (100–500 ticks)
python -m pytest tests/test_tui.py -v               # TUI command tests
python -m pytest tests/test_web_ui.py -v            # Web UI snapshot tests
python -m pytest tests/test_phase28.py -v           # Counterfactual NFM
python -m pytest tests/test_phase29.py -v           # Norm Enforcement
python -m pytest tests/test_phase30.py -v           # Learned Attention
python -m pytest tests/test_phase31.py -v           # Goal-HTN Bridge
python -m pytest tests/test_phase32.py -v           # Interventional Causal Reasoning
python -m pytest tests/test_phase33.py -v           # Belief-Conditioned Monologue
python -m pytest tests/test_phase34.py -v           # Learned Self-Modification
python -m pytest tests/test_phase35.py -v           # Compositional Language
python -m pytest tests/test_phase36.py -v           # Extended World Model
python -m pytest tests/test_phase37.py -v           # Abductive Causal Reasoning
python -m pytest tests/test_phase38.py -v           # Emergent Concept Formation
python -m pytest tests/test_phase39.py -v           # Learned Theory of Mind
python -m pytest tests/test_phase40.py -v           # Global Workspace
python -m pytest tests/test_phase41.py -v           # Structural Analogy
python -m pytest tests/test_phase42.py -v           # Narrative Identity + Experiment + Meta-Reasoning
python -m pytest tests/test_phase43_50.py -v        # Ego, Myths, Dissonance, and Crisis
python -m pytest tests/test_dreaming.py -v          # Phase 51: Dreaming & Memory Consolidation
```

The standard suite currently includes planner, utility, economy, language, experiment, survival, rule-related coverage, and all Phase 1–53 modules.
`tests/test_survival.py` is kept as official regression coverage for long-run population stability and immigration recovery.
`tests/test_integration_long.py` contains `@pytest.mark.slow` tests for norm emergence, strategy switching, redstone discovery, and adaptive perception loss trends.
`tests/test_grammar.py` and `tests/test_recursive_grammar.py` cover Phase 53 emergent grammar and recursive clause composition.

## Proto-AGI Roadmap

The project follows a 5-phase roadmap documented in `plan.md`:

| Phase | Capabilities | Status |
|-------|-------------|--------|
| 1 | Neural Forward Model, Hierarchical Memory, Benchmarking | ✅ Done |
| 2 | Sensory Field, Action Invention, A* Pathfinding | ✅ Done |
| 3 | MBRL Planner, Deep Meta-Learning, Neural Causal Discovery | ✅ Done |
| 4 | Social Network Graph, Recursive ToM | ✅ Done |
| 5 | Open-Ended Goals, Self-Modification, Multi-World Transfer | ✅ Done |
| 6 | Visual Perception, Continuous Actions, Real-World Grounding | ✅ Done |
| 7 | Knowledge Base, Tool Use, Program Generation | ✅ Done |
| 8 | 3D Voxel World, Complex Crafting + Tool Invention | ✅ Done |
| 8.5 | 3D Foundation: GridPosition z, PhysicsBody gravity, 5D actions | ✅ Done |
| 8.6 | Tool Affordances, Armor, Durability, Building System | ✅ Done |
| 9 | World Wiki: Curated Knowledge Base | ✅ Done |
| 9.5 | Symbolic Natural Language: Generation + Parsing | ✅ Done |
| 10 | True Embodiment: VoxelWorld integration, block gathering with tools, placing | ✅ Done |
| 10.5 | Advanced Mobility: Swimming, Climbing, Elytra Gliding | ✅ Done |
| 11 | Redstone Logic: Circuits, Automation (Hopper, Dispenser, Observer) | ✅ Done |
| 12 | Redstone Learning: Pattern observation, causal discovery, circuit design | ✅ Done |
| 13 | Evolutionary Pressure: Finite resources, fitness selection, mutation | ✅ Done |
| 14 | 3D VoxelCNN Perception: Local `8³` volume feature extraction | ✅ Done |
| 15 | Evolutionary Memory: Cross-generational belief/rule inheritance | ✅ Done |
| 16 | Redstone Cooperation: Multi-agent projects with role assignment | ✅ Done |
| 17 | Adaptive Voxel Perception: Online 3D CNN training with soft target updates | ✅ Done |
| 18 | Redstone Planning: HTN goal injection for learned circuits | ✅ Done |
| 19 | Transfer Learning v2: Full cognitive state extraction for cross-world transplant | ✅ Done |
| 20 | Metacognition: Strategy switching, confidence calibration, self-modeling | ✅ Done |
| 21 | Cultural Evolution: Language drift, norm emergence, ritual transmission | ✅ Done |
| 22 | Engine Integration: Wire modules 16–19 into live engine and pipeline | ✅ Done |
| 23 | Multi-Agent Redstone Execution: Auto-form cooperative construction projects | ✅ Done |
| 24 | Behaviour checks in the benchmark (formerly a "scorecard") | ✅ Done |
| 25 | Real-Time UI: Collective mind payload (norms, drift, rituals, projects) | ✅ Done |
| 26 | Performance: Configurable checkpointing interval | ✅ Done |
| 27 | Interactive TUI: Slash commands, live dashboard, benchmark runner | ✅ Done |
| 28 | Counterfactual NFM: NFM-driven counterfactual simulation | ✅ Done |
| 29 | Norm Enforcement: HTN compliance, violation penalties, internalization | ✅ Done |
| 30 | Learned Attention: Per-agent salience weights with relevance feedback | ✅ Done |
| 31 | Goal-HTN Bridge: Composable intrinsic goals with dynamic targets | ✅ Done |
| 32 | Interventional Causal Reasoning: DAG + do-calculus + backdoor criterion | ✅ Done |
| 33 | Belief-Conditioned Inner Monologue: Template-based self-narrative | ✅ Done |
| 34 | Learned Self-Modification: Meta-gradient, causal proposals, counterfactual check | ✅ Done |
| 35 | Compositional Language + Grounding: Type-checked, belief-grounded tokens | ✅ Done |
| 36 | Extended World Model: Multi-head prediction with curriculum training | ✅ Done |
| 37 | Abductive Causal Reasoning: Pearl rung 3 counterfactuals | ✅ Done |
| 38 | Emergent Concept Formation: Clustering, hierarchy, HTN modulation | ✅ Done |
| 39 | Learned Theory of Mind: Online MLP predicts other agents' actions | ✅ Done |
| 40 | Global Workspace: Cognitive coalition arbitration between modules | ✅ Done |
| 41 | Structural Analogy: Gentner-like structure mapping + cross-domain transfer | ✅ Done |
| 42 | Narrative Identity + Experiment Design + Meta-Reasoning | ✅ Done |
| 43 | Narrative Identity: trait derivation (ego, agency, optimism) | ✅ Done |
| 44 | Causal Attribution: agency vs luck evaluation | ✅ Done |
| 45 | Social Taboos: emotional penalties for norm violations | ✅ Done |
| 46 | Collective Myths: shared legend crystallization & rituals | ✅ Done |
| 47 | Cognitive Dissonance: belief defense & stress spikes | ✅ Done |
| 48 | Advanced Metacognition: ego-biased strategy switching | ✅ Done |
| 49 | Goal Locking: self-fulfilling prophecy & mission persistence | ✅ Done |
| 50 | Existential Crisis: narrative collapse & agency loss | ✅ Done |
| 51 | Dreaming & Memory Consolidation: Counterfactual replay, emotional healing, dream sharing, and collective unconscious | ✅ Done |
| 52 | Federation & Scalability: Multi-village discovery, emergent grammar, WebSocket streaming, multi-threading | ✅ Done |

## Known Limitations

- Long runs are still expensive because the hottest path spends substantial time in cognition, neural training steps, event recording, and memory queries.
- Benchmark outcomes remain scenario- and seed-sensitive, especially once the population grows.
- Neural components (NFM, MBRL, GNN) add per-tick compute cost that scales with agent count.
- `pipeline_debug.py` had inconsistent indentation in `_step_*` methods (fixed in April 2026 sweep).

### Bug Fix Sweep (April 2026)

A comprehensive code audit fixed **48 issues** across the entire codebase:

**Critical fixes (crash prevention):**
- `AgentState.to_dict()` / `to_persisted_dict()` / `from_dict()` now persist all 50+ fields (previously 14+ fields were silently lost on save/load, including `experiences`, `working_memory`, `inner_monologue`, `norm_violations`, `internalized_norms`, `completed_intrinsic_goals`, caravan state, and more)
- `Goal.add_subgoal()` now correctly sets `depth = parent.depth + 1` (was always 0)
- `Goal.to_dict()` / `from_dict()` now serialize `depth` and `chain_reasoning`
- `apply_passive_drift()` accepts `tick` parameter (starvation events no longer record tick=0)
- `from_dict()` inventory default now matches dataclass default (`wood: 15`, includes `stone` and `herb`)
- `to_persisted_dict()` makes defensive deep-copies of mutable fields (prevents reference mutation)

**Logic fixes:**
- `SocialNetworkGraph.compute_pagerank()` filters out resentment edges (resentment no longer boosts reputation)
- `SocialNetworkGraph.add_edge()` prevents duplicate entries in adjacency lists
- `SocialNetworkBuilder.rebuild()` adds isolated agents as nodes
- `CausalEngine.observe()` fixes dict key when replacing weakest link
- `CoalitionNegotiator.distribute_benefits()` returns independent dict copies per member
- `RitualTransmission.transmit()` no longer increments `transmission_count` for all rituals
- `CuriosityEngine.prioritize_hypotheses()` sorts by info gain without overwriting hypothesis confidence
- `MetacognitiveMonitor._switch_cooldown` is now set to 5 after strategy switch
- `ExperimentDesigner.get_replicable_findings()` handles empty `p_values` dict
- `EvolutionEngine` weight bounds unified to `[0.1, 2.0]`
- `SemanticConsolidator` no longer double-counts `gather_success` events at field locations
- `MemoryStore.reset()` clears `semantic_facts` and `engine_cognitive_state` tables
- Crafting discovery no longer has circular dependency (`can_craft` accepts `allow_undiscovered`)

### Security & Disclaimer

> [!CAUTION]
> **Genesys Kronos is a research sandbox designed for local experimentation.**
> The current architecture (Flask/SocketIO) is configured for local development and has NOT been hardened for exposure to the open internet. Do not deploy the Web UI publicly without implementing proper authentication and reverse proxy measures.
> 
> This software is provided "AS IS", without warranty of any kind. Use at your own risk.

**Dependency & config fixes:**
- `pyproject.toml`: added `torch`, `flask`, `flask-socketio` as dependencies
- `tui_app.py`: added missing `SimulationConfig` import
- `sdk.py`: fixed `BenchmarkRunner.run` parameter name (`scenario_names` not `scenarios`)
- `pipeline_debug.py`: `original_action` saved before overwrite; `ts.all_options` check fixed

### Infrastructure Improvements (April 2026)

- **Config Validation**: `SimulationConfig.__post_init__()` validates all fields on construction — catches zero divisors (`day_length=0`), undersized worlds (`width<12`), invalid probabilities, and logical ordering errors (`old_age_threshold >= max_lifespan`). Collects all errors at once for friendlier diagnostics.
- **A* Pathfinder 3D**: `AStarPathfinder` now supports full 3D movement with 6-direction navigation (x, y, z). Danger beliefs use 3-tuple keys. Obstacle detection handles 3D bounding boxes. Max iterations increased to 1500 for larger 3D search spaces. Backward compatible — existing z=0 callers work unchanged.
- **pipeline_debug.py Indentation**: All 8 `_step_*` method bodies de-indented from 12-space to 8-space. The file is now importable and parseable. Fixed `_step_init` returning `False` when agent dies (changed stale `continue` to `return True`).
- **Grammar Indentation Fix** (April 2026): `EmergentGrammar.discover_patterns()` had broken indentation — conditional blocks (conditionals, negations, attitudes) and `return` were outside the method body. Fixed to proper method-scoped indentation.
- **Windows Temp File Cleanup**: Tests using `tempfile.TemporaryDirectory` failed on Windows due to PyTorch file locks on `.pt` checkpoint files. Migrated to `tempfile.mkdtemp()` + `shutil.rmtree(ignore_errors=True)` pattern with `gc.collect()` after `engine.close()`.
- **Engine Close Cleanup**: `SimulationEngine.close()` now clears `forward_model_manager._models` and `mbrl_manager._planners` to release PyTorch file handles, preventing `PermissionError` on Windows during temp directory cleanup.

Genesys Kronos is a sandbox for studying how far explicit and learned systems can go before they start to feel alive.

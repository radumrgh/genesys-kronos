# Genesys Kronos Technical Notes

This document captures the current architecture, execution model, and engineering constraints behind the Genesys Kronos simulation.

## Version Context

- `v17.0`: Proto-AGI Phases 43–50 Complete (Ego & Narrative Stack) — Adds Narrative Identity (`NarrativeSelf` with ego_strength, resonance filter), Causal Attribution (`CounterfactualEngine` agency vs luck), Social Taboos (`NormsEngine` violation detection), Collective Myths (`MythEngine` legend crystallization, ritual sync), Cognitive Dissonance (`BeliefRevisionEngine` myth defense), Goal Locking (`HTNPlanner` self-fulfilling prophecies), and Existential Crisis (narrative death). Modular pipeline refactored into `SimulationPhase` classes. All 570+ tests passing.
- `v16.0`: Proto-AGI Phases 39–42 Complete (10.0/10 target reached) — Adds Learned Theory of Mind (`ToMPredictor` MLP trains online per target agent; Recursive ToM fallback; surprise → attention spike). Global Workspace (`CognitiveBid` competition, `CoalitionSelector` top-3 complementary coalition, ignition override with eureka monologue). Structural Analogy (`RelationalStructure` typed graphs from beliefs, `AlignmentMapper` greedy relation-preserving alignment, cross-domain candidate inference transfer). Narrative Identity (`NarrativeSelf` event sequence with valence, trait derivation: optimist/pessimist/explorer, `IdentityInfluence` biases HTN weights). Autonomous Experiment Design (`ExperimentDesigner` A/B hypothesis testing with controlled variables, outcome recording, statistical comparison, conclusion drafting). Meta-Reasoning (`MetaReasoner` problem-type classification, empirical strategy selection, workspace bid submission). All 513 tests passing.
- `v15.4`: Proto-AGI Phases 28–36 Complete — Adds Extended World Model: `ExtendedWorldModel` with shared encoder + 4 prediction heads (self_delta, terrain_delta, agent_delta, resource_delta). Curriculum training auto-advances through 4 phases as each head converges. `imagine_rollout()` supports 5-10 step prediction with uncertainty accumulation. Pipeline enriches state snapshots with terrain, resource, and social context. Backward-compatible with `NeuralForwardModel` interface via `self_delta_head`. All 442 tests passing.
- `v15.3`: Proto-AGI Phases 28–35 Complete — Adds Learned Self-Modification (meta-gradient via least-squares on `SelfModificationHistory`, counterfactual NFM check before applying adjustments, causal rule proposals with diverse types: restrict/encourage/conditional/temporal) and Compositional Language + Grounding (type signatures on atoms, type-checked composition, grounding from beliefs/sensory field/social context, `TokenParser` for S/P/O extraction, bidirectional lexicon expansion in `handle_talk()`). All 429 tests passing.
- `v15.2`: Proto-AGI Phases 28–33 Complete — Adds Belief-Conditioned Inner Monologue: `SelfMonitoringEngine.generate_self_commentary()` replaced 3 hardcoded strings with template-based narratives driven by need state, high-confidence beliefs, goal progress, social attachment/trust, and temporal performance trend. Bugfix: restored missing `return` on "Things didn't go as expected". Pipeline passes `memory_store.list_beliefs()`, `goal_stack`, and `mental_models` to the generator. All 405 tests passing.
- `v15.1`: Proto-AGI Phases 28–32 Complete — Adds Interventional Causal Reasoning: `CausalEngine` causal DAG built from `NeuralCausalDiscovery` + symbolic links, `do()` operator with NFM simulation, interventional flag (3x evidential weight), simplified backdoor-criterion interventional effect estimation, HTN planner prefers interventional over observational causal bias. All 394 tests passing.
- `v15.0`: Proto-AGI Phases 28–31 Complete — Counterfactual NFM (NFM-driven counterfactual simulation with state snapshots), Norm Enforcement (HTN compliance bonus, pre-action violation penalties, graduated sanctions, internalization via trust), Learned Attention (per-agent salience weights with relevance feedback, SensoryField integration, NFM surprise signal, softmax selection), Goal-HTN Bridge (composable IntrinsicGoal with AND/THEN/OR, dynamic targets, `to_htn_goal()` bridge into planner with progress feedback). All 384 tests passing.
- `v14.0`: Proto-AGI Phases 20–27 Complete — Metacognition (strategy switching, confidence calibration), Cultural Evolution (language drift, norm emergence, ritual transmission), Engine Integration, Multi-Agent Redstone Execution, Scorecard v2, Web UI Collective Mind, Performance Optimizations, Interactive TUI with slash commands. All 366 tests passing.
- `v13.0`: Proto-AGI Phases 14–19 Complete — 3D VoxelCNN Perception, Evolutionary Memory, Redstone Cooperation, Adaptive Voxel Perception, Redstone Planning, Transfer Learning v2. All 316 tests passing.
- `v12.0`: Proto-AGI Phases 12–13 Complete — Redstone Learning (causal pattern observation), Evolutionary Pressure (finite resources, fitness selection, genetic mutation). All 276 tests passing.
- `v11.0`: Proto-AGI Phases 10–11 Complete — True Embodiment, Advanced Mobility, Redstone Logic. All 259 tests passing.
- `v10.9`: Proto-AGI Phases 8.5–9.5 Complete — 3D Foundation, Tool Affordances, Building System, World Wiki, Symbolic NL. All 235 tests passing.
- `v10.8`: Proto-AGI Phase 8 Complete — 3D Voxel World, Complex Crafting + Tool Invention. All 173 tests passing.
- `v10.7`: Proto-AGI Phases 1–7 Complete — Neural Forward Model, Hierarchical Memory, Sensory Perception, Action Invention, A* Pathfinding, Model-Based RL Planner, Deep Meta-Learning, Neural Causal Discovery, Social Network Graph, Recursive ToM, Open-Ended Goal Generation, Self-Modification, Multi-World Transfer, Visual Perception, Continuous Actions, Physics Engine, Knowledge Base, Tool Use, Program Generation.
- Current stability pass: survival-first reproduction gating, guaranteed core POIs on compact procedural maps, full cognitive stack integration (phases 1–36), and three interactive interfaces (TUI, Web UI, CLI).

## System Architecture

The simulation engine coordinates a modular per-tick pipeline using the `SimulationPhase` abstraction.

| Phase | Purpose | Key Sub-Steps |
|------|---------|---------------|
| `WorldEventPhase` | Environment evolution | Stimuli generation, world pressure updates |
| `PoliticalPhase` | Governance logic | Elder elections, status propagation |
| `SocialSystemsPhase` | Community dynamics | Rumors, trust, norms, redstone projects, rituals |
| `AgentCognitionPhase` | Individual intelligence | Perception, metacognition, planning, execution, learning |
| `BiologicalPhase` | Boundary state | Final biological drift (hunger/fatigue++) |
| `ReflectionPhase` | Background processing | Semantic consolidation, macro-invention, social graph rebuild |

### AgentCognitionPhase Pipeline

Each agent in `AgentCognitionPhase` follows a sub-pipeline:
1. `_step_init`: Context preparation.
2. `_step_perception`: Adaptive Voxel CNN processing.
3. `_step_social_modeling`: Trust and rumor updates.
4. `_step_metacognition`: Strategy switching based on ego-biased performance.
5. `_step_planning`: HTN planning with goal locking and interventional causal bias.
6. `_step_action_execution`: Continuous or discrete action integration.
7. `_step_learning`: Narrative recording, causal discovery, and forward model training.
8. `_step_advanced_cognition`: Global Workspace arbitration, analogy, and experiment design.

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

`MBRLPlanner` is trained in the background but cannot control an agent: selecting `"mbrl"` raises an error.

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

### Counterfactual NFM (Phase 28)

`CounterfactualEngine` now grounds counterfactual reasoning in the `NeuralForwardModel`:
- **State snapshots**: `pipeline.py` captures full biological state + location before every action, passes it to `analyze_failure()`
- **NFM simulation**: for each alternative action, calls `nfm.predict(state, action, location)` to get predicted deltas; converts deltas to a unified outcome score (`_predicted_score_from_deltas`)
- **NFM regret**: `regret_nfm = best_predicted - actual_predicted`, used when NFM is warm; falls back to utility-score regret when cold
- **Bias weighting**: NFM-based scenarios receive weight 0.08 vs. 0.05 for utility-based scenarios in `get_bias_for_action()`
- **HTN integration**: `_counterfactual_bias()` adds the learned regret-based modifier to action evaluation scores

### Norm Enforcement (Phase 29)

Two previously disconnected norm systems are now wired into action selection:
- **HTN compliance**: `HTNPlanner._norm_compliance_bias()` adds bonuses for actions matching `internalized_norms` (+0.05 per norm for prosocial categories) and `EmergentNormsEngine` active norms (+0.08 × norm.strength)
- **Pre-action check**: `AgentCognitionPhase` checks if the selected action violates any crystallized norm; applies `fear += 0.10 × strength`, `calm -= penalty`, records violation
- **Smart enforcement**: `handle_enforce()` scans nearby citizens for norm violations; applies graduated sanctions proportional to `norm.strength`; increments `norm.enforcement_count`
- **Internalization**: citizens with `trust > 0.6` toward the enforcer adopt active norms into `agent.internalized_norms`
- **AgentState extensions**: `norm_violations: list[str]`, `internalized_norms: set[str]`

### Learned Attention (Phase 30)

`AttentionEngine` upgraded from static shared weights to per-agent learned attention:
- **Per-agent weights**: initialized from `agent.genetic_weights` (hunger, fatigue, fear, social/altruism, curiosity); each agent has its own attention profile
- **Relevance feedback**: `apply_relevance_feedback(attended, outcome_score)` nudges the corresponding weight up/down by `LR × (1 - w)` or `LR × w`; clamped to [0.1, 2.0]
- **SensoryField integration**: `_compute_spatial_salience()` scans the 5×5 grid for food/agent/danger cells and produces `spatial_food`, `spatial_agents`, `spatial_danger` signals
- **NFM surprise**: pipeline passes `nfm_surprise` (last prediction error) into `compute_salience()`; high error → high `surprise_*` salience
- **Softmax selection**: `update_attention_focus()` uses `temperature = max(0.1, 1.0 - curiosity)`; sharper selection when curiosity is low, more exploratory when high

### Goal-HTN Bridge (Phase 31)

`OpenEndedGoalGenerator` no longer bypasses the HTN planner with string overrides; it composes into the goal stack:
- **Composable IntrinsicGoal**: `subgoals: list[IntrinsicGoal]`, `composition: "AND"|"THEN"|"OR"`; high-priority goals (>0.7) auto-generate subgoals (e.g., investigate → verify)
- **Dynamic targets**: `_resolve_target()` maps motivation type to context-specific action: info_gain → investigate/explore, competence → experiment/recent_action, social → talk/socialize
- **HTN bridge**: `to_htn_goal()` returns `(goal_data, weight)` where weight = priority × curiosity; `HTNPlanner.submit_intrinsic_goal()` queues it for next stack generation
- **Stack integration**: `_add_intrinsic_goals()` converts queued intrinsic goals into `Goal` nodes under the root `survive` goal, with subgoals recursively mapped
- **Progress feedback**: `_process_stack()` calls `_track_intrinsic_completion()` on completed intrinsic goals; pipeline reads `agent.completed_intrinsic_goals` and calls `gen.update_progress(name, 1.0)`

### Interventional Causal Reasoning (Phase 32)

`CausalEngine` upgraded from co-occurrence counting to a DAG-based causal model with do-calculus:
- **Causal DAG**: `causal_dag: dict[str, set[str]]` built from two sources: (1) `build_dag_from_neural()` ingests `NeuralCausalDiscovery.get_causal_graph()` edges with strength > 0.2, and (2) every `observe(cause, effect)` adds the edge to the DAG
- **Interventional observations**: `observe()` accepts `is_interventional=False`; when True, `CausalLink.strengthen()` gives 3× effective weight (`evidence_count + 2 × interventional_count`). `record_outcome()` propagates the flag from pipeline
- **`do()` operator**: `do(cause, state, nfm, location)` simulates an intervention. When NFM is warm, calls `nfm.predict(state, cause, location)` for grounded simulation. Fallback uses symbolic DAG propagation with heuristic biological deltas (success → calm/health up, failure → fear up)
- **Backdoor criterion**: `_has_backdoor_path(cause, effect)` finds common ancestors in the DAG. `infer_interventional_effect()` returns observational strength when no confounding exists, or adjusts down by 20% when confounding is detected. Interventional evidence (>0 counts) pulls the estimate back toward the observational value
- **HTN integration**: `_causal_bias(agent, action_type)` syncs the neural DAG (`_sync_neural_dag()`) then attempts interventional estimates first; falls back to observational `infer_probable_effect()`
- **Pipeline**: after action execution, if agent's top goal contains "experiment", the causal observation is marked interventional

### Belief-Conditioned Inner Monologue (Phase 33)

`SelfMonitoringEngine.generate_self_commentary()` replaced 3 hardcoded strings with dynamic template-based narratives:
- **Need state narrative**: `_need_state_narrative()` maps biological thresholds to sentences — `hunger > 0.8` → "My hunger is critical.", `fatigue > 0.8` → "I'm exhausted.", `energy < 0.15` → "I have almost no energy left.", `fear > 0.7` → "I am very afraid.", `calm < 0.2` → "I am deeply stressed."
- **Belief narrative**: `_belief_narrative()` picks the highest-confidence world belief (confidence ≥ 0.5, subject ≠ agent_id) and generates "I believe that {subject} {predicate} {object}." for confidence > 0.7, or "I suspect that ..." for confidence ≥ 0.5
- **Goal narrative**: `_goal_narrative()` narrates the top of `goal_stack` — "I'm trying to {goal_name}." or falls back to `agent.goal`
- **Social narrative**: `_social_narrative()` reports the strongest attachment ("I trust {id} deeply.") or lowest trust ("I am wary of {id}.")
- **Temporal narrative**: `_temporal_narrative()` uses the last 5 performance entries — ≥3 failures → "Things are getting worse.", ≥4 successes → "Things are improving.", ≥2 unexpected → "The world is unpredictable lately."
- **Composition**: up to 3 most salient parts are combined into a single coherent sentence. When no rich context is passed, the engine still uses agent state and history by default
- **Pipeline integration**: `AgentCognitionPhase` calls `generate_self_commentary(agent, beliefs=memory_store.list_beliefs(...), goal_stack=agent.goal_stack, mental_models=agent.mental_models)` so the monologue is grounded in current cognition
- **Bugfix**: restored missing `return` on the "Things didn't go as expected." line in the legacy hardcoded fallback

### Learned Self-Modification (Phase 34)

`SelfModifier` upgraded from 3 hardcoded if-then rules to a meta-learning system:
- **SelfModificationHistory**: per-agent ring buffer of `(metrics, adjustments, outcome_delta)` tuples. Minimum 5 samples for "warm" status, maximum 100
- **Meta-gradient**: `_fit_meta_model()` uses `numpy.linalg.lstsq` to fit a linear model `(metrics + adjustments) → outcome_delta`. When warm, candidate adjustments are scored by the meta-model; only applied if predicted `outcome_delta > 0`
- **Counterfactual check**: `_counterfactual_check()` uses NFM to predict outcome with adjusted weights vs. baseline. If predicted outcome is worse, adjustment is rejected before applying
- **Outcome tracking**: pipeline stores a perf snapshot before adjustment and calls `update_outcome()` 25 ticks later to compute actual `plan_success` delta for meta-learning
- **Causal rule proposals**: `propose_rule_change()` queries `CausalEngine.infer_probable_cause()` for the root cause of repeated failures. Generates 4 proposal types deterministically per `agent_id` hash: `restrict_X`, `encourage_alt`, `avoid_X_when_cause`, `delay_X`
- **Backward compatibility**: `adjust_cognitive_weights()` and `propose_rule_change()` remain `@classmethod` callable; a shared `_default_instance()` provides per-agent history storage

### Compositional Language + Grounding (Phase 35)

`CompositionalTokenGenerator` upgraded from fixed dictionaries to grounded, type-checked composition:
- **Type signatures**: atoms carry types — `AGENT`, `LOCATION`, `RESOURCE`, `STATE`, `ACTION`, `RELATION`. `SUBJECT_ATOMS`, `PREDICATE_ATOMS`, `OBJECT_ATOMS` now map to `(value, type)` tuples
- **Grounding**: `_resolve_grounded_atoms()` extracts candidate atoms from: (1) agent beliefs (subject/object from high-confidence beliefs), (2) sensory field (terrain/resources), (3) social context (trust/attachment keys as AGENT subjects)
- **Type checking**: `_type_check_composition(subject_type, predicate_type, object_type)` enforces a simple grammar — predicate must be RELATION, object STATE is always valid, LOCATION↔LOCATION and RESOURCE↔RESOURCE are valid for spatial/resource relations
- **Grounded generation**: `generate_grounded_token()` picks subject from grounded atoms, preferring attention focus matches. Validates object type compatibility before composing
- **TokenParser**: `parse_token()` looks up agent-generated tokens in listener lexicon and extracts S/P/O. `infer_belief_from_token()` converts parsed tokens into belief records for `BeliefRevisionEngine`
- **NL generation**: `SymbolicNLGenerator.generate_from_tokens()` composes utterances from lexicon tokens using grammar patterns (`simple`, `statement`, `question`)
- **Talk integration**: `handle_talk()` generates grounded tokens via `token_generator.generate_grounded_token()`, shares them with listener (lexicon expansion), and listener infers beliefs via `TokenParser.infer_belief_from_token()`

### Learned Theory of Mind (Phase 39)

`ToMPredictor` replaces heuristic Recursive ToM with an online-learned action predictor:
- **Architecture**: MLP(12 → 32 → 16 → 4) with ReLU activations; 12 inputs = [my_energy, my_hunger, my_fear, other_energy, other_hunger, other_fear, trust, familiarity, resentment, attachment, is_night, resource_scarcity]
- **Output**: softmax over 4 action classes — cooperate, compete, ignore, deceive
- **Training**: cross-entropy loss on mini-batches of 16 from a ring buffer (max 256); Adam optimizer at 1e-3; warmup of 5 samples before first training step
- **Surprise signal**: when predicted best action ≠ actual action, surprise = 1.0 - predicted_prob; if surprise > 0.6, agent receives fear_delta=0.02 and logs a `tom_surprise` event
- **Recursive ToM integration**: `simulate_alliance_formation()` checks `agent.tom_manager.get(target_id)`; if warm, adjusts alliance_value up for predicted cooperate (>0.5) or down for predicted deceive (>0.3)
- **Manager**: `ToMManager` owns per-target predictors keyed by `target_agent_id`; supports `state_dict()` / `load_state_dict()` for persistence

### Global Workspace (Phase 40)

`GlobalWorkspace` implements Baars-style cognitive coalition arbitration:
- **CognitiveBid**: module_name, proposed_action, confidence [0,1], utility_estimate, urgency [0,1], metadata dict
- **Bid score**: `0.4 * utility + 0.3 * confidence + 0.3 * urgency`
- **CoalitionSelector.select()**: groups bids by module, picks best per module, sorts by score, returns top-3 as coalition
- **Ignition**: when best score - second_best > 0.3 AND best.confidence > 0.7, marks as ignition
- **Pipeline integration**: after decision resolution, workspace clears, receives bid from current decision source + meta-reasoner bid, runs cycle; if ignition and winner differs from current action, overrides with `"workspace_override": True` and appends eureka monologue
- **Broadcast dict**: winning_action, winner_module, coalition_modules, coalition_scores, ignition flag, tick count

### Structural Analogy (Phase 41)

`StructuralAnalogyEngine` implements Gentner-like structure mapping:
- **RelationalStructure**: set of nodes + list of typed edges `{source, target, type, label}`; `relations_of(node)` returns incident edges
- **AlignmentMapper.align(source, target)**: greedy node matching — sort source nodes by degree, for each find best unmatched target by `_relation_match_score()` (Jaccard overlap of edge types); final score = 0.5 * node_coverage + 0.5 * relation_preservation
- **Candidate inferences**: for each mapped edge in source, if target lacks the corresponding edge, project it as an inference with confidence = alignment_score
- **Cross-domain transfer**: `cross_domain_transfer(src, tgt, min_score=0.4)` returns list of projected inferences
- **Pipeline integration**: every 50 ticks, builds `RelationalStructure` from each agent's beliefs, registers domain, then attempts transfer between random domain pairs

### Narrative Identity (Phase 42a)

`NarrativeSelf` maintains an autobiographical event stream:
- **NarrativeEvent**: tick, event_type, interpretation string, emotional_valence [-1, +1]
- **Trait derivation** (over last 20 events): optimism = mean valence; explorer = min(1.0, unique_types / 5.0)
- **Identity summary**: composes "optimist/pessimist" and "explorer" labels; returns "Still finding myself." when no events
- **HTN influence**: `IdentityInfluence.apply(agent)` returns bias dict — explorer > 0.5 adds curiosity=+0.05; optimism > 0.3 reduces fear by 0.03; pessimism < -0.3 increases fear by 0.03
- **Pipeline integration**: after each action, records event with valence from outcome_score; every 100 ticks logs identity summary if non-default

### Autonomous Experiment Design (Phase 42b)

`ExperimentDesigner` designs and executes A/B experiments:
- **ExperimentalDesign**: hypothesis, variable, condition_a/b dicts, control_variables, steps, status, results
- **Hypothesis parsing**: naive keyword extraction from "X causes Y" → variable = X; conditions = present vs absent
- **Lifecycle**: pending → running → completed; pipeline starts pending designs, records outcomes every tick (condition alternates by tick parity), completes when both conditions have ≥steps samples
- **Comparison**: averages scalar outcomes per condition, computes diffs, drafts conclusion naming the variable and direction
- **Pipeline integration**: triggered by curiosity hypotheses; also auto-generates designs every 20 ticks when curiosity > 0.5

### Meta-Reasoning (Phase 42c)

`MetaReasoner` selects reasoning strategies based on problem classification:
- **ProblemType enum**: exploitation, exploration, social_dilemma, resource_allocation, causal_discovery, unknown
- **Classification heuristics**: hunger/fatigue/fear > thresholds → exploitation; nearby_agents ≥ 2 + low fear → social_dilemma; active hypothesis + curiosity > 0.5 → causal_discovery; curiosity > 0.6 → exploration
- **Strategy selection**: per problem type, prefers ordered strategy list; empirical success rate overrides default priors after ≥1 recorded outcome
- **Empirical tracking**: `record_outcome(strategy, success)` appends to ring buffer (max 100); `assess_confidence()` returns empirical mean or default prior
- **Workspace bid**: `make_bid()` returns dict compatible with `CognitiveBid` constructor, including recommended_strategy and problem_type in metadata

### Extended World Model (Phase 36)

`NeuralForwardModel` replaced by `ExtendedWorldModel` with multi-head architecture:
- **Shared encoder**: `_SharedEncoder(input_dim → hidden_dim=128)` — MLP with two hidden layers, outputs a shared representation used by all prediction heads
- **Self delta head**: 7 outputs (hunger, energy, fatigue, health, fear, calm, curiosity deltas) — backward-compatible with old `NeuralForwardModel.predict()` interface
- **Terrain delta head**: 3 outputs — `terrain_change_probability`, `build_progress_delta`, `gather_progress_delta`
- **Agent delta head**: 2 outputs — `nearby_action_entropy_delta`, `avg_trust_delta`
- **Resource delta head**: 2 outputs — `resource_level_delta`, `scarcity_probability`
- **Curriculum training**: 4 phases (0=self only, 1=+terrain, 2=+agent, 3=+resource). Auto-advances when current head loss drops below threshold for `min_steps_per_phase=20`. `_curriculum_phase` gates which heads are active in `forward()`
- **Extended input features**: pipeline enriches state snapshots with `terrain_type` (location code), `resource_density` (normalized available resources), `nearby_agent_count` (from `agent_grid.query_radius`), `avg_nearby_trust` (average trust toward nearby agents), `inventory_size` (item count)
- **Imagine rollout**: `imagine_rollout(state, action, location, steps=5)` rolls forward N steps, applying predicted biological deltas to state at each step. Uncertainty grows linearly with depth (`0.05 × step`) to reflect compounding prediction error
- **Manager**: `ExtendedWorldModelManager` is a drop-in replacement for `ForwardModelManager` — same `get_or_create()`, `get()`, `train_all()`, `state_dict()`, `load_state_dict()` interface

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

### Interactive TUI (Recommended)

The primary interface for local development and exploration:

```bash
genesys-kronos-tui
# or
python tui.py --scenario C
```

Commands:
- `/run [ticks]` — advance simulation
- `/runlive [ticks] [interval] [delay]` — live dashboard refresh
- `/test [pattern]` — run pytest subset
- `/benchmark [ticks] [scenarios]` — benchmark runner
- `/reset [scenario]` — engine reset
- `/snapshot [path]` — JSON export
- `/config` — show configuration
- `/help`, `/quit`

### Official Terminal CLI

The packaged terminal dashboard lives in `village_sim/cli_app.py` and is exposed as:

```bash
genesys-kronos-cli --ticks 200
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

Web UI features: spatial grid with animated agent tokens, per-agent inspector with vitals/beliefs/metacognition/redstone patterns, Collective Mind panel (norms, language drift, rituals, projects), behaviour checks and founder wellbeing, strategy color badges.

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

Paired experiments (ablations and controls):

```bash
python -m village_sim.simulation.ablation controllers --seeds 7,11,13,17,19 --workers 2
python -m village_sim.simulation.ablation culture --output culture.json
```

Every condition runs on the same seeds. The report gives the mean and spread, the
paired difference from the reference with a bootstrap 95% interval, and the first
tick at which the state hash differs from the reference. No divergence within N
ticks says nothing about longer runs. In code, pass your own functions to
`run_ablation({"name": function_of_engine, ...}, reference="name", seeds=..., ticks=...)`;
use `engine.for_every_agent(setup)` for changes to agents, so that children and
migrants get them too.

Baseline comparison over all scenarios (cognitive vs random, greedy, oracle, homebody):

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
- result: **513 passed**
- Phase-specific suites:
  - `tests/test_phase1.py` — NFM, Hierarchical Memory, Baselines (12 tests)
  - `tests/test_phase2.py` — Sensory Field, Action Invention, A* Pathfinding (13 tests)
  - `tests/test_phase3.py` — MBRL Planner (14 tests)
  - `tests/test_phase3_meta_causal.py` — Deep Meta-Learning & Neural Causal Discovery (12 tests)
  - `tests/test_phase4.py` — Social Network Graph, Recursive ToM (14 tests)
  - `tests/test_phase5.py` — Goal Generation, Self-Modification, Transfer (14 tests)
  - `tests/test_phase6.py` — Visual Perception, Continuous Actions, Physics (5 tests)
  - `tests/test_phase7.py` — Knowledge Base, Tool Use, Program Generation (9 tests)
  - `tests/test_voxel_crafting.py` — 3D Voxel World + Complex Crafting (19 tests)
  - `tests/test_phase8_5.py` — 3D Foundation (19 tests)
  - `tests/test_phase8_6.py` — Tool Affordances + Building System (16 tests)
  - `tests/test_phase9.py` — World Wiki (10 tests)
  - `tests/test_phase9_5.py` — Symbolic Natural Language (17 tests)
  - `tests/test_phase10_11.py` — True Embodiment + Mobility + Redstone (9 tests)
  - `tests/test_phase14_15.py` — VoxelCNN + Evolutionary Memory (8 tests)
  - `tests/test_phase16_19.py` — Redstone Cooperation, Adaptive Perception, Planner, Transfer (40 tests)
  - `tests/test_phase20_22.py` — Metacognition, Cultural Evolution, Engine Integration (29 tests)
  - `tests/test_benchmark_v2.py` — Benchmark metrics (2 tests)
  - `tests/test_persistence.py` — Save/load cognitive state (2 tests)
  - `tests/test_integration_long.py` — Long integration tests (5 tests, `@pytest.mark.slow`)
  - `tests/test_tui.py` — TUI commands (8 tests)
  - `tests/test_web_ui.py` — Web UI snapshot structure (4 tests)
  - `tests/test_phase39.py` — Learned Theory of Mind: prediction, training, surprise, recursive fallback (10 tests)
  - `tests/test_phase40.py` — Global Workspace: bids, coalition selection, ignition, cycle (10 tests)
  - `tests/test_phase41.py` — Structural Analogy: relational structures, alignment, cross-domain transfer (11 tests)
  - `tests/test_phase42.py` — Narrative Identity + Experiment Design + Meta-Reasoner: traits, lifecycle, classification (20 tests)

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
- voxel world raycasting, first-person perception, terrain generation
- crafting recipe discovery, tool invention, durability
- building structure detection (house, farm, furnace, tower)
- world wiki query with Jaccard similarity
- symbolic NL generation and parsing (trade, alliance, observation)
- voxel embodiment (spawn, harvest with tool multipliers, place blocks)
- swimming buoyancy, ladder climbing, elytra gliding
- redstone circuit simulation (power propagation, torch inversion, repeater delay)
- redstone pattern learning and causal discovery
- evolutionary pressure, fitness selection, genetic mutation
- 3D voxel CNN feature extraction
- cross-generational memory inheritance
- multi-agent redstone cooperation with role assignment
- adaptive voxel perception online training
- HTN redstone goal injection
- full cognitive state transfer v2
- metacognitive strategy switching and calibration
- language drift, norm crystallization, ritual transmission
- engine integration wiring for all new modules
- auto-formation of cooperative redstone projects
- metrics that cannot be gamed, controls, and the ablation runner
- persistence of metacognition, cultural evolution, redstone state
- long-running norm emergence, strategy switching, pattern discovery
- TUI command handlers and live dashboard
- Web UI snapshot structure (collective mind, metacognitive status)
- learned theory of mind prediction accuracy, online training, surprise detection, recursive fallback
- global workspace bid scoring, coalition selection, ignition detection, broadcast cycle
- structural analogy alignment quality, relation preservation, cross-domain inference transfer
- narrative identity trait derivation, event recording, identity influence on HTN weights
- autonomous experiment design lifecycle, A/B comparison, conclusion drafting
- meta-reasoning problem classification, strategy selection, empirical success tracking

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

### Redstone Learning (Phase 12)

`RedstoneLearner` enables agents to discover causal patterns from redstone observations:
- Observes `prev_power` → `curr_power` transitions across all redstone components
- Extracts input/output patterns: `"lever ON → piston extends"`, `"torch inverts input"`
- Confidence increases with repeated observations; decays with contradictions
- `query(output_desc)` returns component list needed to achieve a desired output

### Evolutionary Pressure (Phase 13)

`EvolutionaryPressure` introduces resource scarcity and natural selection:
- **Fitness composite**: survival × resources × structures × social × offspring
- **Selection**: fitness-based reproduction with carrying-capacity penalties
- **Mutation**: `genetic_weights` mutated in offspring (rate 15%, strength 0.1)
- **ResourceDepletion**: slow regeneration of harvested blocks

### 3D VoxelCNN Perception (Phase 14)

`VoxelPerception` processes local 3D voxel volumes:
- Extracts `8³` volume centered on agent position
- Encodes block types into integer tensor
- Output: 32-dim spatial feature vector for downstream decision-making

### Evolutionary Memory (Phase 15)

`EvolutionaryMemory` enables cross-generational knowledge transfer:
- Offspring inherit beliefs, rules, and mental models from parents
- Confidence decayed by 20% per generation to simulate imperfect transmission
- Mental models and social relationships seeded from parent snapshots

### Redstone Cooperation (Phase 16)

`RedstoneProjectManager` coordinates multi-agent construction:
- Registers projects with pattern_id, component list, leader, and members
- `assign_roles()`: assigns gatherer/builder/tester via PageRank + inventory analysis
- `record_placement()`: tracks which agent placed which block
- `check_circuit()`: validates circuit completion via `RedstoneEngine`
- `distribute_reward()`: boosts energy, joy, and mutual trust on completion

### Adaptive Voxel Perception (Phase 17)

`AdaptiveVoxelCNN` trains online on voxel observations:
- Three-headed CNN: features, prediction, value
- `OnlinePerceptionTrainer`: soft target updates, replay buffer, MSE loss
- Trains every 20 ticks when buffer has ≥16 samples
- Per-agent model instance keyed by `agent_id`

### Redstone Planning (Phase 18)

`RedstonePlanner` injects construction goals into HTN stacks:
- `should_plan_redstone()`: checks curiosity, materials, and pattern confidence
- `select_best_pattern()`: picks highest-confidence pattern from `RedstoneLearner`
- `plan_circuit()`: creates `build_redstone_circuit` goal with component metadata
- Hooked into `HTNPlanner._generate_high_level_goals()`

### Transfer Learning v2 (Phase 19)

`AgentCognitiveState` extended for full cognitive capture:
- Snapshots: `evolved_weights`, `redstone_patterns`, `performance_metrics`
- `MultiWorldTransfer.evaluate_transfer()` measures survival in new topologies
- Preserves metacognitive state, cultural knowledge, and learned patterns

### Metacognition (Phase 20)

`MetacognitiveMonitor` tracks and switches decision strategies:
- Records success/failure per `controller_type` with reward signals
- Tracks prediction error (MAE of forward model predictions)
- `should_switch_strategy()`: recommends switch after 5+ failures and alternative has >20% better success rate
- `StrategySwitcher.apply()`: changes `agent.controller_type` in-place
- `is_well_calibrated`: true when success rate is within 10% of average confidence

### Cultural Evolution (Phase 21)

Three engines manage emergent culture:
- **`LanguageDrift`**: records token frequency, advances generations every 100 ticks, replaces rare tokens with drifted variants
- **`EmergentNormsEngine`**: observes interactions (`action_type`, `outcome`), crystallizes norms after 5+ successes, tracks violations on conflicts
- **`RitualTransmission`**: creates rituals with named steps, transmits across generations with mutation (swap/duplicate/delete step), tracks transmission count

### Engine Integration (Phase 22)

All Phases 16–19 modules wired into `SimulationEngine` and `pipeline.py`:
- Per-agent `RedstoneLearner` initialized when `voxel_world` is present
- Per-agent `MetacognitiveMonitor` initialized on all agents
- `AdaptiveVoxelCNN` + `OnlinePerceptionTrainer` instantiated per agent in `AgentCognitionPhase`
- `RedstonePlanner` hooked into `HTNPlanner` goal generation
- `LanguageDrift`, `EmergentNormsEngine`, `RitualTransmission` owned by engine

### Multi-Agent Redstone Execution (Phase 23)

`SocialSystemsPhase` auto-forms cooperative projects:
- Detects agents with matching `build_redstone_circuit` goals
- Registers `RedstoneProject` when 2+ unassigned agents share pattern
- Assigns gatherer/builder/tester roles via `RedstoneProjectManager.assign_roles()`
- Uses `social_network` PageRank for leader selection

### Behaviour checks (Phase 24)

`evaluation.BEHAVIOUR_CHECKS` lists thresholds such as `strategy_switches >= 1` and
`norm_crystallization_count >= 1`. They say whether a behaviour occurred. The
thresholds are arbitrary and the number passed is not a measure of intelligence.

### Real-Time UI Extensions (Phase 25)

`build_snapshot()` enriched with collective state:
- Per-agent: `metacognitive_status` (current strategy, calibration), `redstone_patterns`
- Collective: `active_norms`, `language_drift_generation`, `language_drifted_tokens`, `rituals`, `redstone_projects`
- Web UI renders all of the above with animated badges and progress bars

### Performance Optimizations (Phase 26)

- `SimulationConfig.persist_interval`: configurable checkpoint frequency (default 1, can be N)
- Reduces per-tick SQLite write overhead for long runs
- Adaptive perception buffer reused per agent (not recreated per tick)

### Interactive TUI (Phase 27)

`TUIApp` provides terminal UI with slash commands:
- `/run [ticks]` — advance simulation
- `/runlive [ticks] [interval] [delay]` — live dashboard refresh
- `/test [pattern]` — run pytest subset
- `/benchmark [ticks] [scenarios]` — benchmark runner
- `/reset [scenario]` — engine reset
- `/snapshot [path]` — JSON export
- `/config` — show configuration
- `/help`, `/quit`
- Dashboard: status, resources, population, events, norms, projects

## Current Constraints

- Performance at scale is still limited by cognition-heavy per-agent work, neural training per tick, event creation, and repeated memory queries.
- Neural components add ~20–40% overhead per tick depending on agent count and model warm-up state.
- Seed sensitivity remains noticeable in long runs and benchmark scenarios.
- Web UI polls HTTP every 450ms; WebSocket streaming would reduce latency and server load.
- Godot interface remains a prototype.

## Extending the Project

When adding a new capability:

1. Implement the behavior in `village_sim/cognition/`, `village_sim/simulation/`, or `village_sim/world/`.
2. Wire it into the engine or pipeline in a way that preserves tick order.
3. Add focused tests under `tests/`.
4. Update docs only after the behavior and tests agree.
5. Update `plan.md` if the change advances the proto-AGI roadmap.

---

## Tier 2 & 3 Enhancements (Post-Phase 50)

### Myth Evolution (`MythEngine`)
- **Mutation**: successful myths (`prevalence > 0.5`) spawn child myths with mutated narratives at 8% rate.
- **Death**: myths with `prevalence < 0.05` are forgotten (removed from engine).
- **Conflict**: opposing-theme myths (danger vs. safety) reduce each other's prevalence.
- Triggered every 30 ticks in `SocialSystemsPhase`.

### Multi-Variable Experiment Design (`ExperimentDesigner`)
- Extracts up to 3 independent variables from hypothesis strings.
- Computes **Cohen's d** effect size and **Welch t-test** approximation.
- Completed results are stored in `completed_results[]`; agents can `attempt_replication()`.

### Forgetting Curves (`SemanticConsolidator`)
- Episodic memories decay exponentially: `survival_prob = exp(-0.02 * age * emotional_rescue)`.
- `emotional_intensity > 0.6` halves decay rate.
- Semantic consolidation adds `+0.15` confidence boost to rescued facts.

### Self-Modification Safety (`SelfModificationSafety`)
- **Rate limit**: max 3 modifications per 100 ticks per agent.
- **Rollback**: if `plan_success` drops by >0.15 since last adjustment, restore previous weights.
- **Constitutional rules**: `hunger`, `health`, `survival` traits cannot be self-modified.

### Cross-Modal Attention Binding (`AttentionEngine`)
- `_cross_modal_binding()` fuses visual, spatial, and social salience.
- When two or more modalities agree on a stimulus, the primary key gets multiplicative gain (1.2–1.3×).
- Creates `unified_threat` / `unified_opportunity` bound keys when all three modalities align.

### Plan Repair (`HTNPlanner`)
- When decomposition fails, `_attempt_plan_repair()` tries alternative methods before clearing the goal stack.
- Repair strategies per goal:
  - `get_food` → craft tool or fallback forage
  - `rest` → move to tavern instead of home
  - `explore` → safer nearby target
  - `socialize` → next-best social target

### Causal Abstraction & Transfer (`CausalEngine`)
- `abstract_subgraph(causes)` extracts a schema with inferred type (`threat_model`, `opportunity_model`, etc.).
- `transfer_to_domain(schema, mapping)` projects abstract edges into a new domain at 70% strength.
- `find_analogous_causes()` finds structurally similar causes via Jaccard overlap of downstream effects.

### Coalition Negotiation (`CoalitionNegotiator`)
- `Alliance` dataclass with negotiated terms (`no_attack_members`, `share_food`), trust pool, and violation log.
- `evaluate_defection()` checks actions against alliance terms; repeated violations dissolve the alliance.
- `distribute_benefits()` splits scalar benefits equally among members.

### Autonomous Curriculum (`AutonomousCurriculum`)
- `assess_gaps()` scans recent failures and missing rules to identify learning needs.
- `generate_curriculum()` builds a prerequisite graph (e.g., `gather_efficiency` → `crafting_basics`).
- Tracks progress per item; prerequisites must be completed before advancing.

### Cultural Revolution (`CulturalRevolutionEngine`)
- `detect_norm_conflict()` finds opposing norms (e.g., "do X" vs "don't X").
- `trigger_upheaval()` starts a 50-tick upheaval period.
- `tick_upheaval()` advances the revolution; upon resolution, synthesizes a new conditional norm.

---

## Public SDK (`village_sim.sdk`)

All external consumers (CLI, TUI, Web UI, benchmarks, tests) should import from the SDK rather than reaching into internal modules.

### Usage Example

```python
from village_sim.sdk import Simulation, ConfigBuilder

sim = Simulation.create(ConfigBuilder().agents(10).seed(42).build())
sim.run(ticks=100)

for handle in sim.agents.list():
    print(handle.name, handle.controller_type, handle.goal)

print(sim.metrics.compute())
sim.snapshot.write("snapshot.json")
sim.close()
```

### SDK Surface

| Class | Purpose |
|-------|---------|
| `Simulation` | Lifecycle (`create`, `step`, `run`, `reset`, `close`), event hooks (`on_tick`, `on_agent_death`) |
| `AgentHandle` | Read-only properties (`name`, `hunger`, `energy`, `beliefs`, `narrative_traits`) + controlled mutations (`set_controller`) |
| `AgentCollection` | `list()`, `get(id)`, `count()` |
| `WorldView` | `tick`, `hour_of_day`, `locations()`, `resources()` |
| `Metrics` | `compute()` → survival_rate, wellbeing, births, stability_score, etc. |
| `Snapshot` | `build()` → dict; `write(path)` → JSON file |
| `ConfigBuilder` | Fluent builder: `.agents(n)`, `.seed(s)`, `.scenario(name)`, `.database(path)`, etc. |
| `BenchmarkRunner` | `run(config, ticks, seeds, scenarios)` |

### Why SDK?
- **Stability**: internal refactoring does not break consumers.
- **Testability**: tests mock `Simulation` instead of `SimulationEngine` internals.
- **Discoverability**: new contributors understand the surface in 5 minutes.
- **Multi-tenancy**: supports remote deployment via REST/WebSocket without direct Python imports.

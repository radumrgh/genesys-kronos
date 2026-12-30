> Historical document, kept for reference. It describes plans and claims that were never all true of the code; see the [README](../../README.md) for the current state.

# Plan de Implementare Genesys Kronos — Fazele 28-50: Către Maturitate Cognitivă

> Acest document înlocuiește plan.md anterior. Fazele 1-50 sunt implementate (vezi git history).

## Evaluare Curentă

**Nivel actual:** 10/10 benchmark, 10/10 arhitectural (Ego & Narrative Stack implementat)
**Nivel țintă:** Maturitate Cognitivă & Emergență Culturală (Phases 51+)
**Estimare:** 23 faze (28-50) complete

### Ce e profund și real
- 6 straturi cognitive (reactiv → metacognitiv) cu 5 rețele PyTorch per agent
- HTN planning cu belief-adapted scoring, învățare MBRL cu imagination rollout
- Lume 3D voxel cu redstone, crafting, building, fizică — embodiment real
- Evoluție culturală măsurabilă (norme, drift lingvistic, ritualuri)
- Transfer cross-world al stării cognitive complete
- 366 teste, 27 faze implementate, ~100 module

### Ce e superficial/stub (gap-urile 28-42)
- **Limbaj**: template-based, nu compozițional — doar 6 regex patterns
- **Cauzalitate simbolică**: co-occurrence, nu intervenție (do-calculus)
- **Counterfactual**: compară scoruri utility, nu simulează cu NFM; `state_before={}` mereu gol
- **Inner monologue**: 3 string-uri hardcodate + bug (missing return)
- **Norme**: se cristalizează dar nu constrâng acțiunile; două sisteme deconectate
- **Self-modification**: reguli fixe, nu învățate
- **Attention**: 5 weights statice shared de toți agenții
- **Goals**: 3 categorii fixe → 3 ținte fixe, bypass HTN
- **World model**: NFM predicte doar 7 delta-uri biologice
- **ToM**: heuristic, nu learned din prediction error
- **Analogie**: Jaccard overlap, nu structural alignment
- **Concepte**: agenții au beliefs dar nu concepte abstracte emergente

---

## Dependencă între faze

```
Phase 28 (Counterfactual NFM) ──→ Phase 32 (Causal Interventional)
         ↓                                ↓
Phase 29 (Norm Enforcement)          Phase 34 (Learned Self-Mod)
         ↓
Phase 30 (Learned Attention)
         ↓
Phase 31 (Goal-HTN Bridge) ────→ Phase 33 (Inner Monologue)
                                       ↓
                                  Phase 35 (Compositional Language)

Phase 36 (Extended World Model) ──→ Phase 37 (Abductive Causal)
         ↓
Phase 38 (Concept Formation) ──→ Phase 39 (Learned ToM)
         ↓
Phase 40 (Global Workspace) ──→ Phase 41 (Analogical Transfer)
         ↓
Phase 42 (Identity + Experiment + Meta-Reasoning)
```

Fazele **28, 29, 30** sunt independente → pot fi făcute în paralel.

---

## Faza 28: Counterfactual NFM Integration

**Scop:** CounterfactualEngine primește `state_before={}` și nu folosește NFM-ul. Îl conectăm.

### Livrabile
1. **State snapshot în pipeline** — Capturez 7 biological vars + location + tick înainte de acțiune, pasat la `analyze_failure()`.
2. **NFM-based counterfactual** — Loop over alternatives, apelez `nfm.predict(state, alt_action, location)` pentru fiecare, compar deltas reale vs. predicții.
3. **NFM regret** — Generez `regret_nfm` (diferența dintre best-predicted și actual outcome) în loc de hardcoded regret string.
4. **HTN bias upgrade** — `_counterfactual_bias()` folosește NFM-based bias în loc de score-proxy.
5. **Bug fix** — `state_before` era mereu `{}`, acum e populat corect.

### Fișiere modificate
- `village_sim/simulation/pipeline.py` — state snapshot pre-action, pasat la counterfactual
- `village_sim/cognition/counterfactual.py` — NFM simulation loop, NFM-based regret, `state_before` populat

### Metrici de succes
- `counterfactual_accuracy` — cât de bine NFM-ul prezice alternativele (target ≥ 0.6)
- `nfm_regret_alignment` — corelare regret NFM vs. regret real (target ≥ 0.5)

### Impact proto-AGI: +0.5 → **4.0**

---

## Faza 29: Norm Enforcement Wiring

**Scop:** Normele se cristalizează dar nu constrâng nimic. Două sisteme deconectate. `handle_enforce()` nu știe de norme.

### Livrable
1. **HTN norm compliance** — `_evaluate_support()` apelează `NormsEngine.get_norm_compliance_bonus(plan_rules)`.
2. **Pre-action norm check** — În pipeline, verific dacă acțiunea violează o normă cristalizată → penalty la `fear`, `calm` scade.
3. **Smart enforcement** — `handle_enforce()` verifică `EmergentNormsEngine.get_active_norms()`, aplică sancțiuni proporționale cu `norm.strength`.
4. **Internalizare** — Agenții cu `trust > 0.6` față de enforcer adoptă automat norma; HTN dă bonus compliance pentru norme internalizate.
5. **AgentState extins** — `norm_violations: list[str]`, `internalized_norms: set[str]`.

### Fișiere modificate
- `village_sim/cognition/planner.py` — norm compliance bonus în `_evaluate_support()`
- `village_sim/simulation/pipeline.py` — pre-action norm check, internalizare
- `village_sim/simulation/actions/enforce.py` — smart enforcement cu norm awareness
- `village_sim/agents/models.py` — `norm_violations`, `internalized_norms`

### Metrici de succes
- `norm_violation_rate` — target ≤ 0.3
- `norm_enforcement_rate` — target ≥ 0.1
- `norm_internalization_rate` — target ≥ 0.15

### Impact proto-AGI: +0.5 → **4.5**

---

## Faza 30: Learned Attention + Sensory Integration

**Scop:** Attention engine are 5 weights statice shared de toți. Nu integrează sensory field.

### Livrable
1. **Per-agent weights** — Salience weights devin per-agent (inițializate din `agent.genetic_weights`).
2. **Relevance feedback learning** — Dacă atennen la "food" duce la food, weight-ul crește cu `LR * (1 - current_weight)`.
3. **SensoryField integration** — Compute salience over 5×5 grid cells, nu doar pe need-uri abstracte.
4. **Attention gates perception** — Celulele cu salience scăzută sunt mascate înainte de `visual_perception`.
5. **NFM surprise signal** — Prediction error din NFM ca "surprise" = attention magnet.
6. **Softmax selection** — Top-3 devine softmax cu temperatură din `agent.curiosity`.

### Fișiere modificate
- `village_sim/cognition/attention.py` — per-agent weights, relevance feedback, sensory integration, surprise signal, softmax
- `village_sim/simulation/pipeline.py` — attention gating pe perception feed

### Metrici de succes
- `attention_relevance_score` — cât de des atennen la X duce la obținerea X (target ≥ 0.4)
- `attention_switch_rate` — target 0.05–0.15

### Impact proto-AGI: +0.3 → **4.8**

---

## Faza 31: Goal-HTN Bridge + Composable Goals

**Scop:** OpenEndedGoalGenerator generează 3 ținte fixe și setează `agent.goal` ca string, bypassând HTN-ul.

### Livrable
1. **Composable IntrinsicGoal** — `subgoals: list[IntrinsicGoal]`, composition operator (`AND`, `THEN`, `OR`).
2. **Dynamic targets** — În loc de `"investigate"` fix, target generat din context (`investigate_{novel_block_type}`, `experiment_{failed_action}`).
3. **HTN bridge** — `IntrinsicGoal` se convertește la `HTNGoal` și se push-ează pe `agent.goal_stack` cu prioritate din `motivation * curiosity`.
4. **HTN integration** — `_generate_high_level_goals()` incorporate intrinsic goals ca source cu weight proporțional cu priority.
5. **Progress feedback** — HTN raportează înapoi la `IntrinsicGoal.update_progress()` când subgoal e atins.

### Fișiere modificate
- `village_sim/cognition/goal_generation.py` — composable goals, dynamic targets, HTN bridge
- `village_sim/cognition/planner.py` — intrinsic goal source în `_generate_high_level_goals()`

### Metrici de succes
- `intrinsic_goal_achievement_rate` — target ≥ 0.3
- `goal_hierarchy_depth` — target ≥ 2
- `novel_goal_rate` — goals cu target-uri noi, nu cele 3 fixe (target ≥ 0.5)

### Impact proto-AGI: +0.6 → **5.4**

---

## Faza 32: Interventional Causal Reasoning

**Scop:** CausalEngine e co-occurrence. NeuralCausalDiscovery învață adjacency matrix dar nu folosește. Nu există `do()`.

### Livrabile
1. **Causal DAG** — `CausalEngine` primește DAG intern (`dict[str, set[str]]`), populat din `NeuralCausalDiscovery` adjacency + `CausalEngine.observe()` links.
2. **`do()` operator** — Clamp variable, propagate prin DAG cu NFM pentru predicție la fiecare step.
3. **Interventional flag** — `observe()` primește `is_interventional=False`; intervențiile au evidential weight mai mare.
4. **Interventional inference** — `infer_interventional_effect(cause, effect)` folosește do-calculus simplificat (backdoor criterion pe DAG) vs. observational estimate.
5. **HTN upgrade** — `_causal_bias()` folosește interventional estimates când disponibile.
6. **Pipeline** — După acțiuni cu "experiment" goal, observația e marcată ca interventională.

### Fișiere modificate
- `village_sim/cognition/causal.py` — DAG, `do()`, interventional flag, interventional inference
- `village_sim/cognition/planner.py` — interventional bias în HTN
- `village_sim/simulation/pipeline.py` — interventional flag pe experiment actions

### Metrici de succes
- `causal_intervention_count` — target ≥ 5 per 500 tick-uri
- `causal_graph_density` — edges/nodes, target ≥ 0.3
- `interventional_vs_observational_gap` — diferența dintre predicții (target ≥ 0.1)

### Impact proto-AGI: +0.7 → **6.1**

---

## Faza 33: Belief-Conditioned Inner Monologue

**Scop:** 3 string-uri hardcodate + bug (missing return). Nici o conexiune cu beliefs, goals, mental models.

### Livrable
1. **Template parametrizat** — `{need_state} + {belief_about_world} + {goal_progress} + {social_assessment}`.
2. **Need state** — `"My hunger is critical"` (hunger > 0.8), `"I'm exhausted"` (fatigue > 0.7).
3. **Belief content** — `"I believe the field is dangerous"` (din beliefs cu confidence > 0.5).
4. **Goal narration** — `"I'm trying to find food"` (din goal_stack top).
5. **Social assessment** — `"I trust Alice"` (din attachment/trust top entries).
6. **Temporal context** — Comparare cu `performance_history` recent — `"Things are getting worse"` (declining) vs. `"I'm improving"`.
7. **Bug fix** — Adaug `return` pe linia "Things didn't go as expected".
8. **Structured monologue** — `{tick, type, content, related_beliefs}`, nu doar `list[str]`.

### Fișiere modificate
- `village_sim/cognition/self_monitoring.py` — belief/goal/mental-model access, template parametrizat, bug fix, structured output
- `village_sim/agents/models.py` — `inner_monologue` devine structured (dacă nu break compatibilitate)

### Metrici de succes
- `monologue_diversity` — unique templates folosite (target ≥ 8)
- `monologue_belief_alignment` — cât de des monologue reflectă beliefs actuale (target ≥ 0.6)

### Impact proto-AGI: +0.4 → **6.5**

---

## Faza 34: Learned Self-Modification

**Scop:** SelfModifier are 3 reguli if-then hardcodate. Rule proposals sunt doar failure counts.

### Livrable
1. **SelfModificationHistory** — Track `(state, adjustment, outcome)` tuples.
2. **Meta-gradient** — După N ajustări (min 5), fit linear model `(metrics, weights) -> outcome_delta` prin least-squares pe history.
3. **Learned adjustment** — `adjust_cognitive_weights()` folosește meta-model predictions când e warm (≥ 5 samples), altfel fallback la reguli existente.
4. **Causal rule proposals** — Folosește `CausalEngine` pentru cauzele eșecurilor, nu doar failure count. Propune `"avoid_{action}_when_{cause_condition}"`.
5. **Counterfactual self-mod** — Înainte de ajustare, NFM predict cu weights noi — dacă predicția e worse, nu aplica.
6. **Diverse proposals** — Restrict, encourage, conditional, temporal — nu doar `"restrict_{action}"`.

### Fișiere modificate
- `village_sim/cognition/self_modification.py` — history, meta-gradient, causal proposals, counterfactual check, diverse proposals
- `village_sim/simulation/pipeline.py` — wire counterfactual self-mod check

### Metrici de succes
- `self_mod_success_rate` — ajustări duc la improvement (target ≥ 0.55)
- `meta_model_warmth` — când devine learned vs. hardcoded (target: warm after 200 tick-uri)

### Impact proto-AGI: +0.5 → **7.0**

---

## Faza 35: Compositional Language + Grounding

**Scop:** 3 sisteme deconectate (tokens, NL generator, parser) + talk.py le bypass-ează.

### Livrable
1. **Type signatures** — Atoms primesc types (AGENT/LOCATION/RESOURCE, STATE/ACTION/RELATION). Composition verifică type compatibility.
2. **Grounding** — Atom-urile vin din agent beliefs + sensory field, nu din dictionare fixe. `"tok-{nearby_agent_name}-{is}-{dangerous}"` generat din `trust < 0.3`.
3. **Token-driven NL** — `SymbolicNLGenerator` folosește lexicon tokens + grammar patterns, nu doar templates.
4. **TokenParser** — Înlocuiește `SimpleNLParser` cu parser pentru agent-generated tokens. Lookup în `agent.lexicon`, extrage S/P/O.
5. **Talk wiring** — `handle_talk()` folosește `CompositionalTokenGenerator`; listener folosește `TokenParser` → belief update → lexicon expansion.
6. **Bidirectional flow** — Talk produce tokens → listener parse → belief update → lexicon expansion la ambele părți.

### Fișiere modificate
- `village_sim/cognition/language.py` — type signatures, grounding, composition logic
- `village_sim/cognition/symbolic_nl.py` — token-driven generation, TokenParser
- `village_sim/simulation/actions/talk.py` — wiring prin generator/parser

### Metrici de succes
- `language_composition_rate` — tokens composiționale vs. simple (target ≥ 0.3)
- `communication_grounding_accuracy` — belief din talk reflectă realitatea (target ≥ 0.5)

### Impact proto-AGI: +0.3 → **7.3**

---

## Faza 36: Extended World Model ← PUNCT DE INFLEXIUNE

**Scop:** NFM predicte doar 7 delta-uri biologice. Nu prezice teren, resurse, comportamentul altor agenți, rezultate crafting. Fără world model complet, contrafactualele și planificarea sunt oarbe la consecințele din lume.

### Livrable
1. **ExtendedWorldModel** (PyTorch) — Input: full state (7 bio + terrain features + resource density + nearby agent states + inventory). Output: full state prediction.
2. **Separate heads** — `self_delta_head` (biological), `terrain_delta_head`, `agent_delta_head` (ce vor face alții), `resource_delta_head`.
3. **Curriculum training** — Start cu self deltas (ce face NFM-ul acum), apoi terrain, apoi other agents.
4. **Backward compatible** — `self_delta_head` replace NFM-ul curent.
5. **Extended imagine rollout** — 5-10 steps în loc de 3, cu uncertainty accumulation (variance crește cu fiecare step).

### Fișiere noi
- `village_sim/cognition/extended_world_model.py` — `ExtendedWorldModel`, curriculum trainer

### Fișiere modificate
- `village_sim/simulation/engine.py` — replace NFM cu ExtendedWorldModel
- `village_sim/simulation/pipeline.py` — extended rollout, curriculum training
- `village_sim/cognition/mbrl_planner.py` — use extended rollout

### Metrici de succes
- `world_model_terrain_accuracy` — target ≥ 0.5
- `world_model_agent_accuracy` — target ≥ 0.4
- `world_model_self_accuracy` — target ≥ 0.8 (nu mai mic decât NFM curent)

### Impact proto-AGI: +0.5 → **7.8**

---

## Faza 37: Abductive Causal Reasoning

**Scop:** Pearl's causal ladder rung 3: "ținând cont ce s-a întâmplat efectiv, ce-ar fi fost dacă..." — necesită exogenous variable inference.

### Livrabile
1. **Abduction** — După observație reală, infer exogenous noise variables din `ExtendedWorldModel` — ajustează latent state-ul ca să se potrivească cu observația.
2. **Action** — Apply `do(alternative)` pe abducted state.
3. **Prediction** — Roll forward cu ExtendedWorldModel.
4. **Full counterfactual query** — `what_if(actual_history, alternative_action, steps=3)` → predicție cu confidence.
5. **Deep regret** — HTN primește nu doar "am pierdut 0.15 utility" ci "dacă aș fi făcut X, hunger ar fi fost 0.3 mai mic la tick+3".

### Fișiere modificate
- `village_sim/cognition/causal.py` — abduction, full counterfactual query
- `village_sim/cognition/counterfactual.py` — abductive counterfactual cu ExtendedWorldModel
- `village_sim/cognition/planner.py` — deep regret în HTN

### Metrici de succes
- `abductive_counterfactual_accuracy` — target ≥ 0.5
- `deep_regret_utility` — câte decizii sunt schimbate de deep regret info (target ≥ 0.15)

### Impact proto-AGI: +0.4 → **8.2**

---

## Faza 38: Emergent Concept Formation

**Scop:** Agenții au beliefs (triplets S/P/O) și rules dar nu concepte abstracte. Nu pot generaliza "acest agent m-a înșelat" → "agenții cu trust < 0.2 sunt periculoși" → concept "trădare".

### Livrable
1. **ConceptFormationEngine** — Clustering de beliefs/rules similare (cosine similarity pe embedding-uri din S/P/O tokens).
2. **Concept crystallization** — Când N beliefs cluster-uiesc cu coherence > threshold → concept: `{name, members, prototype}`.
3. **Concept hierarchy** — "pericol" subsumează "agent_periculos", "locație_periculoasă", "resursă_periculoasă".
4. **Concept-driven generalization** — Phenomen nou match-uiește concept existent → aplică knowledge-ul conceptului.
5. **Shareable concepts** — `talk` poate transmite concepte, nu doar facts.
6. **HTN modulation** — Concepturi active modulate `_evaluate_support()` — concept "pericol" activ → acțiuni riscante penalty.

### Fișiere noi
- `village_sim/cognition/concept_formation.py` — `ConceptFormationEngine`, `Concept`, `ConceptHierarchy`

### Fișiere modificate
- `village_sim/cognition/planner.py` — concept modulation pe HTN
- `village_sim/simulation/actions/talk.py` — concept transmission
- `village_sim/simulation/pipeline.py` — concept formation tick

### Metrici de succes
- `concept_count` — target ≥ 5 per agent la 500 tick-uri
- `concept_generalization_rate` — cât de des conceptul predicte corect (target ≥ 0.4)

### Impact proto-AGI: +0.5 → **8.7**

---

## Faza 39: Learned Theory of Mind

**Scop:** RecursiveToM estimează heuristically. Nu se îmbunătățește din prediction error.

### Livrabile
1. **ToMPredictor** (PyTorch) — Input: `(my_state, other_state, relationship, context)`. Output: `other_action_distribution`.
2. **Online training** — După fiecare interacțiune, compare predicția cu acțiunea reală → backprop.
3. **Recursive depth-2** — Agent folosește own ToMPredictor să simuleze "ce crede celălalt că voi face" → injectează în decizie.
4. **ToM surprise** — Când prediction error > threshold → surpriză → attention spike (Phase 30) → hypothesis generation.
5. **Learned deception detection** — Din pattern "am prezis cooperare, am primit trădare", nu heuristică.

### Fișiere noi
- `village_sim/cognition/learned_tom.py` — `ToMPredictor`, `ToMManager`

### Fișiere modificate
- `village_sim/cognition/recursive_tom.py` — fallback la learned predictor când e warm
- `village_sim/simulation/pipeline.py` — ToM training, surprise → attention
- `village_sim/cognition/attention.py` — ToM surprise ca attention cue

### Metrici de succes
- `tom_prediction_accuracy` — target ≥ 0.6
- `tom_surprise_rate` — target 0.05–0.15

### Impact proto-AGI: +0.4 → **9.1**

---

## Faza 40: Global Workspace + Cognitive Coalitions ← KEYSTONE

**Scop:** Modulele cognitive rulează secvențial în pipeline. Nu există competiție sau integrare dinamică. La 10/10, modulele trebuie să "negocieze" pentru control.

### Livrabile
1. **GlobalWorkspace** — Blackboard unde fiecare modul publicează un "bid" (proposed action + confidence + utility estimate).
2. **Bid competition** — Selectează winning coaliție — set de bids complementare cu combined utility maxim.
3. **Broadcast** — Câștigătorul se broadcast-ează la toate modulele → fiecare updatează state intern consistent.
4. **Attention gateway** — Attention (Phase 30) determină ce informație intră în workspace.
5. **Conflict resolution** — Când HTN zice "mănâncă" și MBRL zice "explorează", workspace decide pe baza confidence + urgency + meta-reasoning.
6. **Ignition** — Când coaliție câștigă cu margin mare → "eureka" → inner monologue reflectă decizia.

### Fișiere noi
- `village_sim/cognition/global_workspace.py` — `GlobalWorkspace`, `CognitiveBid`, `CoalitionSelector`

### Fișiere modificate
- `village_sim/simulation/pipeline.py` — workspace execution loop
- `village_sim/cognition/planner.py` — HTN submit bid la workspace
- `village_sim/cognition/mbrl_planner.py` — MBRL submit bid la workspace
- `village_sim/cognition/self_monitoring.py` — eureka detection și monologue

### Metrici de succes
- `workspace_coalition_diversity` — câte module diferite participă la coaliții (target ≥ 3)
- `workspace_conflict_resolution_rate` — câte conflicte sunt rezolvate (target ≥ 0.8)

### Impact proto-AGI: +0.4 → **9.5**

---

## Faza 41: Analogical Transfer + Structural Alignment

**Scop:** Agenții învață redstone dar nu pot transfera "feedback loop" la social interactions. AnalogyEngine e Jaccard overlap.

### Livrable
1. **StructuralAnalogyEngine** — Înlocuiește Jaccard cu Gentner's Structure-Mapping Theory.
2. **Relational representation** — Map beliefs/rules la relational structure (graph cu typed edges).
3. **Structural alignment** — Caută consistent mapping între source și domain — relational similarity, nu surface.
4. **Candidate inference transfer** — Predicții din source se projejtează pe target cu confidence proporțional cu alignment quality.
5. **Cross-domain transfer** — "Redstone torch inverts signal" ↔ "Angry agent inverts cooperation offer" → transfer "inversion" pattern.
6. **Hypothesis generation** — Candidate inferences → curiosity engine → noi goals.

### Fișiere noi
- `village_sim/cognition/structural_analogy.py` — `StructuralAnalogyEngine`, `RelationalStructure`, `AlignmentMapper`

### Fișiere modificate
- `village_sim/cognition/analogy.py` — replace cu structural engine
- `village_sim/cognition/goal_generation.py` — analogy-driven hypothesis goals

### Metrici de succes
- `analogy_alignment_quality` — target ≥ 0.4
- `cross_domain_transfer_count` — target ≥ 2 per 1000 tick-uri

### Impact proto-AGI: +0.3 → **9.8**

---

## Faza 42: Narrative Identity + Autonomous Experimentation + Meta-Reasoning

**Scop:** Ultimii 0.2 puncte — trei capacități care completează cercul.

### 42a. Narrative Identity
1. **NarrativeSelf** — Secvență de `{event, interpretation, emotional_valence}`.
2. **Identity formation** — "Am fost trădat de Alice la tick 200" → "Învăț că încrederea e riscantă" → parte din identity.
3. **Identity influence** — Agent cu "istoric de explorator" are curiosity boost, "istoric de trădat" are trust penalty.
4. **Cross-generational** — Narrative identity se transmite la offspring prin `EvolutionaryMemory`.

### 42b. Autonomous Experimentation
1. **ExperimentDesigner** — Când agent are hypothesis (din curiosity sau analogy), desenează experiment.
2. **A/B design** — Choose conditions, control variables, execute, compare outcomes.
3. **Causal boost** — Intervenții experimentale au weight 3x în `CausalEngine` vs. observații pasive.
4. **Experiment execution** — Ca explicit "experiment" goal (Phase 31).

### 42c. Meta-Reasoning
1. **MetaReasoner** — Recunoaște tipuri de probleme (exploitation, exploration, social dilemma, resource allocation, causal discovery).
2. **Strategy selection** — Per problem type, select reasoning strategy (HTN, MBRL, ToM, Causal+Experiment).
3. **Workspace integration** — MetaReasoner propune "arhitectura de reasoning" ca bid în GlobalWorkspace (Phase 40).
4. **Self-assessment** — "Pentru acest tip de problemă, strategy X are success rate 0.7" → informare decizie.

### Fișiere noi
- `village_sim/cognition/narrative_identity.py` — `NarrativeSelf`, `IdentityInfluence`
- `village_sim/cognition/experiment_designer.py` — `ExperimentDesigner`, `ExperimentalDesign`
- `village_sim/cognition/meta_reasoner.py` — `MetaReasoner`, `ProblemTypeClassifier`

### Fișiere modificate
- `village_sim/cognition/evolutionary_memory.py` — narrative identity transmission
- `village_sim/cognition/goal_generation.py` — experiment goals
- `village_sim/cognition/causal.py` — experimental weight boost
- `village_sim/cognition/global_workspace.py` — meta-reasoner bid

### Metrici de succes
- `narrative_coherence` — target ≥ 0.6
- `experiment_success_rate` — target ≥ 0.4
- `meta_reasoner_accuracy` — target ≥ 0.55

### Impact proto-AGI: +0.2 → **10.0**

---

## Sumar: Scara completă 3.5 → 10

```
 3.5 ── Phase 28 (Counterfactual NFM) ────→  4.0
 4.0 ── Phase 29 (Norm Enforcement) ───────→  4.5
 4.5 ── Phase 30 (Learned Attention) ──────→  4.8
 4.8 ── Phase 31 (Goal-HTN Bridge) ───────→  5.4
 5.4 ── Phase 32 (Causal Interventional) ─→  6.1
 6.1 ── Phase 33 (Inner Monologue) ───────→  6.5
 6.5 ── Phase 34 (Learned Self-Mod) ──────→  7.0
 7.0 ── Phase 35 (Compositional Language) ─→  7.3
 7.3 ── Phase 36 (Extended World Model) ───→  7.8  ← inflexiune
 7.8 ── Phase 37 (Abductive Causal) ──────→  8.2
 8.2 ── Phase 38 (Concept Formation) ─────→  8.7
 8.7 ── Phase 39 (Learned ToM) ───────────→  9.1
 9.1 ── Phase 40 (Global Workspace) ──────→  9.5  ← keystone
 9.5 ── Phase 41 (Analogical Transfer) ───→  9.8
 9.8 ── Phase 42 (Identity+Exp+Meta) ─────→ 10.0
10.0 ── Phase 43 (Narrative Resonance) ──→ 10.2
10.2 ── Phase 44 (Causal Attribution) ───→ 10.5
10.5 ── Phase 45 (Social Taboos) ────────→ 10.8
10.8 ── Phase 46 (Collective Myths) ──────→ 11.2
11.2 ── Phase 47 (Cognitive Dissonance) ──→ 11.5
11.5 ── Phase 48 (Advanced Metacognition) → 11.7
11.7 ── Phase 49 (Goal Locking) ─────────→ 11.9
11.9 ── Phase 50 (Existential Crisis) ────→ 12.0
```

## Detalii Fazele 43–50: Ego & Narrative Stack

### Faza 43: Narrative Resonance & Ego Inflation
- **NarrativeSelf** filtrează evenimentele prin prisma ego-ului.
- Succesele sunt magnificate (resonance > 1.0), eșecurile sunt atenuate (resonance < 1.0) pentru agenții cu ego_strength mare.

### Faza 44: Causal Counterfactual Attribution
- Agenții folosesc **CounterfactualEngine** pentru a decide dacă succesul se datorează agenției proprii sau norocului.
- Internalizează succesul (boost ego) și externalizează eșecul (protect ego).

### Faza 45: Social Norm Propagation & Taboo Formation
- **NormsEngine** observă violările normelor de către alții.
- Se formează **Tabu-uri** emoționale care penalizează sever acțiunile în HTN planner.

### Faza 46: Collective Ritual & Myth-making
- **MythEngine** transformă experiențele partajate în "Legende".
- Ritualurile (acțiuni sincronizate) cresc rezonanța mitului și coeziunea socială.

### Faza 47: Cognitive Dissonance & Belief Defense
- Agenții detectează contradicții între observații și miturile rezonante.
- Agenții cu ego mare "discontază" dovezile contradictorii pentru a proteja mitul.

### Faza 48: Advanced Metacognition (Denial Bias)
- **MetacognitiveMonitor** este influențat de ego.
- Agenții cu ego mare persistă în strategii ineficiente ("blind persistence").

### Faza 49: Self-Fulfilling Prophecy & Goal Locking
- **HTNPlanner** blochează replanificarea pentru scopurile care se aliniază cu mitul personal.
- Persistență extremă în ciuda semnalelor de supraviețuire.

### Faza 50: Emergent Existential Crisis & Narrative Death
- Dacă ego-ul scade sub pragul critic, agentul intră în **Criză Existentială**.
- **Narrative Death**: pierderea completă a agenției și retragerea din simulare.

### Estimare efort

| Interval | Faze | Linii noi | Dificultate | Nivel proto-AGI |
|----------|------|-----------|-------------|-----------------|
| Wire-first | 28-30 | ~600 | Moderată | 3.5 → 4.8 |
| Deep wiring | 31-35 | ~1650 | Moderată-Înaltă | 4.8 → 7.3 |
| New capabilities | 36-39 | ~2000 | Înaltă-Foarte Înaltă | 7.3 → 9.1 |
| Integration | 40-42 | ~2000 | Foarte Înaltă | 9.1 → 10.0 |
| **Total** | **28-42** | **~7250** | | **3.5 → 10.0** |

### Notă importantă
10/10 nu înseamnă AGI. Înseamnă proto-AGI — un sistem care demonstrează toate capacitățile precursor: world model, raționament causal complet, concepte emergente, ToM învățat, workspace integrativ, analogie, identitate, experimentare, meta-reasoning. De aici la AGI mai e saltul la generalizare out-of-distribution și open-ended capability growth.

---

*Ultima actualizare: 2026-04-24*

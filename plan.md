# Plan de Implementare Genesys World — Către Proto-AGI

> Acest document înlocuiește orice planuri, handoff-uri sau roadmap-uri anterioare.

## Evaluare de Start

**Nivel actual:** Simulare multi-agent symbolică avansată (HTN, utility, belief revision, ToM, meta-learning slab, curiosity, causal/counterfactual stubs).
**Nivel țintă:** Proto-AGI — autonomie în generarea de scopuri, generalizare cross-domain, raționament profund și comunicare complexă.
**Estimare:** 5 faze, ~12–18 luni (solo sau echipă mică).

---

## Faza 1: Fundație Predictivă (luni 1–2)

**Scop:** Înlocuim logica hardcodată cu modele predictive, astfel încât agenții să învețe dinamic cum funcționează lumea.

### Livrabile
1. **Neural Forward Model (NFM)** — MLP online care prezice `delta_hunger`, `delta_energy`, `delta_health`, `reward` dat fiind `(state, action)`.
2. **Hierarchical Memory** — Refactorizare SQLite event log în:
   - *Episodic:* evenimente brute (ultimele 100).
   - *Semantic:* fapte abstracte extrase prin clustering.
   - *Procedural:* reguli validate și consolidate.
3. **Advanced Benchmarking** — Agenți-baseline (random, greedy, optimal-oracle) pentru măsurare obiectivă.

### Metrici de succes
- NFM atinge MAE < 0.05 pe predicția de energie/hunger după 500 tick-uri.
- Agenții cu memorie ierarhică au `plan_success_rate` cu >15% mai mare decât greedy în scenariul "shortage".

### Status: ✅ IMPLEMENTAT (2026-04-23)

**Fișiere noi:**
- `village_sim/cognition/forward_model.py` — MLP online per-agent (PyTorch), manager central, replay buffer, antrenare mini-batch.
- `village_sim/memory/hierarchical_memory.py` — `SemanticConsolidator` (extrage fapte din evenimente), `HierarchicalMemory` (fațadă unificată episodic/semantic/procedural).
- `village_sim/simulation/baselines.py` — Controllere Random, Greedy, Oracle.
- `tests/test_phase1.py` — 12 teste unitare pentru NFM, memorie ierarhică și baseline-uri.

**Fișiere modificate:**
- `village_sim/simulation/engine.py` — adăugat `ForwardModelManager`.
- `village_sim/simulation/pipeline.py` — înregistrare experiențe NFM înainte/după acțiune, training step per tick, consolidare semantică în ReflectionPhase, suport pentru `controller_type` baseline.
- `village_sim/agents/models.py` — adăugat `controller_type` și `health` în `_state_snapshot`.
- `village_sim/memory/store.py` — expus `HierarchicalMemory` ca proprietate.
- `village_sim/simulation/benchmark.py` — adăugat `run_baseline_comparison()`.

**Testare:** 73 teste trec (61 existente + 12 noi).

---

## Faza 2: Percepție și Acțiune Extinsă (luni 2–4)

**Scop:** Agenții percep raw spatial patterns și pot inventa acțiuni noi.

### Livrabile
1. **Sensory Field** — Matrice locală `5x5` sau `7x7` cu tipuri de teren, prezență agenți, stimuli, resurse. Agenții procesează grid, nu primesc liste pre-digerate.
2. **Action Invention** — Sistem de compunere a primitivelor (`move`, `gather`, `talk`) în macro-acțiuni secvențiale. O secvență de 3+ primitive cu succes repetat devine acțiune de nivel înalt în planner.
3. **A* Pathfinding** — Înlocuim `step_toward()` Manhattan cu A* și obstacle avoidance, folosind beliefs despre pericole ca cost pe muchii.

### Metrici de succes
- Agenții navighează eficient într-un mediu cu obstacole dinamice folosind A*.
- Cel puțin 3 macro-acțiuni noi sunt descoperite spontan într-o rulare de 2000 tick-uri.

### Status: ✅ IMPLEMENTAT (2026-04-23)

**Fișiere noi:**
- `village_sim/cognition/perception.py` — `SensoryFieldGenerator` care construiește grid local `5x5` cu terrain codes, prezență agenți, stimuli, resource levels. Metodă `flatten()` pentru rețele neuronale.
- `village_sim/cognition/action_invention.py` — `ActionInventionTracker` care înregistrează primitive, scanează secvențe non-overlapping și promovează macro-acțiuni după 3+ repetiții cu succes. `AgentActionInvention` manager central.
- `village_sim/world/pathfinding.py` — `AStarPathfinder` cu costuri de teren bazate pe beliefs de pericol, obstacle avoidance (quarry borders), și suport pentru goal-in-obstacle.
- `tests/test_phase2.py` — 13 teste unitare pentru percepție, inventare acțiuni și A*.

**Fișiere modificate:**
- `village_sim/agents/models.py` — adăugat `discovered_macros` și `recent_primitive_actions` în `AgentState` (cu serializare).
- `village_sim/simulation/engine.py` — adăugat `pathfinder` (AStarPathfinder) și `action_invention` (AgentActionInvention).
- `village_sim/simulation/pipeline.py` — generare `SensoryField` per agent înainte de planificare, înregistrare primitive pentru action invention, promovare macro-uri în ReflectionPhase.
- `village_sim/simulation/actions/move.py` — folosește `pathfinder.next_step()` cu danger beliefs în loc de `step_toward()` Manhattan.
- `village_sim/simulation/action_handler.py` — acceptă `pathfinder` opțional.

**Testare:** 86 teste trec (73 existente + 13 noi). Zero regresii.

---

## Faza 3: Planificare și Învățare Generală (luni 4–8)

**Scop:** Planificarea devine learned, nu hardcodată. Agenții adaptează strategii la scenarii noi.

### Livrabile
1. **Model-Based RL Planner** — Policy network (sau tree search cu NFM, gen MuZero-light) care înlocuiește treptat HTN hardcodat. HTN rămâne fallback.
   - Input: state vector (needs, beliefs, sensory field).
   - Output: acțiune primitivă sau macro-acțiune.
   - Antrenare: PPO sau Dreamer-style latent world model.
2. **Deep Meta-Learning** — Înlocuim SGD-ul superficial cu un sistem care învață o reprezentare a contextului și ajustează *arhitectura de decizie* (ex: cât de mult să asculte de ToM vs. utility) în funcție de mediu.
3. **Neural Causal Discovery** — Înlocuim co-occurrence counting cu un model care învață structuri cauzale (ex: GNN pe variabile de stare) și poate răspunde la intervenții.

### Metrici de succes
- Agent MBRL atinge survival rate >80% într-un scenariu never-before-seen fără ajustare manuală.
- Causal engine prezice corect efectul unei intervenții noi în >70% din cazuri.

### Status: ✅ IMPLEMENTAT (2026-04-23)

**Fișiere noi:**
- `village_sim/cognition/mbrl_planner.py` — `MBRLPlanner` (Actor-Critic + Imagination), `StateEncoder` (124-dim), `MBRLManager`. Policy network alege acțiunea prin simulare cu NFM (când e warm) sau prin sampling (când e cold). Antrenare online cu Actor-Critic.
- `village_sim/cognition/deep_meta_learning.py` — `DeepMetaLearner` cu `_ContextEmbeddingNet` care mapează contextul mondial (6 features) în 7 modulation weights pentru genetic traits. Manager central.
- `village_sim/cognition/neural_causal.py` — `NeuralCausalDiscovery` cu GNN vectorizat care învață soft adjacency matrix între 7 variabile de stare. Message passing pentru predicția deltas. Manager central.
- `tests/test_phase3.py` — 14 teste pentru MBRL (state encoder, networks, planner, reward, manager).
- `tests/test_phase3_meta_causal.py` — 12 teste pentru Deep Meta-Learning și Neural Causal Discovery.

**Fișiere modificate:**
- `village_sim/simulation/engine.py` — adăugat `mbrl_manager`, `deep_meta_manager`, `neural_causal_manager`.
- `village_sim/simulation/pipeline.py` — 
  - Suport pentru `controller_type == "mbrl"` care folosește `MBRLPlanner.choose_action()` în loc de HTNPlanner.
  - Înregistrare tranziții pentru MBRL training (toți agenții, inclusiv cei cognitive).
  - Înregistrare tranziții state→delta pentru Neural Causal Discovery.
  - Deep Meta-Learning aplică modulation weights asupra `genetic_weights` la fiecare 10 tick-uri.
  - Training steps pentru toate cele 3 modele la finalul fiecărui tick.
- `village_sim/agents/models.py` — `controller_type` acceptă acum și `"mbrl"`.

**Testare:** 112 teste trec (86 existente + 26 noi). Zero regresii. Notă: testele de integrare sunt mai lente (~100s total) din cauza antrenării GNN per tick.

---

## Faza 4: Limbaj, Social și ToM Recursiv (luni 8–12)

**Scop:** Comunicare complexă, societate emergentă, raționament strategic profund.

### Livrabile
1. ~~LLM Gateway (opțional)** — *Respins de utilizator; rămânem la ML simplu și sisteme simbolice.*~~
2. **Social Network Graph** — Reprezentare grafică a relațiilor (nod = agent, muchie = tip + putere). Propagare reputație (PageRank-like) și detectare comunități.
3. **Recursive ToM** — Agenții mențin modele despre ce cred alții despre ei, și pot rula simulări mentale de adâncime 2–3 pentru strategii de negociere sau dezinformare.

### Metrici de succes
- Doi agenți negociază un trade complex (>2 resurse) folosind ToM recursiv.
- Comunități/clanuri emergente se formează spontan pe baza graficului social.

### Status: ✅ IMPLEMENTAT (2026-04-23)

**Fișiere noi:**
- `village_sim/agents/social_network.py` — `SocialNetworkGraph` cu PageRank reputation propagation (damping 0.85), label propagation community detection, clustering coefficient, degree centrality.
- `village_sim/agents/social_network_builder.py` — `SocialNetworkBuilder` reconstruiește graful din relațiile agenților (trust, attachment, resentment, family).
- `village_sim/cognition/recursive_tom.py` — `RecursiveTheoryOfMind` cu simulări mentale de adâncime 2–3: negociere (predict accept/counter), dezinformare (detect/adopt prob), alianțe (value/risk/net). Update recursive model: "I believe that you believe that I..."
- `tests/test_phase4.py` — 14 teste pentru Social Network Graph, Builder și Recursive ToM.

**Fișiere modificate:**
- `village_sim/simulation/engine.py` — adăugat `social_network` (SocialNetworkGraph).
- `village_sim/simulation/pipeline.py` — 
  - Rebuild Social Network la fiecare 20 tick-uri în ReflectionPhase.
  - Logare top reputation + număr de comunități.
  - Recursive ToM: simulare alianță și update model recursiv la fiecare 15 tick-uri.
- `plan.md` — marcat LLM Gateway ca respins (ML simplu only).

**Testare:** 126 teste trec (112 existente + 14 noi). Zero regresii.

---

## Faza 5: Autonomie și Auto-Modificare (luni 12–18+)

**Scop:** Sistemul devine autonom în scopuri, arhitectură și evoluție.

### Livrabile
1. **Open-Ended Goal Generation** — Modul de "intrinsic motivation" care generează scopuri noi pe baza:
   - Information gain (curiozitate epistemică).
   - Competence gain (stăpânire de noi macro-acțiuni).
   - Social connection (formarea de alianțe).
2. **Self-Modification** — Agenții ajustează propriile ponderi cognitive și pot propune modificări ale regulilor mondiale (ex: vot pentru noi legi).
3. **Multi-World Transfer** — Agenții antrenați într-un sat pot fi "mutați" într-un mediu cu topologie diferită (insulă, munte) și își păstrează competențele de bază fără reantrenare completă.

### Metrici de succes
- Într-o simulare de 5000 tick-uri, >30% din scopurile urmărite de agenți sunt generate intern, nu hardcodate.
- Transfer de agenți într-o lume nouă: survival rate >60% în primele 500 tick-uri.

### Status: ✅ IMPLEMENTAT (2026-04-23)

**Fișiere noi:**
- `village_sim/cognition/goal_generation.py` — `OpenEndedGoalGenerator` cu 3 surse de motivație intrinsecă: information gain (novelty + sensory entropy), competence gain (macro-action discovery + plan success), social connection (PageRank + community belonging). Generează `IntrinsicGoal`-uri care pot override HTN stack când prioritatea > 0.5. Timeout 200 tick-uri, max 5 scopuri active.
- `village_sim/cognition/self_modification.py` — `SelfModifier`: ajustează `genetic_weights` pe baza performanței recente (plan success, survival, efficiency). Sistem democratic de propuneri și votare a regulilor mondiale la fiecare 100 tick-uri.
- `village_sim/cognition/transfer.py` — `AgentCognitiveState` extrage și restaurează starea învățată (forward model, MBRL, meta-learning, causal GNN, beliefs, mental models). `MultiWorldTransfer` evaluează transferul în topologii noi (island, mountain).
- `tests/test_phase5.py` — 14 teste pentru goal generation, self-modification, transfer.

**Fișiere modificate:**
- `village_sim/simulation/engine.py` — adăugat `goal_generator_manager` și `self_modifier`.
- `village_sim/simulation/pipeline.py` — 
  - Generare scopuri intrinseci la fiecare tick în AgentCognitionPhase.
  - Override HTN stack cu acțiunea intrinsecă când prioritatea este ridicată.
  - Self-modification la fiecare 25 tick-uri în ReflectionPhase.
  - Propuneri și vot democratic de reguli la fiecare 100 tick-uri.

**Testare:** 140 teste trec (126 existente + 14 noi). Zero regresii.

---

## Sumar: Scara către Proto-AGI

| Fază | Capabilitate nouă | Evaluare |
|------|-------------------|----------|
| 1 | Predicție + memorie ierarhică | Animal-like learning |
| 2 | Percepție raw + inventare acțiuni | Primată cognitivă |
| 3 | Planificare learned + cauzalitate | Copil uman (4–6 ani) în mediu restrâns |
| 4 | Limbaj + societate + ToM recursiv | Copil uman (8–10 ani) |
| 5 | Autonomie + transfer cross-domain | **Proto-AGI** — generalizare limitată, dar reală |
| 6 | Percepție vizuală + acțiuni continue + fizică | **Proto-AGI++** — grounding senzorial-motor real |

### Metrici de succes
- Agenții percep lumea printr-un CNN pe pixeli renderați (nu mai primesc feature-uri pre-digerate).
- Agenții cu `use_continuous_movement=True` navighează folosind forțe continue, nu pași discreți.
- Fizica include inerție, frecare și coliziuni cu marginile lumii.

### Status: ✅ IMPLEMENTAT (2026-04-23)

**Fișiere noi:**
- `village_sim/cognition/visual_perception.py` — `VisualRenderer` (6 canale: RGB terrain, agenți, stimuli, resurse) și `VisualPerception` (CNN per-agent pe view local 11×11, output 64-dim).
- `village_sim/world/physics.py` — `PhysicsBody` (poziție continuă, viteză, accelerație, frecare, integrare Euler, coliziuni marginale) și `ContinuousMovement` (locomoție bazată pe forță).
- `village_sim/cognition/continuous_actions.py` — `ContinuousActionSpace` (policy network cu output [fx, fy, interact_gate, rest_gate]).
- `tests/test_phase6.py` — 5 teste pentru fizică și acțiuni continue.

**Fișiere modificate:**
- `village_sim/agents/models.py` — adăugat `use_continuous_movement` și `physics_body`.
- `village_sim/simulation/engine.py` — adăugat `visual_perception_manager` și `continuous_action_manager`.
- `village_sim/simulation/pipeline.py` — generare feature-uri vizuale per tick, suport execuție acțiuni continue.

**Testare:** 145 teste trec (140 existente + 5 noi). Zero regresii.

---

## Faza 7: Acces la Cunoștințe și Tool Use

**Scop:** Agenții accesează baze de cunoștințe externe și compun unelte.

### Metrici de succes
- Agenții interoghează o bază de cunoștințe pentru a lua decizii informate.
- Agenții compun secvențe de tool-call-uri (query, inspect, check).

### Status: ✅ IMPLEMENTAT (2026-04-23)

**Fișiere noi:**
- `village_sim/cognition/phase7_tools.py` — `KnowledgeBase` (căutare bag-of-words), `ToolExecutor` (execuție tool-uri), `ProgramGenerator` (generare secvențe tool-call).
- `tests/test_phase7.py` — 9 teste pentru KB, tool-uri și generare programe.

**Fișiere modificate:**
- `village_sim/simulation/engine.py` — adăugat `knowledge_base`, `tool_executor`, `program_generator`; seed KB cu fapte despre supraviețuire/crafting/social/pericol.
- `village_sim/simulation/pipeline.py` — execuție tool-uri la fiecare 20 tick-uri.

**Testare:** 154 teste trec (145 existente + 9 noi). Zero regresii.

---

## Faza 8: Lume 3D Voxel + Crafting Complex + Invenție Unelte

**Scop:** Extindem mediul la o lume 3D bazată pe blocuri (voxel) și adăugăm un sistem de crafting deschis cu mecanici de descoperire.

### Metrici de succes
- Mediu 3D voxel funcțional cu generare procedurală de teren și 19 tipuri de blocuri.
- Percepție first-person prin raycasting și rețea neurală mică (MLP).
- Bază de date cu 120+ rețete de crafting, toate nedescoperite la început.
- Motor de invenție care permite agenților să descopere rețete noi prin experimentare.

### Status: ✅ IMPLEMENTAT (2026-04-23)

**Fișiere noi:**
- `village_sim/voxel/__init__.py` — `VoxelWorld` (chunk-uri 16³, raycasting, generare procedurală), `FirstPersonPerception` (8×6 raze, FOV 90°, MLP → 32-dim), `BlockType` (19 blocuri), `VoxelPos`, `VoxelChunk`.
- `village_sim/crafting/__init__.py` — `RecipeDatabase` (120+ rețete: unelte, armură, utilități, mâncare, redstone, decorațiuni), `ToolInventionEngine` (descoperire prin combinare + sugestii experimentale), `CraftingRecipe`.
- `tests/test_voxel_crafting.py` — 19 teste pentru voxel world și crafting.

**Testare:** 173 teste trec (154 existente + 19 noi). Zero regresii.

---

## Faza 8.5: Fundație 3D (GridPosition z, PhysicsBody gravitație, acțiuni 5D)

**Scop:** Toate tipurile spațiale de bază devin 3D-aware cu backward compatibility.

### Status: ✅ IMPLEMENTAT (2026-04-23)

**Fișiere modificate:**
- `village_sim/world/models.py` — `GridPosition` cu `z=0` default, `WorldState` cu `voxel_world` opțional și helperi `block_at`, `harvest_block`, `is_solid`.
- `village_sim/world/grid.py` — `SpatialGrid` cu chei `(x, y, z)`.
- `village_sim/world/physics.py` — `PhysicsBody` 3D cu gravitație, ground collision, jump impulse. `ContinuousMovement` acceptă `force_z`.
- `village_sim/cognition/continuous_actions.py` — `ACTION_DIM = 5` (`[fx, fy, fz, interact, rest]`).

**Fișiere noi:**
- `tests/test_phase8_5.py` — 19 teste pentru GridPosition 3D, SpatialGrid 3D, PhysicsBody gravitație, ContinuousMovement jump, WorldState voxel helpers.

**Testare:** 192 teste trec (173 existente + 19 noi). Zero regresii.

---

## Faza 8.6: Afordanțe Unelte + Construcții

**Scop:** Uneltele craftate modifică capacitățile agenților; agenții pot construi structuri cu efecte reale.

### Status: ✅ IMPLEMENTAT (2026-04-23)

**Fișiere noi:**
- `village_sim/cognition/tool_affordances.py` — `AgentEquipment` (main hand + 4 sloturi armură), `EquipmentManager`, `TOOL_PROPERTIES` (40+ unelte/armuri cu durabilitate, multiplicatori harvest, bonusuri defense).
- `village_sim/world/building.py` — `BuildingEngine` (detectare structuri din blocuri conectate), `PlacementValidator` (plasare blocuri în reach ≤ 2), `StructureBlueprint` (house, farm, furnace_room, crafting_room, tower).

**Fișiere noi:**
- `tests/test_phase8_6.py` — 16 teste pentru echipare unelte, durabilitate, multiplicatori harvest, armură, detectare casă, efecte structuri, plasare blocuri.

**Testare:** 208 teste trec (192 existente + 16 noi). Zero regresii.

---

## Faza 9: World Wiki (Enciclopedie Curată)

**Scop:** Agenții accesează o bază de cunoștințe locale, structurate, curate — fără internet.

### Status: ✅ IMPLEMENTAT (2026-04-23)

**Fișiere noi:**
- `village_sim/cognition/world_wiki.py` — `WorldWiki` cu 20+ intrări în categoriile `biomes`, `blocks`, `recipes`, `survival`, `weather`. Căutare prin Jaccard similarity pe text + tags.

**Fișiere noi:**
- `tests/test_phase9.py` — 10 teste pentru query, categorii, roundtrip state.

**Testare:** 218 teste trec (208 existente + 10 noi). Zero regresii.

---

## Faza 9.5: Limbaj Natural Simbolic

**Scop:** Agenții comunică în engleză prin template-uri simbolice — fără LLM.

### Status: ✅ IMPLEMENTAT (2026-04-23)

**Fișiere noi:**
- `village_sim/cognition/symbolic_nl.py` — `SymbolicNLGenerator` (template-uri pentru observații, intenții, trade, alianțe, greeting, question), `SimpleNLParser` (regex patterns pentru extragere intenții), `ParsedIntent`.

**Fișiere noi:**
- `tests/test_phase9_5.py` — 17 teste pentru generare, parsing, roundtrip trade/alliance.

**Testare:** 235 teste trec (218 existente + 17 noi). Zero regresii.

---

## Faza 10: Întrupare Adevărată în Voxel World

**Scop:** Agenții sunt întrupați fizic în lumea voxel — se spawnează pe suprafața terenului, strâng blocuri reale cu unelte, și plasează blocuri.

### Status: ✅ IMPLEMENTAT (2026-04-23)

**Fișiere noi:**
- `village_sim/cognition/voxel_embodiment.py` — `VoxelEmbodiment` (spawn pe teren, harvest cu tool multipliers, place blocuri din inventory).
- `village_sim/simulation/actions/place.py` — `handle_place` pentru acțiunea de plasare blocuri.

**Fișiere modificate:**
- `village_sim/simulation/actions/gather.py` — `_handle_voxel_gather` pentru harvest fizic de blocuri când `voxel_world` este prezent.
- `village_sim/simulation/engine.py` — creare `VoxelWorld` când `use_voxel_world=True`, respawn agenți pe suprafață, integrare `RedstoneEngine` per tick.
- `village_sim/simulation/action_handler.py` — rutare acțiune `place`.
- `village_sim/config.py` — adăugat `use_voxel_world`, `voxel_seed`, `voxel_depth`.

**Fișiere noi:**
- `tests/test_phase10_11.py` — 9 teste pentru spawn pe teren, harvest dirt/stone cu pickaxe, place blocuri, footing solid.

**Testare:** 244 teste trec (235 existente + 9 noi). Zero regresii.

---

## Faza 10.5: Mobilitate Avansată (Înot, Cățărare, Planare)

**Scop:** Agenții se deplasează avansat în lumea 3D — înoată, se cățără, planarează cu elytra.

### Status: ✅ IMPLEMENTAT (2026-04-23)

**Fișiere noi:**
- `village_sim/cognition/mobility.py` — `MobilityEngine` (swimming buoyancy, climbing adjacent ladder/vine, elytra glide cu gravity redus), `ElytraEquipment` (durabilitate 432 ticks).

**Fișiere modificate:**
- `village_sim/voxel/__init__.py` — adăugat `LADDER`, `VINE` la `BlockType` și `BLOCK_PROPERTIES`.

**Testare:** 250 teste trec (244 existente + 6 noi). Zero regresii.

---

## Faza 11: Logică Redstone + Automatizare

**Scop:** Agenții construiesc circuite redstone simple și sisteme automate.

### Status: ✅ IMPLEMENTAT (2026-04-23)

**Fișiere noi:**
- `village_sim/cognition/redstone_engine.py` — `RedstoneEngine` (two-pass tick, power propagation, torch inversion, repeater delay, observer change detection), `AutomationSystem` (hopper item transfer, dispenser ejection).

**Fișiere modificate:**
- `village_sim/voxel/__init__.py` — adăugat 12 blocuri redstone (REDSTONE_DUST, REDSTONE_TORCH, REPEATER, COMPARATOR, OBSERVER, PISTON, DISPENSER, HOPPER, LEVER, BUTTON, PRESSURE_PLATE).

**Testare:** 259 teste trec (250 existente + 9 noi). Zero regresii.

---

## Faza 12: Învățare Redstone (Descoperire Pattern-uri Cauzale)

**Scop:** Agenții observă circuitele redstone și învață pattern-uri cauzale pentru a-și proiecta propriile circuite.

### Status: ✅ IMPLEMENTAT (2026-04-23)

**Fișiere noi:**
- `village_sim/cognition/redstone_learner.py` — `RedstoneLearner` (observă tranziții de putere, extrage pattern-uri cauzale: "lever ON → piston extends", "torch inverts input"). Confidence crește cu repetiția. `query(output)` returnează componentele necesare.

**Testare:** 266 teste trec (259 existente + 7 noi). Zero regresii.

---

## Faza 13: Presiune Evoluționistă (Self-Play + Resurse Finite)

**Scop:** Agenții concurează și cooperează pentru resurse limitate; selecție naturală + mutații genetice.

### Status: ✅ IMPLEMENTAT (2026-04-23)

**Fișiere noi:**
- `village_sim/cognition/evolutionary_pressure.py` — `EvolutionaryPressure` (fitness composite: survival × resources × structures × social × offspring), selecție fitness-based pentru reproducere, mutație `genetic_weights` la offspring (rate 15%, strength 0.1). `ResourceDepletion` pentru regenerare lentă a blocurilor.

**Testare:** 276 teste trec (266 existente + 10 noi). Zero regresii.

---

## Status Final: Toate fazele implementate ✅

| Fază | Status | Teste | Fișiere noi / modificate |
|------|--------|-------|--------------------------|
| 1 | ✅ Done | 12 | `forward_model.py`, `hierarchical_memory.py`, `baselines.py` |
| 2 | ✅ Done | 13 | `perception.py`, `action_invention.py`, `pathfinding.py` |
| 3 | ✅ Done | 26 | `mbrl_planner.py`, `deep_meta_learning.py`, `neural_causal.py` |
| 4 | ✅ Done | 14 | `social_network.py`, `social_network_builder.py`, `recursive_tom.py` |
| 5 | ✅ Done | 14 | `goal_generation.py`, `self_modification.py`, `transfer.py` |
| 6 | ✅ Done | 5 | `visual_perception.py`, `continuous_actions.py`, `physics.py` |
| 7 | ✅ Done | 9 | `phase7_tools.py` |
| 8 | ✅ Done | 19 | `village_sim/voxel/__init__.py`, `village_sim/crafting/__init__.py` |
| 8.5 | ✅ Done | 19 | `world/models.py`, `world/grid.py`, `world/physics.py`, `continuous_actions.py` |
| 8.6 | ✅ Done | 16 | `tool_affordances.py`, `world/building.py` |
| 9 | ✅ Done | 10 | `world_wiki.py` |
| 9.5 | ✅ Done | 17 | `symbolic_nl.py` |
| 10 | ✅ Done | 9 | `voxel_embodiment.py`, `actions/place.py`, `engine.py`, `config.py` |
| 10.5 | ✅ Done | 6 | `mobility.py`, `voxel/__init__.py` |
| 11 | ✅ Done | 9 | `redstone_engine.py`, `voxel/__init__.py` |
| 12 | ✅ Done | 7 | `redstone_learner.py` |
| 13 | ✅ Done | 10 | `evolutionary_pressure.py` |
| 14 | 3D VoxelCNN Perception | ✅ Done | 8 | `voxel_perception.py` |
| 15 | Evolutionary Memory | ✅ Done | 6 | `evolutionary_memory.py` |
| 16 | Redstone Cooperation | ✅ Done | 9 | `redstone_cooperation.py` |
| 17 | Adaptive Voxel Perception | ✅ Done | 11 | `adaptive_perception.py` |
| 18 | Redstone Planning | ✅ Done | 7 | `redstone_planner.py` |
| 19 | Transfer Learning v2 | ✅ Done | 6 | `transfer.py` (extensions) |
| 20 | Metacognition | ✅ Done | 9 | `metacognition.py` |
| 21 | Cultural Evolution | ✅ Done | 10 | `cultural_evolution.py` |
| 22 | Engine Integration | ✅ Done | 29 | `engine.py`, `pipeline.py` (wiring) |
| 23 | Multi-Agent Redstone Execution | ✅ Done | 5 | `pipeline.py` (project formation) |
| 24 | Proto-AGI Scorecard v2 | ✅ Done | 2 | `evaluation.py`, `metrics.py` |
| 25 | Real-Time UI Extensions | ✅ Done | — | `snapshot.py`, `web_ui/*` |
| 26 | Performance Optimizations | ✅ Done | — | `config.py`, `engine.py` |
| 27 | Interactive TUI | ✅ Done | 8 | `tui_app.py`, `tui.py` |
| **Total** | **31/31** | **392+** | **58+ fișiere noi** |

## Rezultate Benchmark (2026-04-23)

Rulare rapidă (150 tick-uri, 2 seeds, scenariile C și G):
- **Scenariul C** (Scarcity & Conflict): readiness = **2/10** (20%)
- **Scenariul G** (Stable Resource): readiness = **1/10** (10%)

Rulare extinsă (500 tick-uri, 1 seed, scenariul C):
- **Scenariul C**: readiness = **3/10** (30%)

Observație: scorul proto-AGI crește cu numărul de tick-uri. Țintele pentru `active_rules`, `direct_experience_rules_created`, `norm_crystallization_count` și `metacognitive_calibration_score` necesită rulări de 1000+ tick-uri pentru a se manifesta. `strategy_switch_rate` trece ușor (≥ 0.05) chiar și la 150 tick-uri.

## Interfețe Disponibile

1. **TUI (Terminal UI)** — `genesys-world-tui` sau `python tui.py`
   - Comenzi: `/run`, `/runlive`, `/test`, `/benchmark`, `/reset`, `/snapshot`, `/config`, `/help`, `/quit`
   - Dashboard live cu status, resurse, populație, evenimente, norme, proiecte redstone
   - Benchmark runner integrat

2. **Web UI** — `python server.py` + browser la `http://127.0.0.1:5000`
   - Hartă spațială live cu token-uri animate și badge-uri de strategie
   - Inspector per-agent (vitale, beliefs, metacogniție, pattern-uri redstone)
   - Panou Collective Mind (norme, drift lingvistic, ritualuri, proiecte)
   - Proto-AGI readiness bar
   - Auto-play / Step / Reset

3. **CLI Clasic** — `genesys-world-cli` sau `python cli.py`
   - Dashboard auto-rulare simplu

## Note de Implementare

- **Stack recomandat:** Python + PyTorch (pentru NFM, MBRL, GNN, VoxelCNN). LLM-urile au fost respinse; toate componentele folosesc ML simbolic și rețele simple.
- **Punct critic:** Faza 3 este cel mai mare salt calitativ. Fără ea, proiectul rămâne o simulare simbolică sofisticată.
- **Testare:** Fiecare fază trebuie validată împotriva benchmark-urilor din Faza 1 înainte de a trece mai departe.
- **Documentație:** La finalul fiecărei faze, actualizăm `README.md` și `plan.md`.

---

*Ultima actualizare: 2026-04-23*

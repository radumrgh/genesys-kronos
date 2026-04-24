# Genesys World — Analiză Completă (24 aprilie 2026)

## Rezumat Executiv

Genesys World este un **sandbox de cercetare Proto-AGI** — o simulare multi-agent complet simbolică și neurală, fără LLM, în care agenți autonomi supraviețuiesc, socializează, învață, experimentează și se auto-modifică într-o lume procedurală. Proiectul a ajuns la **Faza 42** de dezvoltare, cu un scor de pregătire Proto-AGI de **9/10 (90%)** pe scenariul de referință C la 1000 de tick-uri.

---

## 1. Metrici ale Codului

| Categorie | Fișiere | Linii de cod | Dimensiune |
|-----------|---------|-------------|------------|
| **Sursă** (`village_sim/`) | 126 | **25,936** | 1,067 KB |
| **Teste** (`tests/`) | 51 | **8,123** | 313 KB |
| **Total** | 177 | **34,059** | 1,380 KB |

### Structura Sursă

| Modul | Fișiere | Rol |
|-------|---------|-----|
| `village_sim/cognition/` | 59 | Stiva cognitivă: planificare, decizii, învățare, metacogniție |
| `village_sim/simulation/` | 13 | Motor, pipeline, acțiuni, metrici, benchmark |
| `village_sim/agents/` | 7 | Modele agent, fabrică, rețea socială, reputație, roluri |
| `village_sim/world/` | 7 | Modele lume, generator procedural, fizică, pathfinding |
| `village_sim/memory/` | 4 | Magazin de memorie SQLite, ierarhic |
| `village_sim/voxel/` | 1 | Lume voxel 3D (opțională) |
| `village_sim/crafting/` | 1 | Sistem de crafting |

### Top 5 Fișiere după Dimensiune

| Fișier | Linii | Funcție |
|--------|-------|---------|
| [planner.py](file:///c:/Users/radu/Downloads/genesys-world/village_sim/cognition/planner.py) | **2,599** | HTN Planner — cel mai complex modul din proiect |
| [pipeline.py](file:///c:/Users/radu/Downloads/genesys-world/village_sim/simulation/pipeline.py) | **1,569** | Pipeline-ul de simulare (6 faze per tick) |
| [utility.py](file:///c:/Users/radu/Downloads/genesys-world/village_sim/cognition/utility.py) | **834** | Motor de decizie pe bază de utilitate |
| [engine.py](file:///c:/Users/radu/Downloads/genesys-world/village_sim/simulation/engine.py) | **777** | Motor principal de simulare |
| [action_handler.py](file:///c:/Users/radu/Downloads/genesys-world/village_sim/simulation/action_handler.py) | **633** | Handler centralizat de acțiuni |

---

## 2. Starea Testelor

```
pytest tests/ -m "not slow" -q → 513 passed, 6 deselected (21.27s)
```

> [!TIP]
> Suita de teste a crescut de la 360 la **513 teste rapide** — o creștere de 42% de la ultimul handoff, indicând implementarea substantială a fazelor 28-42.

### Acoperirea pe Faze

| Fișier de test | Fază | Teste |
|---------------|------|-------|
| `test_phase1.py` – `test_phase9_5.py` | 1-9 | ~80 |
| `test_phase10_11.py` – `test_phase20_22.py` | 10-22 | ~65 |
| `test_phase28.py` – `test_phase42.py` | 28-42 | ~110 |
| `test_v4.py` | Integrat V4 | ~90 |
| `test_economy.py`, `test_htn.py`, etc. | Transversal | ~85 |
| `test_integration_long.py` | Integrare lentă | 6 (slow) |
| `test_tui.py`, `test_web_ui.py` | UI | 12 |

---

## 3. Arhitectura Detaliată

### 3.1 Ciclul de Simulare (per Tick)

```mermaid
flowchart TD
    A["WorldEventPhase"] --> B["PoliticalPhase"]
    B --> C["AgentCognitionPhase"]
    C --> D["SocialSystemsPhase"]
    D --> E["BiologicalPhase"]
    E --> F["ReflectionPhase"]
    
    C --> C1["Passive Drift"]
    C1 --> C2["Belief Decay"]
    C2 --> C3["Sensory Perception"]
    C3 --> C4["Social Modeling (ToM)"]
    C4 --> C5["Meta-Learning"]
    C5 --> C6["Goal Generation"]
    C6 --> C7["Planning & Decision"]
    C7 --> C8["Action Execution"]
    C8 --> C9["Experience Recording"]
    C9 --> C10["Self-Modification"]
```

### 3.2 Stiva Cognitivă Completă

Fiecare agent procesează **17+ subsisteme cognitive** per tick:

| # | Subsistem | Modul | Funcție |
|---|-----------|-------|---------|
| 1 | **Percepție senzorială** | `perception.py` | Grila 5×5 din jurul agentului |
| 2 | **Percepție vizuală** | `visual_perception.py` | CNN pe vederea 2D a lumii |
| 3 | **Percepție voxel adaptivă** | `adaptive_perception.py` | CNN 3D pe volumul voxel local |
| 4 | **Teoria Minții** | `tom.py`, `recursive_tom.py`, `learned_tom.py` | Modele mentale ale altora (3 niveluri) |
| 5 | **Meta-învățare** | `meta_learning.py`, `deep_meta_learning.py` | Ajustare automată a ponderilor genetice |
| 6 | **Generare scopuri** | `goal_generation.py` | Scopuri intrinsece deschise |
| 7 | **Planificator HTN** | `planner.py` | Rețea ierarhică de sarcini cu 2,599 linii |
| 8 | **Motor de decizie** | `utility.py` | Scoruri de utilitate multi-factor |
| 9 | **MBRL** | `mbrl_planner.py` | Model-Based RL cu imaginare |
| 10 | **Motor cauzal** | `causal.py`, `neural_causal.py` | Descoperire cauzală simbolică + neurală |
| 11 | **Contrafactual** | `counterfactual.py` | „Ce-ar fi fost dacă?" |
| 12 | **Metacogniție** | `metacognition.py` | Monitorizare strategie + comutare |
| 13 | **Auto-modificare** | `self_modification.py` | Ajustare ponderilor cognitive |
| 14 | **Formarea conceptelor** | `concept_formation.py` | Clustere de credințe → concepte |
| 15 | **Global Workspace** | `global_workspace.py` | Arbitraj conștient (licitații cognitive) |
| 16 | **Identitate narativă** | `narrative_identity.py` | „Povestea mea despre mine" |
| 17 | **Meta-raționament** | `meta_reasoner.py` | Clasificare probleme + selecție strategie |

### 3.3 Sisteme Sociale și Culturale

| Sistem | Modul | Mecanism |
|--------|-------|----------|
| **Rețea socială** | `social_network.py` | Graful PageRank + detecție comunități |
| **Norme emergente** | `cultural_evolution.py` | Cristalizare norme din interacțiuni repetate |
| **Derivă lingvistică** | `cultural_evolution.py` | Tokenuri compoziționale + derivă generațională |
| **Transmisie rituală** | `cultural_evolution.py` | Ritualuri cu mutații inter-generaționale |
| **Reputație** | `reputation.py` | Evaluare publică bazată pe acțiuni |

### 3.4 Sisteme Neurale (PyTorch)

| Component | Modul | Arhitectură |
|-----------|-------|-------------|
| **Forward Model** | `extended_world_model.py` | MLP: state+action → next_state |
| **MBRL Planner** | `mbrl_planner.py` | Actor-Critic cu imaginare neurală |
| **Deep Meta-Learning** | `deep_meta_learning.py` | Context → modulation ponderilor |
| **Neural Causal** | `neural_causal.py` | Descoperire structură cauzală din tranziții |
| **Visual CNN** | `visual_perception.py` | CNN pe grila 2D |
| **Adaptive Voxel CNN** | `adaptive_perception.py` | CNN 3D pe volum voxel |
| **Learned ToM** | `learned_tom.py` | Predicție comportament alți agenți |

---

## 4. Inventar Complet de Faze

### Fazele 1-9: Fundația

| Fază | Caracteristică | Status |
|------|---------------|--------|
| 1 | Baseline Controllers (random, greedy, oracle) + Benchmarking | ✅ |
| 2 | Action Invention, Macro Discovery, Pathfinding | ✅ |
| 3 | Model-Based RL, Deep Meta-Learning, Neural Causal | ✅ |
| 4 | Social Network Graph, PageRank, Communities | ✅ |
| 5 | Open-Ended Goal Generation, Self-Modification | ✅ |
| 6 | Visual Perception CNN, Continuous Actions | ✅ |
| 7 | Knowledge Base, Tool Use, Program Generation | ✅ |
| 8 | Equipment System, Role-Based Crafting | ✅ |
| 9 | Scientific Method, Crafting, Experiment Engine | ✅ |

### Fazele 10-22: Voxel World & Metacogniție

| Fază | Caracteristică | Status |
|------|---------------|--------|
| 10-11 | Voxel World 3D, Redstone Engine | ✅ |
| 12-13 | Belief Revision, Rule Induction avansată | ✅ |
| 14-15 | Economic System, Barter Trade | ✅ |
| 16-19 | Redstone Cooperation, Adaptive Perception, Planner | ✅ |
| 20 | Metacognitive Monitor, Strategy Switching | ✅ |
| 21 | Cultural Evolution (Language Drift, Norms, Rituals) | ✅ |
| 22 | Engine Integration completă | ✅ |

### Fazele 28-42: Proto-AGI Avansat

| Fază | Caracteristică | Status |
|------|---------------|--------|
| 28 | Counterfactual NFM — predicție cauzală din model intern | ✅ |
| 29 | Norm Enforcement — penalizare emoțională pentru violări | ✅ |
| 30 | Learned Attention — saliență + surpriză NFM + feedback relevanță | ✅ |
| 31 | Intrinsic Goal → HTN Bridge — scopuri intrinsece devin planuri | ✅ |
| 32 | Interventional Causal Reasoning — distincția observațional/intervenție | ✅ |
| 33 | Belief-Conditioned Inner Monologue — auto-reflecție contextuală | ✅ |
| 34 | Learned Self-Modification — propuneri cauzale + vot democratic | ✅ |
| 35 | Compositional Language — tokenuri semantice structurate | ✅ |
| 36 | Extended World Model — context-aware forward model | ✅ |
| 37 | Abductive Causal Reasoning — contrafactuale din deltas reale | ✅ |
| 38 | Emergent Concept Formation — clustere → concepte abstracte | ✅ |
| 39 | Learned Theory of Mind — predictor neural al comportamentului altora | ✅ |
| 40 | Global Workspace Theory — arbitraj conștient între module | ✅ |
| 41 | Structural Analogy — transfer cross-domain din grafuri relaționale | ✅ |
| 42a | Narrative Identity — povestea agentului despre sine | ✅ |
| 42b | Autonomous Experiment Design — A/B controlled experiments | ✅ |
| 42c | Meta-Reasoning — clasificare probleme + selecție strategie | ✅ |

---

## 5. Arhitectura de Decizie (Decision Stack)

Procesul de decizie per agent pe fiecare tick:

```
1. HTN Planner generează plan ierarhic (get_food, rest, socialize, etc.)
   └── Fix 1: Min goal lifetime = 5 ticks pentru reducerea churn-ului
   └── Critical survival override: hunger > 0.65 sau fatigue > 0.70

2. UtilityDecisionEngine scorează propunerea planificatorului
   └── base_score + memory + belief + risk + social + rule modifiers

3. Reactive Decision Engine propune alternativă
   └── Rule veto? Local signal override? Higher-scored reactive option?

4. Global Workspace arbitrează (Phase 40)
   └── Bids: decision_source + meta_reasoner
   └── Ignition: dacă coalitia câștigătoare diferă, override

5. Action Handler execută acțiunea finală
   └── Outcome score = Δenergy - Δhunger - Δfatigue - Δfear*0.5 + Δcalm*0.8
```

---

## 6. Identificarea Problemelor și Riscurilor

### 🔴 Probleme Critice

| # | Problemă | Locație | Impact |
|---|----------|---------|--------|
| 1 | **`planner.py` — 2,599 linii monolitic** | `cognition/planner.py` | Mentenabilitate foarte slabă; un singur fișier conține toată logica de planificare HTN, decompoziție, reproducere, experimentare, și contextual biases |
| 2 | **`pipeline.py` — 1,569 linii God Object** | `simulation/pipeline.py` | `AgentCognitionPhase.run()` are ~1,150 linii; toate fazele cognitive sunt inline într-o singură metodă |
| 3 | **Ponderile neurale NU sunt persistate** | `engine.py:716-750` | AdaptiveVoxelCNN, NFM, MBRL — toate se pierd la restart, deși checkpoint_manager există (doar salvează modele goale) |

### 🟡 Probleme Moderate

| # | Problemă | Locație | Impact |
|---|----------|---------|--------|
| 4 | **`Missing typing imports` în models.py** | `agents/models.py:29-30` | `Any` și `Optional` folosite fără import din `typing` — funcționează doar datorită `from __future__ import annotations` |
| 5 | **Cristalizarea normelor este seed-dependentă** | `cultural_evolution.py:91` | `NORM_THRESHOLD=2` este foarte permisiv, dar rezultatul depinde de pattern-ul de socializare |
| 6 | **Web UI folosește HTTP polling (450ms)** | `web_ui/`, `server.py` | WebSocket ar fi semnificativ mai eficient |
| 7 | **`_enrich_state_for_world_model()` — `inventory_size` incorect** | `pipeline.py:69-70` | Folosește `len(inventory)` (nr. de chei) în loc de `sum(inventory.values())` (total items) |
| 8 | **Godot UI este depreciat** | `godot_ui/` | Nu a fost actualizat pentru fazele 20+ |
| 9 | **Variables locale `all_options` din if-else** | `pipeline.py:1270` | `"all_options" in locals()` — anti-pattern fragil; poate eșua silent |

### 🟢 Observații Minore / Tech Debt

| # | Observație | Locație |
|---|-----------|---------|
| 10 | `setattr(engine, prev_key, ...)` pentru volume voxel | `pipeline.py:478` |
| 11 | `agent._last_self_mod_perf` — atribut dinamic ne-declarat | `pipeline.py:1463` |
| 12 | `BiologicalPhase.run()` returnează `[]` — fază goală | `pipeline.py:1507-1509` |
| 13 | Duplicate import `ContextOutcome` în pipeline | `pipeline.py:9,26` |
| 14 | Inner monologue crește nelimitat | `models.py:170` |
| 15 | `agent.tom_manager`, `narrative_self`, etc. — atribute setate dinamic pe dataclass | `engine.py:191-201` |

---

## 7. Analiza Sistemului de Coeficienți

Sistemul de coeficienți (`coefficients.py`) centralizează **56 constante** în 7 dataclass-uri frozen:

| Categorie | Constante | Exemple |
|-----------|-----------|---------|
| `MovementCoefficients` | 6 | `BELIEF_DANGER_WEIGHT=0.55` |
| `EmotionalCoefficients` | 5 | `GRIEF_ON_DEATH=0.60` |
| `SurvivalCoefficients` | 9 | `EAT_BASE_SCORE=0.45` |
| `SocialCoefficients` | 18 | `TRADE_SUCCESS_TRUST_BONUS=0.08` |
| `CognitiveCoefficients` | 10 | `INVESTIGATE_CURIOSITY_WEIGHT=0.95` |
| `HTNCoefficients` | 7 | `CRITICAL_HUNGER_THRESHOLD=0.65` |
| `AgentCoefficients` | 11 | `HUNGER_GROWTH_RATE=0.008` |

> [!IMPORTANT]
> HTN Planner-ul definește **~50+ constante suplimentare** intern ca atribute de clasă (`POPULATION_PRIORITY_MAX`, `FAMILY_FOOD_TARGET`, etc.) care **nu** sunt în `coefficients.py`. Aceste constante ar trebui migrate pentru consistență.

---

## 8. Mecanisme Cheie de Auto-Reglare

### 8.1 Anti-Death Spiral
- **Population collapse detection** (every 20 ticks): dacă < 3 agents vii → 2-3 migranți spawn cu supply-uri
- **Non-linear reproduction**: presiune sigmoidală pe populatie, condiții relaxate la populații mici
- **Sticky goals** (min_goal_lifetime=5): previne churn-ul care epuiza resursele

### 8.2 Metacognitive Self-Regulation
- **Strategy Switching**: dacă `success_rate < 0.3` după 5 trials → switch la strategie mai performantă
- **Laplace-smoothed confidence**: `(successes + 1) / (total + 2)` — evită overconfidence
- **Lenient success threshold** (`-0.2`): scenariile harsh nu penalizează calibrarea

### 8.3 Belief Calibration
- **Confidence calibration** post-acțiune: dacă outcome deviază >0.1 de la expectation → ajustare credință
- **Decay per tick** (`0.01`): credințele slăbesc natural fără reconfirmare
- **Nuclear Audit** (every 5 ticks): verificare directă a zvonurilor vs. realitate

---

## 9. Interfețe Disponibile

| Interfață | Comandă | Descriere |
|-----------|---------|-----------|
| **TUI** | `python tui.py` | Terminal interactiv cu slash commands |
| **Web UI** | `python server.py` | Dashboard Flask pe `localhost:5000` |
| **CLI** | `python cli.py` | CLI simplu |
| **Benchmark** | `python run_benchmark.py` | Benchmark automatizat cu metrici |
| **Docker** | `docker-compose up` | 4 servicii: tui, web, test, benchmark |

---

## 10. Commit History Recent

```
129c403  Phase 38: Emergent Concept Formation
0c56b45  Phase 37: Abductive Causal Reasoning
9fd4919  Phase 36: Extended World Model
ae30227  Phase 34-35: Learned Self-Modification + Compositional Language
97ed572  Phase 34: Learned Self-Modification
1fce7c3  Phase 33: Belief-Conditioned Inner Monologue
2ae997a  Phase 32: Interventional Causal Reasoning
6d8336b  Phases 28-31: Counterfactual NFM, Norm Enforcement, Learned Attention, Goal-HTN Bridge
bfe3cfd  Add neural weight persistence and WebSocket streaming
ce89227  Fix 5 proto-AGI bottlenecks
```

---

## 11. Recomandări de Acțiune

### Prioritate Înaltă

| # | Acțiune | Justificare |
|---|---------|-------------|
| 1 | **Refactorizare `planner.py`** (2,599 linii → 5-6 module) | Imposibil de întreținut/extins; fiecare decomposer (get_food, socialize, etc.) ar trebui să fie un modul separat |
| 2 | **Refactorizare `AgentCognitionPhase.run()`** (~1,150 linii → sub-faze) | Extragerea fiecărei secțiuni cognitive într-o sub-fază dedicată (percepție, planificare, învățare, etc.) |
| 3 | **Fix `inventory_size` enrichment** | `len(inventory)` → `sum(inventory.values())` |
| 4 | **Adăugare `typing` imports în `models.py`** | `Any` și `Optional` trebuie importate explicit |

### Prioritate Medie

| # | Acțiune | Justificare |
|---|---------|-------------|
| 5 | **Migrarea constantelor din HTN Planner** în `coefficients.py` | Consistență; ~50 constante sunt hard-coded |
| 6 | **Limitare `inner_monologue`** la ultimele N intrări | Creșe nelimitat; memory leak în sesiuni lungi |
| 7 | **Declararea atributelor dinamice** în `AgentState` dataclass | `tom_manager`, `narrative_self`, `experiment_designer`, `meta_reasoner`, `visual_features`, `sensory_field` — toate sunt setate dinamic |
| 8 | **Eliminarea `BiologicalPhase` goală** sau mutarea logicii biologice din `AgentCognitionPhase` |  |
| 9 | **Replace `"all_options" in locals()`** cu un flag explicit | Anti-pattern fragil |

### Prioritate Scăzută / Research

| # | Acțiune | Justificare |
|---|---------|-------------|
| 10 | **WebSocket streaming** pentru Web UI | Performance |
| 11 | **Export CSV/JSON** pentru analiză Jupyter | Research workflow |
| 12 | **Hyperparameter search** pe coeficienți | Optimizare benchmark |
| 13 | **Deprecare Godot UI** oficial | Nu mai este actualizat |

---

## 12. Evaluare Proto-AGI

| Criteriu | Scor | Detalii |
|----------|------|---------|
| Supraviețuire autonomă | ⭐⭐⭐⭐⭐ | Anti-death spiral, immigration, sticky goals |
| Planificare ierarhică | ⭐⭐⭐⭐⭐ | HTN cu 15+ goal types, decompoziție multi-hop |
| Învățare din experiență | ⭐⭐⭐⭐⭐ | NFM, MBRL, causal, self-modification |
| Conștiință de sine | ⭐⭐⭐⭐ | Metacogniție, identitate narativă, monolog intern |
| Socializare | ⭐⭐⭐⭐⭐ | ToM recursiv, norme emergente, lingvistică |
| Experimentare | ⭐⭐⭐⭐ | Scientific method, A/B design, causal reasoning |
| Mentenabilitate cod | ⭐⭐ | planner.py și pipeline.py sunt monolitice |
| **Proto-AGI Readiness** | **9/10** | Lipsa persistenței neurale și calitatea codului limitează |

---

## 13. Concluzie

Genesys World este un **proiect de cercetare Proto-AGI impresionant** cu 42 de faze implementate, 513 teste passing, și o stivă cognitivă profundă. Principalele riscuri sunt de natură **inginerească** (complexitate monolitică în planner/pipeline), nu funcțională. Sistemul demonstrează:

- ✅ **Planificare autonomă** cu HTN + MBRL + Global Workspace
- ✅ **Învățare continuă** din 7 surse neurale simultane
- ✅ **Auto-reflecție** via metacogniție, narativ, monolog intern
- ✅ **Cultură emergentă** cu norme, limbaj, ritualuri
- ✅ **Raționament cauzal** interventional + abductiv + contrafactual
- ✅ **Experimentare autonomă** cu A/B design + control variables

Prioritatea imediată: **refactorizare structurală** pentru a permite extinderea spre fazele 43+.

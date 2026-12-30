> Historical document, kept for reference. It describes plans and claims that were never all true of the code; see the [README](../../README.md) for the current state.

# Genesys Kronos — Fazele 43-50: Roadmap Proto-AGI

## Viziune de Ansamblu

Fazele 43-50 completează tranziția de la **agent cognitiv** la **agent cu conștiință situațională deplină**. Fiecare fază construiește pe mecanismele existente (marcat cu →) și introduce o capacitate nouă fundamentală.

```mermaid
flowchart LR
    P43["43: Mental Time Travel"] --> P44["44: Pragmatic Language"]
    P44 --> P45["45: Emotional Contagion"]
    P45 --> P46["46: Dreaming & Replay"]
    P46 --> P47["47: Moral Reasoning"]
    P47 --> P48["48: Distributed Cognition"]
    P48 --> P49["49: Autobiographical Memory"]
    P49 --> P50["50: Cognitive Unification"]
```

---

## Faza 43: Mental Time Travel (Episodic Future Thinking)

**Bază existentă:** → CounterfactualEngine (trecutul) + NFM (predicție 1-step) + NarrativeSelf (identitate)

**Ce lipsește:** Agenții pot gândi „ce-ar fi fost dacă" (trecut) dar NU pot simula „ce se va întâmpla dacă" (viitor). NFM face predicții 1-step; nu există planificare pe orizont lung în spațiul neural.

### Componente Noi

#### `cognition/mental_time_travel.py`

```python
class FutureSimulator:
    """Imaginează traiectorii viitoare prin rollout NFM multi-step."""
    
    MAX_HORIZON = 10  # ticks în viitor
    BRANCH_FACTOR = 3  # câte alternative per step
    
    def imagine_future(self, agent, nfm, plan: list[str], location: str) -> list[FutureTrajectory]:
        """Simulează execuția unui plan pe MAX_HORIZON pași.
        
        Returnează traiectorii cu scor cumulativ + incertitudine crescătoare.
        """
    
    def compare_plans(self, trajectories_a, trajectories_b) -> str:
        """'Dacă merg la pădure vs câmp, ce e mai bine pe termen lung?'"""
    
    def detect_future_threat(self, agent, nfm, location) -> FutureThreat | None:
        """Anticipare proactivă: 'Dacă nu mănânc acum, peste 5 ticks voi fi critic.'"""

class EpisodicProjection:
    """Proiecție a experienței trecute în scenarii viitoare.
    
    Folosește memoria episodică (HierarchicalMemory) pentru a 
    identifica situații similare din trecut și a extrapola.
    """
    
    def project(self, agent, current_state, semantic_facts) -> list[Projection]:
        """'Ultima dată când am fost flămând în pădure noaptea, am murit aproape.'"""
```

### Integrare Pipeline
- **Global Workspace** primește bid de la `FutureSimulator` cu urgency bazat pe threat distance
- **HTN Planner** primește `future_threats` ca input pentru goal generation preemptivă
- **Inner Monologue** primește proiecții: *"Prevăd că peste 5 ticks voi fi prea obosit să mă mai apăr."*

### Metrici Noi
- `future_threats_anticipated` — câte amenințări au fost prezise corect
- `proactive_plan_rate` — % din planuri generate din anticipare vs. reacție

---

## Faza 44: Pragmatic Language (Acte de Vorbire)

**Bază existentă:** → CompositionalTokenGenerator (tokenuri S/P/O) + LanguageDrift + Rumor Exchange

**Ce lipsește:** Limbajul actual transmite doar **fapte** (credințe). Nu există cereri, promisiuni, avertismente, sau negociere structurată. `talk` = schimb de zvonuri.

### Componente Noi

#### `cognition/pragmatics.py`

```python
class SpeechAct(Enum):
    ASSERT = "assert"       # "Pădurea e periculoasă"
    REQUEST = "request"     # "Dă-mi mâncare"
    PROMISE = "promise"     # "Îți voi da lemn mâine"  
    WARN = "warn"          # "Nu merge acolo noaptea"
    THREATEN = "threaten"   # "Dacă nu cooperezi, te izolez"
    NEGOTIATE = "negotiate" # "Îți dau 3 food pentru 2 wood"

class PragmaticEngine:
    """Selectează actul de vorbire optim bazat pe relația socială + scop."""
    
    def select_speech_act(self, speaker, listener, context) -> SpeechAct:
        """ToM-aware: ce act de vorbire va avea cel mai mare efect?"""
    
    def interpret_speech_act(self, listener, act: SpeechAct, content) -> Response:
        """Interpretare bazată pe trust + resentment + mental_model."""

class PromiseTracker:
    """Monitorizează promisiunile făcute și onorate.
    
    Promisiuni neîndeplinite → -trust, +resentment.
    Promisiuni onorate → +trust, +attachment.
    """
    
    def make_promise(self, speaker_id, listener_id, action, deadline_tick): ...
    def check_promises(self, tick) -> list[BrokenPromise]: ...
```

### Integrare
- **`handle_talk()`** devine multi-modal: nu doar `_exchange_rumors()` ci și `_exchange_speech_acts()`
- **Trade** folosește `NEGOTIATE` cu contra-oferte bazate pe ToM
- **Norms Engine** observă acte de vorbire pentru cristalizare (ex: warn-urile repetate devin norme)
- **Trust/Resentment** se actualizează din promise tracking

---

## Faza 45: Emotional Contagion & Empathy

**Bază existentă:** → Emoții individuale (fear, calm, curiosity) + ToM (predicție comportament) + Social Network

**Ce lipsește:** Emoțiile nu se transmit prin observare. Un agent speriat nu face pe alții să se teamă. Nu există empatie (a simți ce simte altul).

### Componente Noi

#### `cognition/emotional_contagion.py`

```python
class EmotionalContagion:
    """Emoțiile se propagă prin proximitate și observare."""
    
    CONTAGION_RADIUS = 3  # celule
    SUSCEPTIBILITY_BASE = 0.15
    
    def propagate(self, agents_in_range: list[AgentState]) -> list[EmotionDelta]:
        """Fear, calm, curiosity se transmit ponderat de:
        - attachment (prietenii influențează mai mult)
        - familiarity (necunoscuții influențează mai puțin)
        - susceptibility = 1.0 - calm (stresul crește susceptibilitatea)
        """
    
    def compute_empathy_response(self, observer, target) -> EmpathySignal:
        """Empatie = ToM emotional: 'Simt că el e speriat.'
        
        Declanșează altruism: dacă empathy > threshold → goal 'help_agent'
        """

class MoodField:
    """Câmp emoțional spatial — fiecare locație are un 'mood' emergent."""
    
    def update(self, agents: list[AgentState], world: WorldState): ...
    def get_mood_at(self, position) -> dict[str, float]: ...
```

### Integrare
- **BiologicalPhase** (în prezent goală!) primește logica de contagion emoțională
- **Utility Engine** primește `mood_field` ca factor de decizie pentru mișcare
- **HTN Planner** generează goal `help_agent` când empathy > 0.6
- **Metrici:** `emotional_synchrony` — corelația Pearson între emoțiile agenților apropiați

---

## Faza 46: Dreaming & Experience Replay

**Bază existentă:** → HierarchicalMemory (episodic → semantic) + NFM (forward model) + MBRL (actor-critic)

**Ce lipsește:** Consolidarea memoriei are loc doar prin reguli simple de pattern. Nu există un mecanism de „vis" — reluarea și recombinarea experiențelor offline pentru învățare accelerată.

### Componente Noi

#### `cognition/dreaming.py`

```python
class DreamEngine:
    """Replay offline + recombinare creativă a experiențelor.
    
    Activat când agentul doarme (rest la noapte).
    """
    
    def generate_dream(self, agent, memory_store, nfm) -> Dream:
        """1. Selectează 5-10 experiențe recente cu emotional_intensity mare
        2. Recombină: schimbă acțiunea din experiența A cu contextul din B
        3. Simulează prin NFM: ce s-ar fi întâmplat?
        4. Dacă rezultat mai bun → consolidează ca regulă nouă
        """
    
    def replay_for_learning(self, agent, mbrl, experiences) -> float:
        """Experience replay standard: re-antrenează MBRL pe experiențe trecute.
        
        Prioritized replay: experiențele cu TD-error mare au prioritate.
        """
    
    def creative_recombination(self, exp_a, exp_b, nfm) -> Insight | None:
        """'Ce-ar fi dacă acțiunea din situația A o aplic în situația B?'
        
        Insight-urile validate devin reguli sau scopuri intrinsece.
        """
```

### Integrare
- **`handle_rest()`** declanșează `DreamEngine` când `is_night=True`
- **Rule Induction** primește reguli din vise validate
- **Inner Monologue:** *"Am visat că gather în forest noaptea dă mai mult wood — voi testa."*
- **Curiosity Engine** primește insight-urile ca hipoteze de testat

---

## Faza 47: Moral Reasoning

**Bază existentă:** → EmergentNorms (norme sociale) + SelfModifier (propuneri democratice) + PromiseTracker (F44)

**Ce lipsește:** Normele sunt statistice (ce fac majoritatea), nu morale (ce e corect). Nu există dilemă morală, sacrifice, sau judecată etică.

### Componente Noi

#### `cognition/moral_reasoning.py`

```python
class MoralFramework(Enum):
    UTILITARIAN = "utilitarian"      # maximizează bunăstarea totală
    DEONTOLOGICAL = "deontological"  # respectă regulile indiferent de consecințe
    VIRTUE = "virtue"                # acționează conform caracterului

class MoralReasoner:
    """Evaluează acțiunile prin prisma morală."""
    
    def evaluate_action(self, agent, action, context) -> MoralJudgment:
        """Scor moral = f(framework, consecințe estimate, norme internalizate).
        
        Dilemă morală: când utilitarian vs deontological dau răspunsuri diferite.
        """
    
    def resolve_dilemma(self, agent, judgments: list[MoralJudgment]) -> Resolution:
        """Agent-ul alege framework-ul bazat pe:
        - Identitate narativă (optimist → utilitarian)
        - Experiență (victimele deontologiei → shift utilitarian)
        - Influență socială (prietenii influențează framework-ul)
        """

class MoralReputation:
    """Extinde reputația cu dimensiune morală.
    
    Agenții care sacrifică pentru alții câștigă 'moral_standing'.
    """
```

### Integrare
- **Utility Engine** primește `moral_modifier` pe lângă celelalte scoruri
- **Global Workspace** primește bid de la `MoralReasoner` cu urgency ridicat în dileme
- **Narrative Identity** integrează moral framework ca trait: *"Sunt un utilitarian."*

---

## Faza 48: Distributed Cognition (Extended Mind)

**Bază existentă:** → WorldWiki (knowledge base) + Artifacts (write/read) + Tool Affordances

**Ce lipsește:** Cogniția e 100% internă. Agenții nu pot externaliza cunoașterea în mediu (semne, hărți, monumente) și nici folosi mediul ca extensie a memoriei.

### Componente Noi

#### `cognition/distributed_cognition.py`

```python
class CognitiveArtifact:
    """Obiect plasat în lume care poartă informație."""
    artifact_type: str  # "sign", "map", "monument", "warning_marker"
    content: dict       # informația codificată
    placed_by: str      # agent_id
    position: Position
    durability: float   # se degradează în timp

class ExtendedMindEngine:
    """Agenții externalizează cogniția în mediu."""
    
    def place_cognitive_artifact(self, agent, world, content) -> CognitiveArtifact:
        """'Pun un semn de avertizare la pădure.'"""
    
    def read_nearby_artifacts(self, agent, world) -> list[CognitiveArtifact]:
        """Percepție pasivă: artefactele din range sunt 'citite' automat."""
    
    def collective_map(self, artifacts) -> SpatialKnowledgeMap:
        """Emerge o hartă colectivă din semnele individuale."""
```

### Integrare
- **Acțiune nouă: `place_sign`** — plasează CognitiveArtifact în lume
- **Percepție** detectează artefacte ca stimuli speciali (alta decât `WorldStimulus`)
- **Belief Revision** acceptă artefacte ca sursă de credințe (încredere = durability × trust_in_author)
- **Cultural Evolution** — artefactele devin parte din cultura materială persistentă

---

## Faza 49: Autobiographical Memory

**Bază existentă:** → NarrativeSelf (ultimele 100 events) + HierarchicalMemory (episodic→semantic) + SemanticFacts

**Ce lipsește:** Memoria narativă e un buffer circular simplu. Nu există **autobiografie structurată** — capitole, perioade, momente definitorii, sau self-defining memories.

### Componente Noi

#### `memory/autobiographical.py`

```python
class LifeChapter:
    """O perioadă semnificativă din viața agentului."""
    title: str            # "Iarna Foametei", "Era Alianței cu B"
    start_tick: int
    end_tick: int | None
    defining_events: list[NarrativeEvent]
    emotional_theme: str  # "struggle", "growth", "loss", "mastery"
    lessons: list[str]    # reguli derivate din capitol

class AutobiographicalMemory:
    """Structurează experiența în capitole cu sens."""
    
    def detect_chapter_boundary(self, agent, events) -> bool:
        """Detectează tranziții semnificative:
        - Schimbare dramatică de stare (health drop, role change)
        - Pierderea/câștigarea unui ally
        - Mutarea într-o locație nouă pe termen lung
        """
    
    def summarize_chapter(self, chapter: LifeChapter) -> str:
        """Generează rezumat semantic: 'Am supraviețuit iernii datorită 
        alianței cu Agent_B, care m-a învățat să adun mai eficient.'"""
    
    def self_defining_memories(self) -> list[NarrativeEvent]:
        """Top-5 momente care definesc cine sunt (peak emotional intensity)."""
    
    def life_story(self) -> str:
        """Narativ complet: capitole + lecții + identitate curentă."""
```

### Integrare
- **Narrative Identity** devine viewer pe AutobiographicalMemory (nu mai are buffer propriu)
- **Moral Reasoning** consultă `lessons` din capitole anterioare
- **Goal Generation** generează scopuri din lecțiile neîncheiate
- **Inner Monologue:** *"În 'Capitolul Foametei' am învățat să pun gather above explore."*

---

## Faza 50: Cognitive Unification (The Binding Problem)

**Bază existentă:** → Global Workspace (arbitraj), toate fazele anterioare

**Ce lipsește:** Global Workspace e un simplu comparator de scoruri. Nu există integrare profundă între module — fiecare subsistem operează independent. Faza 50 le unifică într-un **flux conștient coerent**.

### Componente Noi

#### `cognition/unified_consciousness.py`

```python
class CognitiveBinding:
    """Leagă output-urile tuturor modulelor într-o reprezentare unificată."""
    
    def bind(self, agent, tick) -> UnifiedState:
        """Combină:
        - Percepție (ce văd?)
        - Emoție (ce simt?)
        - Memorie (ce știu?)
        - Scop (ce vreau?)
        - Moral (ce e corect?)
        - Social (ce cred alții?)
        - Temporal (ce va fi?)
        
        → O singură reprezentare vectorială corentă
        """

class AttentionalGating:
    """Controlează ce informație ajunge la conștiință.
    
    Bottom-up: stimuli salienti (attention.py existent)
    Top-down: relevanță pentru scopul activ (NOU)
    """
    
    def gate(self, unified_state, active_goal) -> FilteredState:
        """Filtrare top-down: informația irelevantă scopului curent 
        e suprimată activ, nu doar ignorată."""

class StreamOfConsciousness:
    """Generează fluxul de conștiință — inner monologue unificat.
    
    În loc de append-uri disparate din 10 module diferite,
    un singur narativ coerent per tick.
    """
    
    def generate(self, binding: UnifiedState, gating: FilteredState) -> str:
        """'Sunt flămând (percepție internă), văd field-ul (percepție externă),
        Agent_B e acolo (social), amintesc că field-ul avea mâncare (memorie),
        ar trebui să merg dar e noapte (temporal) și am promis lui C să 
        rămân (moral). Decid să merg oricum — foamea e critică.'
        """

class CognitiveDashboard:
    """Vizualizare real-time a stării unificate pentru Web UI.
    
    Afișează binding-ul curent al fiecărui agent ca o 'radar chart'
    cu axele: Perception, Emotion, Memory, Goal, Moral, Social, Temporal.
    """
```

### Integrare
- **Global Workspace** devine consumer al `CognitiveBinding` (nu mai primește bid-uri izolate)
- **Inner Monologue** devine output al `StreamOfConsciousness` (nu mai e listă de append-uri)
- **Web UI** afișează `CognitiveDashboard` per agent
- **Metrici:** `cognitive_coherence` — cât de consistent e binding-ul între tick-uri

---

## Rezumat Comparativ

| Fază | Capacitate | Inspirație Neuroștiințifică | Complexitate |
|------|-----------|---------------------------|-------------|
| 43 | Mental Time Travel | Hippocampus prospection | ⭐⭐⭐ |
| 44 | Pragmatic Language | Broca/Wernicke pragmatics | ⭐⭐⭐ |
| 45 | Emotional Contagion | Mirror neurons | ⭐⭐ |
| 46 | Dreaming & Replay | REM consolidation | ⭐⭐⭐ |
| 47 | Moral Reasoning | Prefrontal cortex | ⭐⭐⭐⭐ |
| 48 | Distributed Cognition | Extended Mind (Clark & Chalmers) | ⭐⭐ |
| 49 | Autobiographical Memory | Medial temporal lobe | ⭐⭐⭐ |
| 50 | Cognitive Unification | Global Neuronal Workspace (Dehaene) | ⭐⭐⭐⭐⭐ |

## Ordine Recomandată de Implementare

> [!IMPORTANT]
> **Prerequisite:** Refactorizarea `planner.py` și `pipeline.py` (din analiza anterioară) **trebuie** făcută înainte de orice fază nouă. Pipeline-ul actual nu poate absorbi 8 faze noi.

1. **F45** (Emotional Contagion) — cea mai simplă, umple `BiologicalPhase` goală
2. **F43** (Mental Time Travel) — extinde NFM existent, impact mare
3. **F44** (Pragmatic Language) — extinde `handle_talk`, fundamentală pentru F47
4. **F46** (Dreaming) — extinde `handle_rest`, accelerează learning-ul
5. **F48** (Distributed Cognition) — acțiune nouă, relativ izolată
6. **F49** (Autobiographical Memory) — refactorizare NarrativeSelf
7. **F47** (Moral Reasoning) — necesită F44 + F49
8. **F50** (Cognitive Unification) — capstone, necesită toate celelalte

## Estimare Efort

| Fază | Fișiere Noi | Linii Estimate | Teste Estimate |
|------|------------|---------------|----------------|
| 43 | 1 | ~300 | ~20 |
| 44 | 1 | ~350 | ~25 |
| 45 | 1 | ~200 | ~15 |
| 46 | 1 | ~280 | ~20 |
| 47 | 1 | ~320 | ~20 |
| 48 | 1 | ~250 | ~15 |
| 49 | 1 | ~300 | ~20 |
| 50 | 1 | ~400 | ~25 |
| **Total** | **8** | **~2,400** | **~160** |

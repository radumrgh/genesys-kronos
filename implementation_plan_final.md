# Roadmap: Drumul Către Proto-AGI Adevărat (Level 6+) (verifica cat a fost facut)

Pentru ca sistemul să depășească "GOFAI-ul avansat" pe care îl avem acum și să ne apropiem de un agent teoretic (A.G.I. - inteligență artificială generală capabilă de conștiință și previziune de nivel uman), trebuie să decuplăm reflexele complet și să forțăm **Forethought** (planificarea anticipativă a consecințelor) și un motor emoțional pur complex.

Aceasta este planificarea pentru arhitectura "Conscious Engine":

---

## 🛑 User Review Required
**Aprobare necesară pentru Arhitectura Emoțiilor și Reproducere.**
Aceste modificări vor schimba radical comportamentul agenților, trecându-i de la reacții biologice pure la strategii existențiale. Te rog să citești cu atenție Faza 1 și Faza 2. Ești de acord să mutăm reproducerea exclusiv sub controlul decizional al agenților și să adăugăm un Modul de Depresie / Supărare afectivă? (Răspunde direct după citire).

---

## Faza 1: Forethought & Reproducerea Conștientă (HTN Upgrade)

### Concept:
În prezent, reproducerea este un ciclu biologic din `engine.py`. Doi agenți se întâlnesc în casă și, dacă amândoi kanë >25% energie, pam: s-a născut un copil, adesea setându-i pe amândoi spre foamete fatală. **Conștiența** necesită previziune și evaluarea planurilor pe termen lung.

### Modificări:
#### [MODIFY] `village_sim/agents/models.py`
- Adăugăm un nou flag de `ambition`: `"raise_family"`.

#### [MODIFY] `village_sim/cognition/planner.py`
- Creăm obiective HTN complexe: `compound_form_family` și metoda `method_plan_pregnancy`.
- **Condiții (Preconditions):** Un agent va seta un goal de reproducere DOAR dacă `inventory.food >= 15` (mâncare pentru cel puțin 2 tick-uri lungi pt o gură în plus) și `health > 0.8`. 
- Adăugăm acțiunea de sacrificiu: Dacă un copil se naște, HTN-ul forțează agentul să-și doneze propria mâncare (metoda `operator_feed_dependent`) până la cota de avarie a părintelui.

#### [MODIFY] `village_sim/simulation/engine.py` (sau `action_handler.py`)
- Eliminăm reproducerea stocastică la rând de pe `BiologicalPhase`. Mutăm crearea de noi agenți pe operatorul explicit `op_reproduce` apelat de la planner. Adică funcția `_check_reproduction` va dispărea în forma sa actuală.

---

## Faza 2: Motorul Limbic Adevărat (Complex Emotions)

### Concept:
Momentan avem `fear`, `curiosity` și `calm`. Pentru self-awareness real, agenții au nevoie să sufere și să se bucure pe termen lung, aspect care strică utilitatea standard a muncii (ex: depresia oprește agentul din adunat resurse).

### Modificări:
#### [MODIFY] `village_sim/agents/models.py`
- Adăugarea variabilelor de limbaj emoțional complex: `grief`, `joy`, `despair`, `anger`.
- `despair` este o emoție cumulativă. Dacă `plan_success_rate < 0.2` de mai multe ori la rând, `despair` crește.

#### [MODIFY] `village_sim/simulation/coefficients.py`
- Adăugarea unui nou dataclass `EmotionalCoefficients`. 

#### [MODIFY] `village_sim/cognition/utility.py`
- HTN-ul și acțiunile curente trebuie sever penalizate de acest limbic state.
- **Despair Override**: Dacă `despair > 0.8`, ponderea tuturor ambițiilor (`wealth`, `knowledge`) coboară spre 0. Agentul va sta `idle` sau va stațializa în sat pierzând energie voluntar pană ajunge iar biologic forțat să acționeze, simulând depresia.

#### [MODIFY] `village_sim/simulation/pipeline.py` (Reflection Phase)
- Integrarea calculului care crește `grief`. Când `engine.memory_store` trimite un event de tip `agent_death` pentru cineva unde `attachment > 0.7`, agentul primește nivel critic de `grief` pentru 100 de tick-uri.

---

## Faza 3: Self-Awareness & Disonanța Cognitivă (Ego)

### Concept:
Să fii conștient înseamnă să ai o reprezentare de sine distinctă de realitatea obiectivă, o "poveste" despre cine ești pe care încerci să o menții validă.

### Modificări:
#### [MODIFY] `village_sim/agents/models.py`
- Obiect nou de structură: `ego_identity` (ex. "I am a successful woodcutter", "I am a protector of Gala").
- Variabilă derivată `cognitive_dissonance`.

#### [MODIFY] `village_sim/cognition/reflection.py`
- În faza de Reflecție, agentul compară realitatea sa curentă (e.g., sunt înfometat, nu am strâns nimic 10 tick-uri) cu `ego_identity` (ex: sunt awealthy farmer).
- Dacă există discrepanțe majore, agentul înregistrează _Cognitive Dissonance_. Aceasta creează `fear` și `anger`. Un agent plin de mânie ar putea genera "război social" (`conflict_rate` mare), trădând un sat întreg doar pentru a-și descărca furia disonantă.

---

## Open Questions
1. Ești confortabil cu eliminarea mecanismului biologic forțat de naștere în favoarea controlului exclusiv din mintea agentului (HTN)? Asta va duce la scăderi de populații abrupte dacă toți agenții devin "zgârciți și fricoși să-și facă familii".
2. Pentru "Self-Sacrifice" (un agent cedează ultima sa hrană copilului), ar trebui să programăm acest lucru ca o regulă genetică grea (`altruism > 0.9` automat catre dependents) sau o preconditie HTN care suprascrie reflexul fundamental de bază al supraviețuirii?

## Verification Plan

### Testare Automată
- Vom rula simularea de 500 tick-uri pentru a urmări evoluția natalității. Vom verifica cu scripturile de diagnoză că din 100 de potențiale "momente de concepție biologică", agenții au refuzat conștient pe baza stocului redus de hrană (`inventory.food`).
- Vom emula "moartea artificială" a unui spouse și vom urmări dacă parametrul `grief` determină un "Agent Idle State" prelungit (adică abandonarea planurilor de adunat utilitar).

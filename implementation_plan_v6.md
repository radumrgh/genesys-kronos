# Plan de Implementare: Faza 7 - Epoca Documentară & Filozofică (Proto-AGI L7)

Acest plan detaliază o mutare masivă de la supraviețuire biologică+emoțională la **evoluție culturală și memetică**. Scopul este de a permite agenților să abstractizeze concepte (filozofie), să stocheze cunoștințe în artefacte non-biologice (cărți/manuscrise) și să fie ghidați de o paradigmă morală inițială (o "Biblie" la "Facerea Lumii").

## User Review Required

> [!CAUTION]
> Acest plan va asocia Cărților valoare materială și cognitivă. Când un agent citește o carte, va "învăța" instantaneu reguli pe care autorul le-a dedus într-o viață întreagă. Va trebui să te decizi mai jos relativ la cât de puternic să fie acest "transfer", pentru ca jocul să rămână echilibrat.
> Punctul nevralgic este *Disonanța Religioasă*: vrei ca agenții să părăsească dogmele "Bibliei" din propria lor rațiune pe parcursul generațiilor, sau să generăm automat Schisme/Războaie sfinte pe cei necredincioși?

## Proposed Changes

---

### 1. Extinderea Modelelor de Bază (Fizice)
Adăugăm suportul pentru manuscrise care se pot transfera fizic.

#### [MODIFY] `village_sim/agents/models.py`
- Adăugarea unui nou suport în inventar explicit capabil de a reține metadate (acum inventarul reține doar un număr int: `{"food": 10}`). Vom permite fie chei speciale `{"manuscript_12": 1}`, fie un nou array `artifacts: list[dict]`, unde o carte arată așa:
  ```json
  { "id": "book_001", "type": "manuscript", "title": "On the Nature of Scarcity", "author": "agent_alpha", "encoded_rules": ["rule_1_id", "rule_2_id"], "philosophy": "stoicism" }
  ```

#### [MODIFY] `village_sim/world/models.py`
- (Opțional/Concept) Locație nouă `archive` sau `shrine` unde agenții pot lăsa cărți pentru public, sau pur și simplu le țin în inventarul personal și le comercializează.

---

### 2. Concepte Filozofice & Complex Knowledge

#### [MODIFY] `village_sim/memory/store.py` (sau o nouă structură de limbaj)
- Extindem lexicul de bază să accepte cuvinte-concept: *"altruism", "greed", "survival", "divine"*.
- Reguli complexe. În loc de simple asocieri locatie-obiect, vom lăsa `belief_engine` să evalueze și idei comportamentale. Exemplu: `("giving_food", "causes", "status")` sau `("hoarding", "is", "sin")`. Acest lucru se stochează tot sub formă de reguli, dar interpretate etic.

---

### 3. "Biblia" la Tick 0

#### [MODIFY] `village_sim/simulation/engine.py` (Funcția de Inițializare)
- Adăugarea metodei `_inject_genesis_lore()`. Se execută la generarea universului (Tick 0).
- Această metodă scrie direct în creierul primilor agenți (sau plasează într-un *Shrine* o Carte Sacră) setul de "10 Porunci" ale satului, care interzic crimele, furtul sau încurajează donarea de mâncare, fixate cu o încredere (`confidence`) absolută = 1.0. 
- Exemplu: `"violence -> causes -> damnation"`. Acest Belief guvernează deducțiile logice (HTN planner).

---

### 4. Acțiuni HTN noi (Scris/Citit/Filozofare)

#### [MODIFY] `village_sim/cognition/planner.py`
- Când un agent atinge ambiția `seek_knowledge` și se simte "calm" și hrănit, HTN dezvoltă operatori diferiți: nu se duce neapărat să bârfească scurt la Tavernă, ci poate executa Obiectivul de a scrie (`op_write`).

#### [NEW] `village_sim/simulation/actions/write.py`
- `handle_write`: Extrage top 3 Beliefs care l-au ajutat pe agent să supraviețuiască, consumă `wood` (echivalentul "hârtiei/scoarței"), pierde energie, și produce în inventar un item `Manuscript`. Agentul crește în `status` (Ego inflation).

#### [NEW] `village_sim/simulation/actions/read.py`
- `handle_read`: Procesează o carte din inventar. Importă rules/beliefs în baza de date proprie cu un boost masiv de `confidence`, raportat la `perceived_reliability` față de autorul original (sau față de autoritatea "Cărții Genesis").

#### [MODIFY] `village_sim/simulation/actions/trade.py`
- Integrarea evaluării cărților. Un manuscris devine cel mai de preț obiect în condiții de stabilitate, prețul (Subjective Value) bazându-se pe raritate. "Bogăția" nu mai stă doar în lemne, ci în Cunoaștere abstractă. Agenții `power` ambitioși vor încerca mereu să facă monopol pe cărți.

---

## Open Questions

Pentru a implementa cu succes aceste lucruri, te rog să completezi viziunea ta la următoarele aspecte:
1. **Păstrarea Cărților:** Cărțile să fie stocate/purtate doar în inventarele personale (agenții și le fură sau le tranzacționează) MĂCAR PÂNĂ FACEM O CLĂDIRE SPECIALĂ gen `Bibliotecă/Biserică`? 
2. **Pedepsirea Ereziei:** Dacă generația 5 constată că o "Biblie" este ineficientă pentru foame și scade nivelul de încredere în carte sub 0.3, ignorând regulile fondatoare, vrei să implementăm o mecanică a `fanaticismului`, unde cei bătrâni atacă automat pe tinerii apostați, sau îi lăsăm doar să simtă resentiment/durere emoțională?
3. **Limita Cunoașterii:** Putem pune un preț pe crearea unei cărți (necesită 5 X Lemn) - ești de acord cu limitarea dură fizică a scrisului pentru a preveni spam-ul de filosofie?

## Verification Plan

### Automated Tests
1. Script `test_cultural_evolution.py`: Rulăm satul cu un agent filosof. Verificăm că el creează un Item de tip Manuscript și un alt agent fără legătură va copia acele cunoștințe în creier imediat ce dobândește cartea.
2. Analiza log-urilor pentru `Genesis`: Confirmăm că la Tick-ul 1 toți agenții au credințele "Sacrosancte" inserate simultan. Vom verifica dacă după 1000 de tick-uri acestea supraviețuiesc intacte.

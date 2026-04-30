# Genesys Kronos — Plan de Execuție Revizuit

## Obiectiv
Stabilizare arhitecturală + Quick Wins critice, fără a adăuga feature-uri cognitive noi în această fază.

---

## Tier 0: Fundație Arhitecturală (SDK public)

**Motivație:** Toți consumatorii actuali (CLI, TUI, Web UI, teste, benchmark-uri) accesează `SimulationEngine` direct sau prin importuri ad-hoc. Orice refactor intern sparge consumatorii. Un SDK definește un contract public stabil.

### 0.1 `village_sim.sdk` — Python SDK
- Clase publice: `Simulation`, `AgentHandle`, `WorldView`, `ConfigBuilder`, `Snapshot`
- Event hooks: `on_tick`, `on_agent_death`, `on_benchmark_complete`
- Interzice accesul direct la `engine.action_handler`, `engine.memory_store`
- Refactorizează `server.py`, `cli.py`, `tui.py` să consume SDK

### 0.2 Unificare entry points
- Un singur CLI: `genesys run`, `genesys serve`, `genesys benchmark`, `genesys tui`

---

## Tier 1: Quick Wins (Bug Fixes)

| # | Acțiune | Status cod | Impact |
|---|---------|------------|--------|
| 1.1 | **Fix `MBRLManager.load_state_dict()`** | Bug real — face `pass` și pierde weight-uri | 🔴 High |
| 1.2 | **Fix `pipeline.py` `locals()` bug** | `"ts.all_options" in locals()` e mereu `False` | 🟡 Medium |
| 1.3 | **Fix workspace metadata ordering** | `original_action` e salvat **după** overwrite | 🟡 Medium |
| 1.4 | **Deterministic RNG în `MetacognitiveMonitor`** | Folosește `random` global, fără seed | 🟢 Low |
| 1.5 | **Stagger neural training** | Toate modelele antrenate la fiecare tick | 🟢 Low (4 linii) |
| 1.6 | **Clean up `.bak` files** | 5 fișiere `.bak` în `cognition/planning/` | 🟢 Cosmetic |

> **Notă:** Itemul „Fix strategic rumor regression” din planul original a fost **eliminat** — codul actual tratează graceful store-ul gol (`sorted([])` + `next(..., None)` + check `if shared_info is not None`).

---

## Tier 2: Medium-Term (în așteptare, nu în această rundă)

| # | Acțiune | Efort real |
|---|---------|------------|
| 2.1 | MythEngine enrichment | Medium |
| 2.2 | Multi-variable experiment design | Medium-High |
| 2.3 | Forgetting curves | Medium |
| 2.4 | Experiment memory & replication | Medium-High |
| 2.5 | Self-modification safety constraints | Medium |
| 2.6 | Cross-modal attention binding | Medium |

> **Notă:** „Plan repair & quality estimation” a fost **mutat în Tier 3** — necesită redesign HTN (multiple methods per goal, backtracking, failure registry), nu e un patch de 3-5 sesiuni.

---

## Tier 3: Frontier (cercetare, nu în această rundă)

| # | Acțiune |
|---|---------|
| 3.1 | Plan repair & quality estimation |
| 3.2 | Causal abstraction & transfer |
| 3.3 | Coalition negotiation protocol |
| 3.4 | Autonomous curriculum generation |
| 3.5 | Cultural revolution dynamics |

---

## Ordinea de execuție

1. Creează `village_sim/sdk.py`
2. Refactorizează `server.py` să folosească SDK
3. Fix `MBRLManager.load_state_dict()`
4. Fix `pipeline.py` locals bug
5. Fix workspace metadata ordering
6. Deterministic RNG în `MetacognitiveMonitor`
7. Stagger neural training
8. Clean up `.bak` files
9. Rulează testele

---

*Generat: 2026-04-28*

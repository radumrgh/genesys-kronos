# Genesys World: Technical Architecture & Intelligence Specs

This document provides a deep-dive into the engineering principles, cognitive models, and system architecture of the Genesys World simulation (v5.6).

---

## 🏗 System Architecture

The simulation follows a **Modular Pipeline Orchestration** pattern. Instead of a monolithic update loop, the `SimulationEngine` dispatches control to specialized phases.

### 1. The Execution Pipeline (`pipeline.py`)
Each "Tick" (unit of time) consists of the following sequential phases:
- **WorldEventPhase:** Generates stochastic environmental stimuli (noise, shortages, social conflicts).
- **AgentCognitionPhase:** The "Brain" of the simulation. Handles perception, planning (HTN), and action execution.
- **SocialSystemsPhase:** Updates social norms and performs source intelligence audits (verifying rumors).
- **BiologicalPhase:** Manages metabolism (hunger/fatigue drift) and controlled reproduction.
- **ReflectionPhase:** Periodically triggers deep memory processing and rule induction.

### 2. Persistence Layer (`memory/store.py`)
The system uses **SQLite** as a unified memory store. Every belief, relationship, and event is persisted.
- **`agent_state`:** JSON-serialized snapshots of agent vitals and genetic weights.
- **`beliefs`:** Triplets (`subject`, `predicate`, `object`) with confidence scores and source tracking.
- **`rules`:** Induced logic patterns used to modify utility calculations.
- **`village_history`:** High-level narrative logs for epoch tracking.

---

## 🧠 Cognitive Architecture

### 1. Utility-Based Decision Making
Agents evaluate potential actions using a weighted utility function:
$$U(a) = \sum (need_{i} \times weight_{i}) + \text{belief\_modifier} + \text{rule\_bonus}$$
Genetic weights (`genetic_weights`) are mutable, allowing agents to evolve their priorities (e.g., becoming more "altruistic" or "selfish") based on life success.

### 2. HTN Planning (`cognition/planner.py`)
Hierarchical Task Networks allow agents to plan multiple steps ahead.
- **Compound Tasks:** Abstract goals (e.g., `get_food`).
- **Methods:** Different ways to achieve a goal (e.g., `gather` vs `trade`).
- **Operators:** Primitive actions (`op_move`, `op_gather`) that directly interact with the `ActionHandler`.

### 3. Theory of Mind (ToM) & Deception
The `TheoryOfMind` module maintains mental models of other agents:
- **Reliability Tracking:** Agents audit rumors against reality. If Agent A says "Forest is safe" and Agent B finds danger, Agent A's reliability score is penalized.
- **Strategic Deception:** High-resentment or low-trust agents may intentionally share "Fabricated Rumors" to sabotage competitors.

---

## 📈 Sustainable Equilibrium (v5.6)

To achieve 10,000+ ticks without system collapse, the following constraints are implemented:

| Mechanism | Technical Implementation |
| :--- | :--- |
| **Population Cap** | Strict `N=30` limit in `_check_reproduction` to prevent resource exhaustion. |
| **Reproduction** | `max_births_per_tick = 1`. Proximity check (Radius 3) + `LocationType.HOUSE` requirement. |
| **Metabolism** | Hunger growth reduced to `0.008/tick`. Energy recovery in `rest` boosted to `0.40`. |
| **Genetic Inheritance** | Children inherit mean parent weights with a `±10%` mutation drift. |

---

## 🌐 API & Web Interface

### Live Synchronization
- **Backend:** A RESTful wrapper around the engine using `http.server`.
- **Frontend:** Vanilla JS with CSS transitions synchronized to the engine's tick rate.
- **Animation:** 400ms CSS `cubic-bezier` movement interpolation to match the server-side update frequency.

### Telemetry
The `MetricsSummary` class calculates real-time values:
- **Stability Score:** A composite index of village-wide health, energy, and calm.
- **Conflict Rate:** Number of `agent_conflict` events normalized by total ticks.
- **Rules Synthesized:** Count of promoted rules from `rule_candidates` to `active_rules`.

---

## 🛠 Extension Guide

### Adding a New Action
1. Define the action logic in `village_sim/simulation/actions/`.
2. Register the handler in `ActionHandler.execute`.
3. Add the corresponding primitive operator to the `HTNPlanner`.
4. Update `coefficients.py` with base scores for the new utility calculations.

---

*Technical Documentation maintained by Genesys World Core Team.*

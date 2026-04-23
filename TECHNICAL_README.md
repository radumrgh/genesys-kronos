# Genesys World Technical Notes

This document captures the current architecture, execution model, and engineering constraints behind the Genesys World simulation.

## Version Context

- `v10.1`: Technocracy & Industrialization - recipe-based crafting, Archive infrastructure, and public works.
- `v9`: Modern state - dynamic succession, diverse naming, and stable reproduction gating.
- `v8.1`: Meta-learning uses a real online classifier (`SGDClassifier`).
- Current stability pass: survival-first reproduction gating, guaranteed core POIs on compact procedural maps, and Level 11 cognitive stack integration.

## System Architecture

The simulation engine coordinates a modular per-tick pipeline.

### Tick Phases

| Phase | Purpose |
|------|---------|
| `WorldEventPhase` | Generates environmental stimuli and world pressure |
| `PoliticalPhase` | Handles elder election and village-level status updates |
| `SocialSystemsPhase` | Updates rumors, trust, rules, and social exchanges |
| `AgentCognitionPhase` | Runs planning, decision selection, execution, and learning |
| `ReflectionPhase` | Processes beliefs, dissonance, and long-term adaptation |
| `BiologicalPhase` | Kept as a phase boundary, although most survival logic lives elsewhere |

### Persistence

The simulation persists into SQLite through `memory/store.py`.

Primary record types:

- `beliefs`
- `rules`
- `relationships`
- `events`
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

### Social and Epistemic Systems

- belief revision tracks confidence and evidence sources
- rule induction turns repeated experience into reusable heuristics
- theory of mind models the reliability and reputation of other agents
- trust and attachment influence cooperation, grief, rumor spread, and family formation

### Curiosity and Meta-Learning

Curiosity forms hypotheses from observations and decides when information gain is worth the cost of acting.

Meta-learning uses online classification from `scikit-learn` to estimate whether an action context is likely to succeed and then nudges trait weights accordingly.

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

### Official Terminal CLI

The packaged terminal dashboard lives in `village_sim/cli_app.py` and is exposed as:

```bash
genesys-world-cli --ticks 200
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

## Verification Status

Current local validation:

- standard suite: `python -m pytest tests -q`
- result: `50 passed`
- integration-style checks: `python -m pytest tests/integration_tests.py -q`

What the tests currently cover:

- HTN planning and survival interrupts
- utility scoring and action selection
- economy and trading behavior
- language and rumor mechanics
- experiment and crafting flows
- long-run survival and immigration recovery

`tests/test_survival.py` remains part of the standard suite on purpose. It is the project's current long-run regression check for population stability and collapse recovery.

## Recent Profiling Snapshot

A local `cProfile` run over 200 ticks highlighted the current hotspots after the latest memory pass:

- movement option generation and location lookups
- SQLite `execute` volume during writes and rule reads
- rule lookup and belief decay work
- state persistence, especially agent snapshot writes

The last optimization pass removed repeated world/agent rehydration from reflection and moved recent-event reads onto an in-memory cache. That shifted the bottleneck away from recent event fetches and toward write-heavy paths, movement scoring, and persistence.

## Current Constraints

- Performance at scale is still limited by cognition-heavy per-agent work, event creation, and repeated memory queries.
- Seed sensitivity remains noticeable in long runs and benchmark scenarios.
- Browser and Godot interfaces are prototypes and should be treated as consumers around the simulation, not as the core surface area.

## Extending the Project

When adding a new capability:

1. Implement the behavior in `village_sim/cognition/`, `village_sim/simulation/`, or `village_sim/world/`.
2. Wire it into the engine or pipeline in a way that preserves tick order.
3. Add focused tests under `tests/`.
4. Update docs only after the behavior and tests agree.

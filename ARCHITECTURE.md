# Architecture

## Overview

```
web server   TUI   CLI   your script
     \        |     |      /
        village_sim/sdk.py            public API
               |
    simulation/engine.py              one village: state, modules, tick loop
      |        |         |
   world/   agents/   cognition/      map, villagers, modules used in a tick
               |
           memory/                    SQLite storage
```

`main.py` and `run_benchmark.py` use the engine directly.

| Path | Contents |
|------|----------|
| `village_sim/sdk.py` | `Simulation`, `ConfigBuilder`, agent handles, hooks for ticks, events and deaths |
| `village_sim/config.py` | `SimulationConfig`: every setting, checked when created |
| `village_sim/rng.py` | Named random streams derived from the seed |
| `village_sim/simulation/engine.py` | `SimulationEngine`: builds or loads a village and advances it |
| `village_sim/simulation/pipeline.py` | The phases of a tick |
| `village_sim/simulation/action_handler.py`, `village_sim/simulation/actions/` | What each action does |
| `village_sim/simulation/scenarios.py` | Scenarios: settings and starting conditions |
| `village_sim/simulation/snapshot.py` | The whole state as one JSON-ready dictionary, used by the web page |
| `village_sim/simulation/baselines.py` | Simple controllers to compare against |
| `village_sim/simulation/metrics.py`, `village_sim/simulation/benchmark.py` | Measurements of a run, and runs over scenarios and seeds |
| `village_sim/simulation/fingerprint.py` | A hash of the state, to compare two runs exactly |
| `village_sim/world/` | Grid, locations, map generation, path finding |
| `village_sim/agents/` | Villager state, creation, reputation, social network |
| `village_sim/cognition/` | Planner, utility scoring, beliefs, rules, and the experimental modules |
| `village_sim/memory/` | Events, beliefs, rules, relationships and saved state |
| `village_sim/web/` | Web server and page |
| `village_sim/tui_app.py`, `village_sim/cli_app.py` | Terminal interfaces |

## A tick

`SimulationEngine.step()` advances the clock and runs these phases in order,
inside one database transaction:

1. **World events**: forest noise, shortages and conflicts, by chance.
2. **Politics**: every 100 ticks the oldest villager becomes elder.
3. **Agents**: each living villager in turn goes through needs and ageing,
   perception, modelling of others, planning, action, and learning from the result.
4. **Social systems**: norms, language, alliances, relationships.
5. **Cultural upheaval**: conflicts between norms.
6. **Reflection**: every few ticks, beliefs and rules are revised from recent events.

Villagers act one after another, so later ones see what earlier ones did. If
fewer than three are alive, two or three migrants arrive; this is checked every
20 ticks. The state is saved at the end of the tick, or every
`persist_interval` ticks.

### How a villager decides

With the default `cognitive` controller, a hierarchical planner turns goals into
a list of steps and proposes the next one. A utility engine scores the possible
actions. Its choice replaces the planned step if a learned rule speaks against
that step, if something urgent happens nearby, or if a rule supports a clearly
better option. Other controllers replace this whole decision.

## Storage

A village is one SQLite file, with a `checkpoints` folder beside it for neural
network weights. Villages in the same folder share that folder, so keep them in
separate folders. The web server also writes the scenario name to a `.scenario`
file next to its database.

## Web server

Flask answers each request in its own thread and the engine is not thread-safe.
`Village` in `village_sim/web/server.py` therefore owns the simulation, and
every access takes its lock. States are sent to browsers while the lock is held,
so they arrive in order. Each state has a `run_id` that changes when a new
village starts, which tells the page to clear its log and charts.

| Request | Effect |
|---------|--------|
| `GET /api/state` | current snapshot |
| `POST /api/tick` | advance one tick, return the snapshot |
| `POST /api/reset?scenario=C` | start a new village; 400 for an unknown scenario |
| `GET /api/scenarios` | the available scenarios |

Socket.IO clients send `tick`, `reset` and `auto_tick`, and receive
`state_update`, `auto_run` and `server_error`.

## Reproducibility

The same settings, seed and code give the same run in any process;
`tests/test_determinism.py` checks this. New randomness must come from a named
stream in `village_sim/rng.py`, so that adding or removing a component does not
change the numbers that others draw. Older code still shares the single stream
`engine.rng`, so removing such a component does reshuffle the rest.

## Known limits

Found by an audit of commit `1af2cd9` in December 2026. Check the code before
relying on any of these, because repairs are under way.

- Most actions are moves, and villagers under the `cognitive` controller are
  often exhausted.
- The `greedy` and `oracle` baselines did not recognise houses as places to rest,
  so results against them were not valid comparisons. The `random` baseline can
  pick a place that does not exist, which stops the run with `KeyError: 'home'`.
- Many modules in `village_sim/cognition/` run without affecting any action.
  Being called in a tick is not evidence of an effect; compare runs with and
  without the module.
- Myths and rituals have never appeared in an ordinary run.
- A continued village loses the position of its random generators, most of its
  learned networks, its alliances and its myths.
- Each snapshot reads the full event history again, so long runs become slower
  when they are watched in the browser.
- The web server refuses requests from other sites by comparing `Origin` with
  `Host`, but does not check `Host` itself, so an attack by DNS rebinding could
  still control the village.

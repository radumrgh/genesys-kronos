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
| `village_sim/simulation/population.py` | The only way villagers join (`add`) or die (`kill`) |
| `village_sim/simulation/checkpoint.py` | The whole engine as bytes, and the version of the code that wrote them |
| `village_sim/simulation/action_handler.py`, `village_sim/simulation/actions/` | What each action does |
| `village_sim/simulation/scenarios.py` | Scenarios: settings and starting conditions |
| `village_sim/simulation/snapshot.py` | The whole state as one JSON-ready dictionary, used by the web page |
| `village_sim/simulation/baselines.py` | Simple controllers to compare against |
| `village_sim/simulation/metrics.py`, `village_sim/simulation/benchmark.py` | Measurements of a run, and runs over scenarios and seeds |
| `village_sim/simulation/run_stats.py` | Measurements taken every tick: wellbeing, births, migrants |
| `village_sim/simulation/ablation.py` | Paired comparisons with and without a component |
| `village_sim/simulation/fingerprint.py` | A hash of the state, to compare two runs exactly |
| `village_sim/world/` | Grid, locations, map generation, path finding |
| `village_sim/agents/` | Villager state, creation, reputation, social network |
| `village_sim/cognition/` | Planner, utility scoring, beliefs, rules, and the experimental modules |
| `village_sim/memory/` | Events, beliefs, rules, relationships and saved state |
| `village_sim/web/` | Web server and page |
| `village_sim/tui_app.py`, `village_sim/cli_app.py` | Terminal interfaces |
| `village_sim/interrupt.py` | Ctrl+C that waits for the end of the tick |
| `kronos_lab/` | Experiments that do not use the village; results in `docs/lab/` |
| `kronos_world/` | The valley of Craft, a separate world; see below |

## A tick

`SimulationEngine.step()` advances the clock and runs these phases in order,
inside one database transaction:

1. **World events**: forest noise, shortages and conflicts, by chance.
2. **Politics**: the oldest villager who is fit to lead becomes elder, every 100
   ticks and whenever there is none.
3. **Agents**: each living villager in turn goes through needs and ageing,
   perception, modelling of others, planning, action, and learning from the result.
4. **Social systems**: norms, language, alliances, relationships.
5. **Cultural upheaval**: conflicts between norms.
6. **Reflection**: every few ticks, beliefs and rules are revised from recent events.

Villagers act one after another, so later ones see what earlier ones did. If
fewer than three are alive, two or three migrants arrive; this is checked every
20 ticks. The village is saved every `persist_interval` ticks, 25 by default,
and on closing. With 0 it is never saved, which suits experiments.

### How a villager decides

With the default `cognitive` controller, a hierarchical planner turns goals into
a list of steps and proposes the next one. A utility engine scores the possible
actions. Its choice replaces the planned step if a learned rule speaks against
that step, if something urgent happens nearby, or if a rule supports a clearly
better option. A planned meal or rest, or any plan during a critical need, only
gives way to the first. Other controllers replace this whole decision.

## Storage

A village is one SQLite file. Events, beliefs and rules are rows; everything
else the engine holds, including networks and random streams, is one checkpoint.
A save writes both in one transaction, so a crash goes back to one consistent
tick. A tick that was cut short is never saved: the engine then refuses to go on,
and `Simulation.reopen` goes back to the last save. While a village is open, a
lock on the empty file `<database>-lock` keeps other programs from opening it.

An attribute added to the engine or its modules is saved without further code,
but it must be picklable: no lambdas, no open files, no threads. What belongs to
the process and not to the village is listed in
`SimulationEngine._outside_checkpoint`. A checkpoint is read only by the code
that wrote it; other code rebuilds the village from the rows. The scenario, the
controller of newcomers and the run statistics are therefore rows too, so that an
experiment goes on under its conditions after a change of the code.

## Web server

Flask answers each request in its own thread and the engine is not thread-safe.
`Village` in `village_sim/web/server.py` therefore owns the simulation, and
every access takes its lock. States are sent to browsers while the lock is held,
so they arrive in order. Each state has a `run_id` that changes when a new
village starts or a failed tick sends it back to its last save, which tells the
page to clear its log and charts.

Requests must name this computer, or a host given with `--allowed-host`, in
their `Host` header, and requests from pages of other sites are refused.

| Request | Effect |
|---------|--------|
| `GET /api/state` | current snapshot |
| `POST /api/tick` | advance one tick, return the snapshot; 500 if the tick failed |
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

## The valley of Craft

`kronos_world/` shares only `village_sim/rng.py` with the village above, and nothing
of its cognition. It is specified in `docs/world/DESIGN.md`.

| Path | Contents |
|------|----------|
| `kronos_world/physics.py` | `Config`, the hidden `Physics` of a valley, the search for the best recipe |
| `kronos_world/valley.py` | `Valley.step`: one tick for everybody, and the only place that adds or removes people |
| `kronos_world/eyes.py` | `Eyes`: read-only views of what a person can see; anything else raises |
| `kronos_world/recipes.py` | Handling recipes, and the instinct that learners are born with |
| `kronos_world/minds.py` | `PersonalMind`, one object per person; `Mind`, one for the village; `Arm`, a mind with settings |
| `kronos_world/rivals.py`, `kronos_world/reference.py` | The simple rivals, and the ends of the scale |
| `kronos_world/run.py` | `Run`: advance, measure, save, resume, fingerprint |
| `kronos_world/checkpoint.py` | A run as bytes; only known classes are loaded |
| `kronos_world/gates.py` | Many runs in parallel, paired comparisons, the requirements G1 to G8 |
| `kronos_lab/craft.py` | Lab experiments on fresh valleys, with every rival added |

A mind gives each free person an action, `Valley.step` carries them out and returns
news and births, and each mind learns from the news of its own person. `Eyes` hold no
reference to the valley, so a mind cannot reach hidden state by accident. An arm that
does what no village could, such as sharing one memory, says so in `breaks_physics`.

The random draws keep the order of the frozen prototype in `docs/world/prototype/`, so
that its recorded results stay valid. Do not reorder them. New minds do not share
these streams: each person gets one of their own.

## Known limits

- About 70% of the actions in a run of 300 ticks are moves.
- Many modules in `village_sim/cognition/` run without affecting any action.
  Being called in a tick is not evidence of an effect; compare runs with and
  without the module.
- Myths and rituals have never appeared in an ordinary run.

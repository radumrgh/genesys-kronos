# Genesys Kronos

A small simulated village for research on multi-agent behaviour. Each villager
has needs, emotions, relationships, beliefs and a planner, and acts once per
tick on a 40 by 40 grid. Everything runs locally in Python; no language model
is involved.

The project is being rebuilt from a large collection of cognitive modules into
a testbed whose claims are measured. The simulation runs and is reproducible.
It has not shown that its cognitive modules make villagers behave better than
simple rules do.

The search for new machine learning in this project is closed and found nothing new: see the [closing report](docs/REPORT.md).

## About the earlier "proto-AGI" scores

Earlier versions of this repository reported scores such as "12.0", "10/10" and
"30% readiness". **They were not measurements.** The numbers in the roadmap were
assigned by hand and added up phase by phase. The readiness percentage counted
how many hand-picked thresholds a run had passed, several of which did not
measure what their names said. Please do not cite any of them.

An audit in December 2026 (of commit `1af2cd9`) found that:

- a controller of a few lines (eat when hungry, rest when tired, otherwise fetch
  food) kept villagers in better condition than the full cognitive stack, mainly
  because the stack leaves them exhausted;
- switching off the culture layer except for emergent norms (myths, alliances,
  language drift, rituals, taboos) left every villager's trajectory identical in
  runs of up to 300 ticks;
- strategy switching, the global workspace, the curriculum and working memory
  never changed an action.

Survival, planning and saving have been repaired since. The comparisons above
have to be made again before anything is concluded from them.

The old documents are in [docs/history](docs/history).

## Install

Python 3.11 or newer.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # optional: smaller, no GPU libraries
pip install -e ".[dev]"
```

## Run

| Command | What it does | Where the village is saved |
|---------|--------------|----------------------------|
| `genesys-kronos-web` or `python server.py` | Map, charts and controls in the browser, at http://127.0.0.1:5000 | `data/web/village.db` |
| `genesys-kronos-tui` or `python tui.py` | Interactive terminal; type `/help` | temporary, deleted on `/quit` |
| `genesys-kronos-cli` or `python cli.py` | Runs and shows a summary in the terminal | `data/village.db` |
| `python main.py` | Runs and logs every action | `data/village.db` |
| `python run_benchmark.py` | Runs scenarios over several seeds and writes a JSON summary | `data/benchmarks/` |

The web server, the CLI and `main.py` **continue the saved village** if there is
one. `--reset` starts a new one. `--ticks` is the number of ticks to run now.
Every command has `--help`. Ctrl+C finishes the current tick and saves; pressed
a second time, it stops at once and the village goes back to its last save.

```bash
genesys-kronos-cli --ticks 200 --reset --seed 11
python main.py --reset --ticks 200 --scenario C --snapshot data/snapshot.json
```

A continued village goes on exactly as if it had never stopped, including its
learned networks and random numbers. If the code has changed since it was saved,
its world, villagers, relationships, beliefs, rules, events, run statistics and
the controller of newcomers are kept, but networks, random numbers, alliances
and other learned state start again, and a warning says so. The village is saved
every 25 ticks and on closing; after a crash it goes on from the last save. It
keeps the scenario it was started with. Only one program at a time can have a
village open.

### Web server

The server answers this computer only, and pages from other sites cannot use
it. It has no login. To let others on your network watch and control the
village, name the address they will use; do not put it on the internet.

```bash
genesys-kronos-web --host 0.0.0.0 --allowed-host 192.168.1.20   # this computer's address
```

All open tabs share one village. The run pauses when the last tab closes.

### Docker

```bash
docker compose run --rm tui
docker compose up web        # http://127.0.0.1:5000, on this computer only
```

## Scenarios

| Key | Name | Starting conditions |
|-----|------|---------------------|
| `baseline` | Baseline | default settings |
| `A` | Stable Village | few disturbances, friendly villagers |
| `B` | False Rumors | many rumours, often false or distorted |
| `C` | Scarcity And Conflict | food shortages, hungry and hostile villagers |
| `D` | Hidden Danger | noises in the forest, unreliable observation |
| `E` | Night Trap | frequent noises in the forest |
| `F` | Unreliable Informant | one villager spreads many false rumours |
| `G` | Stable Resource Pattern | plenty in the field, little in the tavern |

## Use it from Python

```python
from village_sim.sdk import ConfigBuilder, Simulation

config = ConfigBuilder().database("data/demo/village.db").agents(8).seed(7).scenario("C").build()

with Simulation.create(config, reset=True) as sim:
    sim.on_event(lambda sim, kind, event: print(event["tick"], kind, event["summary"]))
    sim.on_agent_death(lambda sim, agent_id, cause: print(agent_id, "died:", cause))
    sim.run(20)
    for agent in sim.agents.list():
        print(agent.name, agent.goal, round(agent.hunger, 2))
```

Two runs with the same settings, seed and code are identical, also in separate
processes.

## Compare controllers or modules

```bash
python -m village_sim.simulation.ablation controllers --workers 2   # is the default better than simple rules?
python -m village_sim.simulation.ablation culture --workers 2       # does the culture layer change anything?
```

Each condition runs on the same seeds, so every seed gives a paired difference.
`wellbeing` averages energy, satiety, restedness and health over every founder
and tick, with the dead as 0. `kronos_lab/` holds separate experiments, each with
claims fixed before its full run; most of the ideas were refuted.
`python -m kronos_lab list` names them.

## The valley of Craft

`kronos_world/` is a second, harder world, built to ask one question: can a society
of learners come to hold principles, or only recipes? No learner tried so far was
shown to hold principles. Fifty people cook a root that
is worthless raw, and nobody can see why a pot turned out well. It measures what
people know, not whether knowing keeps them alive: food is too plentiful for that.

```bash
python -m kronos_world list                                           # the simple rivals a new mind must beat
python -m kronos_world compare imitator --seeds 100-107 --workers 2   # paired by seed, against the best legal one
```

[docs/world/README.md](docs/world/README.md) says how to write a mind for it, and
[docs/world/DESIGN.md](docs/world/DESIGN.md) what was measured and what is not proven.

## Tests

```bash
python -m pytest tests -q -m "not slow"   # what CI runs on every change
python -m pytest tests -q                 # everything, several minutes longer
```

Tests run in a temporary folder and do not touch `data/`.

## More

- [ARCHITECTURE.md](ARCHITECTURE.md): how a tick works, where things are, known limits
- [AGENTS.md](AGENTS.md): reference for the villagers' state and API, for people and coding agents
- [CONTRIBUTING.md](CONTRIBUTING.md): how to propose a change

Licensed under the [MIT License](LICENSE). Libraries and fonts bundled with the
web page have [their own licences](village_sim/web/static/vendor/LICENSES.txt).

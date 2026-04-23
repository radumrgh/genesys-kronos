# Genesys World

Genesys World is a multi-agent simulation sandbox focused on emergent behavior from hand-built cognitive systems. The project combines utility-based survival, HTN planning, social reasoning, cultural memory, and lightweight machine learning without relying on LLMs.

## What It Does

- Agents manage hunger, fatigue, fear, curiosity, and social needs through a utility engine.
- A hierarchical planner decomposes goals such as `get_food`, `rest`, `socialize`, `experiment`, and `compound_form_family`.
- Belief revision and rule induction let agents learn from signals, rumors, and repeated outcomes.
- Theory of mind, reputation, and trust shape cooperation and information flow.
- Manuscripts and artifacts allow cultural knowledge to outlive individual agents.
- Specialized roles (Artisan, Scholar, Elder) influence economic and social output.
- Industrialization v10: Archive infrastructure, specialized tool crafting, and productivity bonuses.
- Technocracy v10: Public works (house building), formalized science via manuscript sharing, and recipe-based crafting.
- Meta-learning uses `scikit-learn` to adjust behavior from outcomes over time.
- Population collapse recovery introduces migrants when the village drops below a viable threshold.

## Repository Layout

```text
village_sim/
|-- agents/        # agent state, roles, factory, relationships
|-- cognition/     # planner, utility, belief revision, strategy, curiosity, ML
|-- memory/        # SQLite-backed persistence and event history
|-- simulation/    # engine, pipeline phases, actions, benchmarking, snapshots
`-- world/         # world model, procedural generation, locations, grid

tests/             # unit and integration-style tests
web_ui/            # browser prototype that expects an external API bridge
godot_ui/          # Godot prototype UI
```

## Quick Start

```bash
# Install the package in editable mode
pip install -e .

# Run the standard test suite
python -m pytest tests -q

# Run the official terminal dashboard
genesys-world-cli --ticks 200

# Or use the local wrapper directly
python cli.py --ticks 200

# Run a single simulation
python main.py --reset --ticks 200

# Run a simulation and write a snapshot for UI consumers
python main.py --reset --ticks 200 --snapshot data/snapshot.json

# Run the Web UI server (API bridge)
python server.py

# Run the benchmark harness
python run_benchmark.py --ticks 200
```

## Supported Entry Points

- `genesys-world-cli` is the official terminal dashboard, backed by `village_sim/cli_app.py`.
- `main.py` is the primary way to run the simulation or emit a snapshot.
- `run_benchmark.py` runs reproducible multi-scenario benchmark batches.
- `cli.py` remains as a thin compatibility wrapper for local script-style usage.
- `web_ui/` and `godot_ui/` are prototypes, not packaged production interfaces.

## Current Status

- Standard `pytest` suite is green: `50 passed`.
- The terminal dashboard is now an explicit supported surface via `genesys-world-cli` and `cli.py`.
- Procedural worlds guarantee the core points of interest: `well`, `tavern`, `field`, `forest`, `quarry`, and `meadow`.
- Reproduction pressure is population-aware, but survival needs take precedence over family formation.
- Immigration recovery prevents total collapse when the village falls below three living agents.

## Testing Notes

```bash
# Standard suite used for day-to-day validation
python -m pytest tests -q

# Optional integration-style checks
python -m pytest tests/integration_tests.py -q
```

The standard suite currently includes planner, utility, economy, language, experiment, survival, and rule-related coverage.
`tests/test_survival.py` is kept as official regression coverage for long-run population stability and immigration recovery.

## Known Limitations

- Long runs are still expensive because the hottest path spends substantial time in cognition, event recording, and memory queries.
- Benchmark outcomes remain scenario- and seed-sensitive, especially once the population grows.
- The UI prototypes need extra glue and are not treated as the primary interface.

## License

MIT

Genesys World is a sandbox for studying how far explicit systems can go before they start to feel alive.

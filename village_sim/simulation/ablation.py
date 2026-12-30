"""Paired experiments: does a component change anything, and does it help?

An experiment is a set of named conditions. A condition is a function that is
applied to a freshly built engine. Every condition runs on the same seeds, so
each seed gives one paired difference from the reference condition.

    python -m village_sim.simulation.ablation controllers --seeds 7,11,13,17,19
    python -m village_sim.simulation.ablation culture --output culture.json

How to read the results:

* First divergence is the first tick at which the state hash (actions, positions,
  vitals, inventories, trust) differs from the reference. No divergence within N
  ticks is a statement about N ticks only: some components need hundreds of ticks
  before they act.
* Divergence does not prove a meaningful effect. Many components share one random
  stream, so removing one can reshuffle everybody's luck. The ``placebo``
  condition does only that; an effect should be larger than the placebo's.
* The confidence interval is a percentile bootstrap over seeds. With about five
  seeds it is too narrow, so treat it as a screen and add seeds before a claim.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import pickle
import tempfile
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from statistics import mean, stdev
from typing import TYPE_CHECKING, Any

import numpy as np

from village_sim.config import SimulationConfig
from village_sim.rng import stable_seed
from village_sim.simulation.baselines import CONTROLLERS
from village_sim.simulation.engine import SimulationEngine
from village_sim.simulation.fingerprint import state_fingerprint
from village_sim.simulation.isolation import reset_process_state
from village_sim.simulation.scenarios import apply_scenario_config

if TYPE_CHECKING:
    from village_sim.agents.models import AgentState

Condition = Callable[[SimulationEngine], None]

HEADLINE_METRICS = (
    "wellbeing",
    "wellbeing_parts.energy",
    "wellbeing_parts.satiety",
    "survival_rate",
    "births",
)
DIVERGENCE_TICKS = 400  # theory of mind first acted after tick 250 in an audit


# --- Ready-made conditions -------------------------------------------------


def unchanged(engine: SimulationEngine) -> None:
    """The default cognitive agent."""


def use_controller(name: str, engine: SimulationEngine) -> None:
    engine.set_controller(name)


def placebo(engine: SimulationEngine) -> None:
    """Change nothing but luck: restart the shared random stream elsewhere.

    Skipping one number is not enough, because rejection sampling can bring the
    two streams back in step after a few ticks.
    """
    engine.rng.seed(stable_seed(engine.config.seed, "placebo"))


def _disable(target: Any, **results: Any) -> None:
    """Replace methods of ``target`` by constants. A misspelt name is an error."""
    for method, result in results.items():
        if not callable(getattr(target, method)):
            raise TypeError(f"{type(target).__name__}.{method} is not a method")
        setattr(target, method, lambda *a, _result=result, **k: deepcopy(_result))


def _disable_grammar(agent: AgentState) -> None:
    if agent.emergent_grammar is not None:
        _disable(agent.emergent_grammar, discover_patterns=[])


def culture_off_except_emergent_norms(engine: SimulationEngine) -> None:
    _disable(
        engine.norms_engine,
        update_norms=None,
        observe_violation=None,
        get_norm_compliance_bonus=0.0,
    )
    _disable(engine.myth_engine, evolve_myths=[])
    _disable(engine.dream_engine, process_dreams=None, process_collective_unconscious=[])
    _disable(engine.coalition_negotiator, propose_alliance=None)
    _disable(engine.language_drift, record_utterance=None)
    _disable(engine.ritual_transmission, synchronize_ritual=0.0)
    _disable(engine.cultural_revolution, detect_norm_conflict=None)
    _disable(engine.concept_formation_engine, ingest_beliefs=[])
    engine.for_every_agent(_disable_grammar)


def culture_off(engine: SimulationEngine) -> None:
    """No norms, taboos, myths, dreams, alliances, rituals, drift, concepts or grammar."""
    culture_off_except_emergent_norms(engine)
    _disable(engine.emergent_norms_engine, observe_interaction=None)


def _freeze_theory_of_mind(agent: AgentState) -> None:
    manager = getattr(agent, "tom_manager", None)  # agents born later have none
    if manager is None:
        return
    get_or_create = manager.get_or_create

    def frozen(*args: Any, **kwargs: Any) -> Any:
        predictor = get_or_create(*args, **kwargs)
        predictor.train_step = lambda: None
        return predictor

    manager.get_or_create = frozen


def neural_training_off(engine: SimulationEngine) -> None:
    """Networks keep their initial weights but are still consulted."""
    if engine.world.voxel_world is not None:
        raise ValueError("neural_training_off does not cover the voxel networks")
    for manager in (
        engine.forward_model_manager,
        engine.mbrl_manager,
        engine.deep_meta_manager,
        engine.neural_causal_manager,
    ):
        _disable(manager, train_all={})
    engine.for_every_agent(_freeze_theory_of_mind)


CONDITIONS: dict[str, Condition] = {
    "cognitive": unchanged,
    **{name: partial(use_controller, name) for name in CONTROLLERS},
    "placebo": placebo,
    "culture_off": culture_off,
    "culture_off_except_emergent_norms": culture_off_except_emergent_norms,
    "neural_training_off": neural_training_off,
}

# name -> (conditions, default number of ticks); the first one is the reference
EXPERIMENTS: dict[str, tuple[tuple[str, ...], int]] = {
    "controllers": (("cognitive", *CONTROLLERS), 200),
    "culture": (
        ("cognitive", "culture_off", "culture_off_except_emergent_norms", "placebo"),
        DIVERGENCE_TICKS,
    ),
    "neural": (("cognitive", "neural_training_off", "placebo"), DIVERGENCE_TICKS),
}


# --- Running ---------------------------------------------------------------


def _flatten(metrics: Mapping[str, Any], prefix: str = "") -> dict[str, float]:
    flat: dict[str, float] = {}
    for key, value in metrics.items():
        if isinstance(value, dict):
            flat.update(_flatten(value, f"{prefix}{key}."))
        elif isinstance(value, (int, float)):
            flat[prefix + key] = float(value)
    return flat


def run_condition(
    condition: Condition, config: SimulationConfig, ticks: int
) -> dict[str, Any]:
    """Run one condition on one seed in a throwaway directory."""
    started = time.perf_counter()
    reset_process_state()
    with tempfile.TemporaryDirectory() as folder:
        engine = SimulationEngine(
            replace(
                config,
                database_path=Path(folder) / "village.db",
                enable_parallel_tasks=False,
            ),
            reset=True,
        )
        try:
            # Weights saved to disk are never read back during a run.
            _disable(engine.checkpoint_manager, save=None)
            condition(engine)
            hashes = []
            for _ in range(ticks):
                engine.step()
                hashes.append(state_fingerprint(engine))
            metrics = _flatten(asdict(engine.metrics_summary()))
        finally:
            engine.close()
    return {
        "seed": config.seed,
        "metrics": metrics,
        "hashes": hashes,
        "seconds": round(time.perf_counter() - started, 1),
    }


def _run_job(
    job: tuple[str, Condition, SimulationConfig, int],
) -> tuple[str, dict[str, Any]]:
    name, condition, config, ticks = job
    try:
        return name, run_condition(condition, config, ticks)
    except Exception as error:
        raise RuntimeError(
            f"condition {name!r} failed on seed {config.seed}: {error!r}"
        ) from error


def _single_thread() -> None:
    import torch

    torch.set_num_threads(1)


def run_ablation(
    conditions: Mapping[str, Condition],
    *,
    reference: str,
    seeds: list[int],
    ticks: int,
    config: SimulationConfig | None = None,
    workers: int = 1,
) -> dict[str, Any]:
    """Run every condition on every seed and compare it with ``reference``.

    Every run gets a new process, so no run can inherit state from another. The
    conditions must then be picklable: functions defined at the top level of a
    module, or ``functools.partial`` of one. ``workers=0`` runs everything in this
    process instead. It accepts any function, but only resets the shared state
    listed in ``isolation.py``.
    """
    if reference not in conditions:
        raise ValueError(f"reference {reference!r} is not one of {list(conditions)}")
    if len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError("seeds must be distinct and not empty")
    if ticks < 1:
        raise ValueError("ticks must be at least 1")
    config = config or SimulationConfig()
    jobs = [
        (name, condition, replace(config, seed=seed), ticks)
        for seed in seeds
        for name, condition in conditions.items()
    ]
    if workers > 0:
        try:
            pickle.dumps(jobs)
        except Exception as error:
            raise ValueError(
                "conditions must be top-level functions unless workers=0"
            ) from error
        with ProcessPoolExecutor(
            workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_single_thread,
            max_tasks_per_child=1,
        ) as pool:
            finished = list(pool.map(_run_job, jobs))
    else:
        finished = [_run_job(job) for job in jobs]

    runs: dict[str, list[dict[str, Any]]] = {name: [] for name in conditions}
    for name, run in finished:
        runs[name].append(run)
    return {
        "reference": reference,
        "ticks": ticks,
        "seeds": list(seeds),
        "scenario": config.scenario_name,
        "starting_agents": config.starting_agents,
        "conditions": {
            name: _compare(condition_runs, runs[reference], name == reference)
            for name, condition_runs in runs.items()
        },
    }


# --- Statistics ------------------------------------------------------------


def first_divergence(hashes: list[str], reference: list[str]) -> int | None:
    """First tick (from 1) with a different state, or None within this horizon."""
    pairs = zip(hashes, reference, strict=True)
    return next((tick for tick, (a, b) in enumerate(pairs, 1) if a != b), None)


def bootstrap_ci(
    differences: list[float], level: float = 0.95, resamples: int = 10_000
) -> tuple[float, float] | None:
    """Percentile bootstrap interval of the mean; None for fewer than two seeds."""
    if len(differences) < 2:
        return None
    values = np.asarray(differences)
    rng = np.random.default_rng(0)
    means = values[rng.integers(0, len(values), (resamples, len(values)))].mean(axis=1)
    tail = (1.0 - level) / 2.0
    low, high = np.quantile(means, [tail, 1.0 - tail])
    return float(low), float(high)


def _compare(
    runs: list[dict[str, Any]], reference: list[dict[str, Any]], is_reference: bool
) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    for key in runs[0]["metrics"]:
        values = [run["metrics"][key] for run in runs]
        metrics[key] = {
            "mean": mean(values),
            "sd": stdev(values) if len(values) > 1 else None,
            "values": values,
        }
        if not is_reference:
            differences = [
                value - other["metrics"][key]
                for value, other in zip(values, reference, strict=True)
            ]
            metrics[key]["difference"] = {
                "mean": mean(differences),
                "ci95": bootstrap_ci(differences),
                "values": differences,
            }
    result: dict[str, Any] = {
        "metrics": metrics,
        "seconds": [run["seconds"] for run in runs],
    }
    if not is_reference:
        by_seed = {
            run["seed"]: first_divergence(run["hashes"], other["hashes"])
            for run, other in zip(runs, reference, strict=True)
        }
        seen = [tick for tick in by_seed.values() if tick is not None]
        result["first_divergence"] = min(seen, default=None)
        result["first_divergence_by_seed"] = by_seed
    return result


# --- Report ----------------------------------------------------------------


def format_report(
    result: Mapping[str, Any], metrics: tuple[str, ...] = HEADLINE_METRICS
) -> str:
    """Markdown tables: one for divergence, then one per metric."""
    ticks, seeds = result["ticks"], result["seeds"]
    lines = [
        f"scenario {result['scenario']}, {result['starting_agents']} agents, "
        f"{ticks} ticks, seeds {', '.join(map(str, seeds))}, "
        f"reference: {result['reference']}",
        "",
        "| condition | first divergence from the reference | by seed |",
        "|---|---|---|",
    ]
    for name, data in result["conditions"].items():
        if "first_divergence" not in data:
            continue
        tick = data["first_divergence"]
        text = f"none within {ticks} ticks" if tick is None else f"tick {tick}"
        by_seed = ", ".join(
            f"{seed}: {'none' if t is None else t}"
            for seed, t in data["first_divergence_by_seed"].items()
        )
        lines.append(f"| {name} | {text} | {by_seed} |")
    for metric in metrics:
        lines += [
            "",
            f"| {metric} | mean | sd | difference | 95% CI |",
            "|---|---|---|---|---|",
        ]
        for name, data in result["conditions"].items():
            row = data["metrics"][metric]
            sd = "n/a" if row["sd"] is None else f"{row['sd']:.3f}"
            difference, interval = "reference", ""
            if "difference" in row:
                difference = f"{row['difference']['mean']:+.3f}"
                ci = row["difference"]["ci95"]
                interval = "n/a" if ci is None else f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"
            lines.append(
                f"| {name} | {row['mean']:.3f} | {sd} | {difference} | {interval} |"
            )
    if len(seeds) < 10:
        lines += ["", f"Only {len(seeds)} seeds: the intervals are too narrow."]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m village_sim.simulation.ablation",
        description="Compare conditions on the same seeds.",
    )
    parser.add_argument("experiment", nargs="?", choices=EXPERIMENTS)
    parser.add_argument(
        "--conditions",
        help=f"comma-separated, instead of an experiment: {', '.join(CONDITIONS)}",
    )
    parser.add_argument("--reference", help="default: the first condition")
    parser.add_argument("--seeds", default="7,11,13,17,19")
    parser.add_argument(
        "--ticks", type=int, help=f"default: 200 for controllers, else {DIVERGENCE_TICKS}"
    )
    parser.add_argument("--scenario", default="baseline")
    parser.add_argument("--agents", type=int, default=SimulationConfig.starting_agents)
    parser.add_argument("--workers", type=int, default=1, help="parallel processes; 0: none")
    parser.add_argument("--output", type=Path, help="write the full result as JSON")
    args = parser.parse_args(argv)

    if bool(args.experiment) == bool(args.conditions):
        parser.error("give either an experiment or --conditions")
    if args.experiment:
        names, ticks = EXPERIMENTS[args.experiment]
    else:
        names, ticks = tuple(args.conditions.split(",")), DIVERGENCE_TICKS
    unknown = set(names) - set(CONDITIONS)
    if unknown:
        parser.error(f"unknown conditions: {', '.join(sorted(unknown))}")

    if args.workers == 0:
        _single_thread()
    result = run_ablation(
        {name: CONDITIONS[name] for name in names},
        reference=args.reference or names[0],
        seeds=[int(seed) for seed in args.seeds.split(",")],
        ticks=args.ticks or ticks,
        config=apply_scenario_config(
            SimulationConfig(starting_agents=args.agents), args.scenario
        ),
        workers=args.workers,
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(format_report(result))


if __name__ == "__main__":
    main()

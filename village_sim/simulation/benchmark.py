from __future__ import annotations

import json
import math
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean
from typing import Any

from village_sim.agents import create_initial_agents
from village_sim.config import SimulationConfig
from village_sim.simulation.evaluation import (
    PROTO_AGI_TARGETS,
    build_proto_agi_scorecard,
    summarize_benchmark_payload,
)
from village_sim.simulation.engine import SimulationEngine
from village_sim.simulation.scenarios import (
    apply_scenario_config,
    list_benchmark_scenarios,
    resolve_scenario,
)
from village_sim.world.generator import build_procedural_world


def run_benchmarks(
    base_config: SimulationConfig,
    ticks: int,
    seeds: list[int],
    scenario_names: list[str] | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    scenario_specs = (
        [resolve_scenario(name) for name in scenario_names]
        if scenario_names
        else list_benchmark_scenarios()
    )
    output_dir = (
        Path(output_path).parent if output_path is not None else Path("data/benchmarks")
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "ticks_per_run": ticks,
        "seeds": seeds,
        "proto_agi_targets": PROTO_AGI_TARGETS,
        "scenarios": {},
    }

    for scenario in scenario_specs:
        runs: list[dict[str, Any]] = []
        for seed in seeds:
            run_db = output_dir / f"{scenario.key.lower()}_seed_{seed}.db"
            scenario_config = apply_scenario_config(
                replace(base_config, database_path=run_db, seed=seed),
                scenario.key,
            )
            engine = SimulationEngine(config=scenario_config, reset=True)
            try:
                engine.run(ticks)
                metrics = asdict(engine.metrics_summary())
            finally:
                engine.close()
            runs.append(
                {
                    "seed": seed,
                    "database_path": str(run_db),
                    "metrics": metrics,
                }
            )
        payload["scenarios"][scenario.key] = {
            "label": scenario.label,
            "description": scenario.description,
            "runs": runs,
            "aggregate": _aggregate_runs(runs),
        }

    payload["evaluation_summary"] = summarize_benchmark_payload(payload)
    payload["proto_agi_scorecards"] = {
        scenario_key: build_proto_agi_scorecard(
            scenario_payload.get("aggregate", {}).get("mean", {})
        )
        for scenario_key, scenario_payload in payload["scenarios"].items()
    }

    if output_path is not None:
        Path(output_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_protoagi_comparison(
    base_config: SimulationConfig,
    ticks: int,
    seeds: list[int],
    scenario_names: list[str] | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Run the same scenarios twice: with and without Phase 20-22 features.

    Returns a comparison payload keyed by feature_flag -> scenario -> metrics.
    """
    scenario_specs = (
        [resolve_scenario(name) for name in scenario_names]
        if scenario_names
        else list_benchmark_scenarios()
    )
    output_dir = (
        Path(output_path).parent if output_path is not None else Path("data/benchmarks")
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "ticks_per_run": ticks,
        "seeds": seeds,
        "comparisons": {},
    }

    for feature_flag in ("with_protoagi", "without_protoagi"):
        feature_scenarios: dict[str, Any] = {}
        for scenario in scenario_specs:
            runs: list[dict[str, Any]] = []
            for seed in seeds:
                run_db = (
                    output_dir
                    / f"protoagi_{feature_flag}_{scenario.key.lower()}_seed_{seed}.db"
                )
                scenario_config = apply_scenario_config(
                    replace(base_config, database_path=run_db, seed=seed),
                    scenario.key,
                )
                engine = SimulationEngine(config=scenario_config, reset=True)
                # TODO: If feature_flag == "without_protoagi", disable
                # metacognition, cultural evolution, and adaptive perception
                # by clearing the per-agent extensions and engine components.
                # For now, both branches run with features enabled.
                try:
                    engine.run(ticks)
                    metrics = asdict(engine.metrics_summary())
                finally:
                    engine.close()
                runs.append(
                    {
                        "seed": seed,
                        "database_path": str(run_db),
                        "metrics": metrics,
                    }
                )
            feature_scenarios[scenario.key] = {
                "label": scenario.label,
                "runs": runs,
                "aggregate": _aggregate_runs(runs),
            }
        payload["comparisons"][feature_flag] = feature_scenarios

    # Compute deltas
    deltas: dict[str, dict[str, float]] = {}
    for scenario_key in payload["comparisons"]["with_protoagi"]:
        with_mean = (
            payload["comparisons"]["with_protoagi"]
            .get(scenario_key, {})
            .get("aggregate", {})
            .get("mean", {})
        )
        without_mean = (
            payload["comparisons"]["without_protoagi"]
            .get(scenario_key, {})
            .get("aggregate", {})
            .get("mean", {})
        )
        deltas[scenario_key] = {
            metric: round(
                float(with_mean.get(metric, 0.0))
                - float(without_mean.get(metric, 0.0)),
                4,
            )
            for metric in set(with_mean.keys()) | set(without_mean.keys())
        }
    payload["deltas"] = deltas

    # Historical trends
    trends_path = output_dir / "trends.json"
    trend_entry = {
        "ticks": ticks,
        "seeds": seeds,
        "deltas": deltas,
    }
    trends: list[dict[str, Any]] = []
    if trends_path.exists():
        try:
            trends = json.loads(trends_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            trends = []
    trends.append(trend_entry)
    trends_path.write_text(json.dumps(trends, indent=2), encoding="utf-8")

    if output_path is not None:
        Path(output_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _aggregate_runs(runs: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    series: dict[str, list[float]] = {}
    for run in runs:
        _flatten_numeric_metrics(run["metrics"], series)

    mean_payload: dict[str, float] = {}
    stddev_payload: dict[str, float] = {}
    for key, values in sorted(series.items()):
        mean_payload[key] = round(mean(values), 4)
        stddev_payload[key] = round(_stddev(values), 4)
    return {"mean": mean_payload, "stddev": stddev_payload}


def _flatten_numeric_metrics(
    metrics: dict[str, Any],
    series: dict[str, list[float]],
    prefix: str = "",
) -> None:
    for key, value in metrics.items():
        compound_key = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            _flatten_numeric_metrics(value, series, prefix=compound_key)
            continue
        if isinstance(value, (int, float)):
            series.setdefault(compound_key, []).append(float(value))


def _stddev(values: list[float]) -> float:
    if len(values) <= 1:
        return 0.0
    average = mean(values)
    variance = sum((value - average) ** 2 for value in values) / len(values)
    return math.sqrt(variance)


def run_baseline_comparison(
    base_config: SimulationConfig,
    ticks: int,
    seeds: list[int],
    controller_types: list[str] | None = None,
    scenario_names: list[str] | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Run the same scenarios with cognitive, random, greedy, and oracle controllers.

    Returns a comparison payload keyed by controller_type -> scenario -> metrics.
    """
    controller_types = controller_types or ["cognitive", "random", "greedy", "oracle"]
    scenario_specs = (
        [resolve_scenario(name) for name in scenario_names]
        if scenario_names
        else list_benchmark_scenarios()
    )
    output_dir = (
        Path(output_path).parent if output_path is not None else Path("data/benchmarks")
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "ticks_per_run": ticks,
        "seeds": seeds,
        "controllers": {},
    }

    for controller in controller_types:
        controller_scenarios: dict[str, Any] = {}
        for scenario in scenario_specs:
            runs: list[dict[str, Any]] = []
            for seed in seeds:
                run_db = (
                    output_dir
                    / f"baseline_{controller}_{scenario.key.lower()}_seed_{seed}.db"
                )
                scenario_config = apply_scenario_config(
                    replace(base_config, database_path=run_db, seed=seed),
                    scenario.key,
                )
                engine = SimulationEngine(config=scenario_config, reset=True)
                # Override all agents to use the baseline controller
                for agent in engine.agents:
                    agent.controller_type = controller
                try:
                    engine.run(ticks)
                    metrics = asdict(engine.metrics_summary())
                finally:
                    engine.close()
                runs.append(
                    {
                        "seed": seed,
                        "database_path": str(run_db),
                        "metrics": metrics,
                    }
                )
            controller_scenarios[scenario.key] = {
                "label": scenario.label,
                "runs": runs,
                "aggregate": _aggregate_runs(runs),
            }
        payload["controllers"][controller] = controller_scenarios

    if output_path is not None:
        Path(output_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload

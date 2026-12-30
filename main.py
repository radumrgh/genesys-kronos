from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path

from village_sim.config import SimulationConfig
from village_sim.interrupt import StopAfterTick
from village_sim.memory import VillageInUse
from village_sim.simulation import SimulationEngine, run_benchmarks, write_snapshot
from village_sim.simulation.scenarios import (
    ScenarioResolutionError,
    apply_scenario_config,
    scenario_to_run,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Persistent village simulation sandbox")
    parser.add_argument("--ticks", type=int, default=48, help="Number of ticks to simulate")
    parser.add_argument("--db", type=Path, default=Path("data/village.db"), help="SQLite database path")
    parser.add_argument("--reset", action="store_true", help="Reset persisted state before running")
    parser.add_argument("--seed", type=int, default=7, help="Random seed")
    parser.add_argument("--agents", type=int, default=8, help="Number of starting agents")
    parser.add_argument("--snapshot", type=Path, default=None, help="Optional JSON snapshot path for UI consumers")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-tick console output")
    parser.add_argument("--scenario", type=str, default=None, help="Scenario of a new village: baseline or A to G. A saved village keeps its own")
    parser.add_argument("--benchmark", action="store_true", help="Run reproducible benchmark suite instead of a single simulation")
    parser.add_argument("--benchmark-seeds", type=str, default="7,11,13,17,19", help="Comma-separated seeds for benchmark mode")
    parser.add_argument("--benchmark-output", type=Path, default=Path("data/benchmarks/summary.json"), help="JSON output path for benchmark mode")
    parser.add_argument("--disable-reflection", action="store_true", help="Disable reflection during the run")
    parser.add_argument("--disable-rumors", action="store_true", help="Disable rumor propagation")
    parser.add_argument("--disable-rules", action="store_true", help="Disable rule-based utility modifiers")
    parser.add_argument("--disable-roles", action="store_true", help="Disable role asymmetry effects")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.CRITICAL if args.quiet else logging.INFO, format="%(message)s")

    base_config = replace(
        SimulationConfig(),
        database_path=args.db,
        seed=args.seed,
        starting_agents=args.agents,
        enable_reflection=not args.disable_reflection,
        enable_rumor_propagation=not args.disable_rumors,
        enable_rule_usage=not args.disable_rules,
        enable_role_asymmetry=not args.disable_roles,
    )

    if args.benchmark:
        seeds = [int(item.strip()) for item in args.benchmark_seeds.split(",") if item.strip()]
        scenario_names = None
        if args.scenario is not None and args.scenario.lower() != "baseline":
            scenario_names = [args.scenario]
        results = run_benchmarks(
            base_config=base_config,
            ticks=args.ticks,
            seeds=seeds,
            scenario_names=scenario_names,
            output_path=args.benchmark_output,
        )
        for scenario_key, payload in results["scenarios"].items():
            mean_metrics = payload["aggregate"]["mean"]
            checks = results.get("behaviour_checks", {}).get(scenario_key, {})
            logging.info(
                (
                    "%s | stability=%.3f survival=%.3f rule_rate=%.3f "
                    "curiosity_precision=%.3f churn=%.3f wellbeing=%.3f behaviour_checks=%s/%s"
                ),
                scenario_key,
                mean_metrics.get("stability_score", 0.0),
                mean_metrics.get("survival_rate", 0.0),
                mean_metrics.get("rule_influence_rate", 0.0),
                mean_metrics.get("curiosity_precision", 0.0),
                mean_metrics.get("goal_churn_rate", 0.0),
                mean_metrics.get("wellbeing", 0.0),
                checks.get("passed", 0),
                checks.get("total", 0),
            )
        return

    try:
        scenario = scenario_to_run(args.db, args.scenario, args.reset)
    except ScenarioResolutionError as error:
        sys.exit(f"main.py: {error}")
    config = apply_scenario_config(base_config, scenario)
    try:
        engine = SimulationEngine(config=config, reset=args.reset)
    except VillageInUse as error:
        sys.exit(f"main.py: {error}")
    try:
        with StopAfterTick() as stop:
            for _ in range(args.ticks):
                if stop.requested:
                    logging.info("system      -> stopped after tick %d", engine.world.tick)
                    break
                engine.run(1)
        if args.snapshot is not None:
            write_snapshot(engine, args.snapshot)
    finally:
        engine.close()


if __name__ == "__main__":
    main()

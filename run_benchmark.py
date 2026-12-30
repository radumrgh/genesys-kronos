from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from village_sim.config import SimulationConfig
from village_sim.simulation import run_benchmarks


DEFAULT_SCENARIOS = ("C", "E", "F", "G")
DEFAULT_SEEDS = (7, 11, 13, 17, 19)
DEFAULT_TICKS = 200


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run every benchmark scenario over several seeds."
    )
    parser.add_argument(
        "--ticks",
        type=int,
        default=DEFAULT_TICKS,
        help="Ticks per benchmark run.",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default=",".join(str(seed) for seed in DEFAULT_SEEDS),
        help="Comma-separated list of seeds.",
    )
    parser.add_argument(
        "--scenarios",
        type=str,
        default=",".join(DEFAULT_SCENARIOS),
        help="Comma-separated scenario keys or aliases.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/benchmarks/summary.json"),
        help="Where to write the benchmark JSON summary.",
    )
    parser.add_argument(
        "--agents",
        type=int,
        default=10,
        help="Starting population for each run.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=40,
        help="World width.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=40,
        help="World height.",
    )
    return parser.parse_args()


def _parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def run_benchmark(
    ticks: int = DEFAULT_TICKS,
    seeds: list[int] | None = None,
    scenarios: list[str] | None = None,
    output_path: Path = Path("data/benchmarks/summary.json"),
    agents: int = 10,
    width: int = 40,
    height: int = 40,
) -> dict:
    seed_values = seeds or list(DEFAULT_SEEDS)
    scenario_values = scenarios or list(DEFAULT_SCENARIOS)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    base_config = replace(
        SimulationConfig(),
        database_path=output_path.parent / "benchmark_base.db",
        seed=seed_values[0],
        starting_agents=agents,
        width=width,
        height=height,
    )
    return run_benchmarks(
        base_config=base_config,
        ticks=ticks,
        seeds=seed_values,
        scenario_names=scenario_values,
        output_path=output_path,
    )


def _print_summary(results: dict) -> None:
    print("--- Benchmark Summary ---")
    print(f"Ticks per run: {results['ticks_per_run']}")
    print(f"Seeds: {', '.join(str(seed) for seed in results['seeds'])}")
    for scenario_key, payload in results["scenarios"].items():
        mean_metrics = payload["aggregate"]["mean"]
        checks = results["behaviour_checks"].get(scenario_key, {})
        print(
            (
                f"{scenario_key} ({payload['label']}) | "
                f"survival={mean_metrics.get('survival_rate', 0.0):.3f} "
                f"rule_rate={mean_metrics.get('rule_influence_rate', 0.0):.3f} "
                f"curiosity_precision={mean_metrics.get('curiosity_precision', 0.0):.3f} "
                f"churn={mean_metrics.get('goal_churn_rate', 0.0):.3f} "
                f"wellbeing={mean_metrics.get('wellbeing', 0.0):.3f} "
                f"behaviour_checks={checks.get('passed', 0)}/{checks.get('total', 0)}"
            )
        )
    print(f"JSON summary written to {results.get('output_path', 'configured output path')}")


def main() -> None:
    args = parse_args()
    results = run_benchmark(
        ticks=args.ticks,
        seeds=[int(item) for item in _parse_csv(args.seeds)],
        scenarios=_parse_csv(args.scenarios),
        output_path=args.output,
        agents=args.agents,
        width=args.width,
        height=args.height,
    )
    results["output_path"] = str(args.output)
    _print_summary(results)


if __name__ == "__main__":
    main()

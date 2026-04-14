from __future__ import annotations

from typing import Any

__all__ = [
    "SimulationEngine",
    "build_snapshot",
    "compare_benchmark_payloads",
    "compute_metrics",
    "run_benchmarks",
    "summarize_benchmark_payload",
    "write_snapshot",
]


def __getattr__(name: str) -> Any:
    if name == "SimulationEngine":
        from village_sim.simulation.engine import SimulationEngine

        return SimulationEngine
    if name == "build_snapshot":
        from village_sim.simulation.snapshot import build_snapshot

        return build_snapshot
    if name == "compare_benchmark_payloads":
        from village_sim.simulation.evaluation import compare_benchmark_payloads

        return compare_benchmark_payloads
    if name == "compute_metrics":
        from village_sim.simulation.metrics import compute_metrics

        return compute_metrics
    if name == "run_benchmarks":
        from village_sim.simulation.benchmark import run_benchmarks

        return run_benchmarks
    if name == "summarize_benchmark_payload":
        from village_sim.simulation.evaluation import summarize_benchmark_payload

        return summarize_benchmark_payload
    if name == "write_snapshot":
        from village_sim.simulation.snapshot import write_snapshot

        return write_snapshot
    raise AttributeError(f"module 'village_sim.simulation' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)

from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import count
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from village_sim.config import SimulationConfig
from village_sim.interrupt import StopAfterTick
from village_sim.memory import VillageInUse
from village_sim.sdk import ConfigBuilder, Simulation
from village_sim.simulation.scenarios import scenario_to_run


console = Console(force_terminal=True)


def print_dashboard(sim: Simulation, tick: int) -> None:
    """Render the current simulation summary to the terminal."""
    alive = [h for h in sim.agents.list(alive_only=True)]
    dead_count = sim.agents.count(alive_only=False) - len(alive)

    console.clear()
    console.print(
        Panel(
            f"[bold purple]GENESYS KRONOS[/bold purple]\n"
            f"[dim]Tick: {tick:,}[/dim] | "
            f"[green]Alive: {len(alive)}[/green] | "
            f"[red]Dead: {dead_count}[/red]",
            border_style="purple",
        )
    )

    stats = Table(title="Stats", show_header=False, box=None)
    stats.add_column("Key", style="cyan")
    stats.add_column("Value", style="white")

    if alive:
        avg_age = sum(agent.age for agent in alive) / len(alive)
        max_age = max(agent.age for agent in alive)
        avg_health = sum(agent.health for agent in alive) / len(alive)

        stats.add_row("Avg Age", f"{avg_age:.0f}")
        stats.add_row("Max Age", str(max_age))
        stats.add_row("Avg HP", f"{avg_health:.0%}")

    console.print(stats)
    console.print()

    resources = Table(title="Resources", box=None)
    resources.add_column("Item", style="yellow")
    resources.add_column("Qty", justify="right", style="green")

    if alive:
        resources.add_row(
            "Food", str(sum(agent.inventory.get("food", 0) for agent in alive))
        )
        resources.add_row(
            "Wood", str(sum(agent.inventory.get("wood", 0) for agent in alive))
        )
        resources.add_row(
            "Coins", str(sum(agent.inventory.get("coins", 0) for agent in alive))
        )
        resources.add_row(
            "Stone", str(sum(agent.inventory.get("stone", 0) for agent in alive))
        )
        resources.add_row(
            "Herb", str(sum(agent.inventory.get("herb", 0) for agent in alive))
        )

    console.print(resources)
    console.print()

    agents_table = Table(title="Population", box=None)
    agents_table.add_column("#", width=3)
    agents_table.add_column("Name", style="cyan", width=12)
    agents_table.add_column("Age", justify="right", width=5)
    agents_table.add_column("HP", width=8)
    agents_table.add_column("Action", style="dim", width=15)

    for index, agent in enumerate(alive[:15], 1):
        health = f"[red]{agent.health:.0%}[/red]"
        agents_table.add_row(
            str(index),
            agent.name[:12],
            str(agent.age),
            health,
            agent.last_action[:15],
        )

    console.print(agents_table)
    console.print()

    recent = "\n".join(
        f"T{tick}: {agent.name} {agent.last_action}" for agent in alive[-5:]
    )
    console.print(
        Panel(recent or "No recent activity", title="Recent", border_style="dim")
    )


def save_results(filename: Path, sim: Simulation, tick: int) -> None:
    """Persist a compact simulation summary to JSON."""
    alive = [h for h in sim.agents.list(alive_only=True)]
    dead_count = sim.agents.count(alive_only=False) - len(alive)

    results = {
        "tick": tick,
        "summary": {
            "alive": len(alive),
            "dead": dead_count,
            "total_reproduced": sum(
                1
                for h in sim.agents.list(alive_only=False)
                if h.last_reproduction_tick > 0
            ),
        },
        "resources": {
            "food": sum(h.inventory.get("food", 0) for h in alive),
            "wood": sum(h.inventory.get("wood", 0) for h in alive),
            "coins": sum(h.inventory.get("coins", 0) for h in alive),
            "stone": sum(h.inventory.get("stone", 0) for h in alive),
            "herb": sum(h.inventory.get("herb", 0) for h in alive),
        }
        if alive
        else {},
        "agents": [
            {
                "name": h.name,
                "age": h.age,
                "health": h.health,
                "role": h.role,
                "inventory": h.inventory,
            }
            for h in alive
        ],
    }

    filename.write_text(json.dumps(results, indent=2), encoding="utf-8")
    console.print(f"[green]Results saved to {filename}[/green]")


def _tick_count(value: str) -> int:
    ticks = int(value)
    if ticks < 0:
        raise argparse.ArgumentTypeError("must be 0 or more")
    return ticks


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the village and show a live summary. Continues the saved "
        "village if there is one."
    )
    parser.add_argument(
        "-t", "--ticks", type=_tick_count, help="ticks to run now (default: until Ctrl+C)"
    )
    parser.add_argument("-o", "--output", type=Path, help="write a JSON summary here at the end")
    parser.add_argument(
        "--db", type=Path, default=SimulationConfig().database_path, help="village database"
    )
    parser.add_argument("--reset", action="store_true", help="start a new village")
    parser.add_argument(
        "--seed", type=int, default=SimulationConfig().seed, help="seed for a new village"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    console.print("[yellow]Starting simulation...[/yellow]")
    scenario = scenario_to_run(args.db, None, args.reset)
    config = ConfigBuilder().database(args.db).seed(args.seed).scenario(scenario).build()
    try:
        sim = Simulation.create(config, reset=args.reset)
    except VillageInUse as error:
        sys.exit(f"Cannot start: {error}")
    steps = count() if args.ticks is None else range(args.ticks)

    try:
        with StopAfterTick() as stop:
            for _ in steps:
                if stop.requested:
                    break
                sim.step()
                if sim.world.tick % 5 == 0:
                    print_dashboard(sim, sim.world.tick)
                    time.sleep(0.1)
                if sim.agents.count(alive_only=True) == 0:
                    break
    finally:
        tick = sim.world.tick
        console.print(f"\n[yellow]Simulation ended at tick {tick}[/yellow]")
        if args.output is not None:
            save_results(args.output, sim, tick)
        sim.close()


__all__ = ["main", "parse_args", "print_dashboard", "save_results"]

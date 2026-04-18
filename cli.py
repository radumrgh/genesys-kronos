#!/usr/bin/env python3
"""
Genesys World CLI Dashboard - Simple terminal output.
Run: python cli.py [-o output.json]

Options:
  -o, --output FILE  Save results to JSON file
  -t, --ticks N     Run for N ticks (default: infinite)
"""

import sys
import json
import time
import argparse
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

from village_sim.config import SimulationConfig
from village_sim.simulation.engine import SimulationEngine


console = Console(force_terminal=True)


def print_dashboard(engine, tick):
    """Print dashboard to console."""
    alive = [a for a in engine.agents if a.is_alive]
    dead = [a for a in engine.agents if not a.is_alive]

    # Header
    console.clear()
    console.print(
        Panel(
            f"[bold purple]GENESYS WORLD v8.1[/bold purple]\n"
            f"[dim]Tick: {tick:,}[/dim] | "
            f"[green]Alive: {len(alive)}[/green] | "
            f"[red]Dead: {len(dead)}[/red]",
            border_style="purple",
        )
    )

    # Stats table
    stats = Table(title="Stats", show_header=False, box=None)
    stats.add_column("Key", style="cyan")
    stats.add_column("Value", style="white")

    if alive:
        avg_age = sum(a.age for a in alive) / len(alive)
        max_age = max(a.age for a in alive)
        avg_hp = sum(a.health for a in alive) / len(alive)

        stats.add_row("Avg Age", f"{avg_age:.0f}")
        stats.add_row("Max Age", f"{max_age}")
        stats.add_row("Avg HP", f"{avg_hp:.0%}")

    console.print(stats)
    console.print()

    # Resources
    res = Table(title="Resources", box=None)
    res.add_column("Item", style="yellow")
    res.add_column("Qty", justify="right", style="green")

    if alive:
        food = sum(a.inventory.get("food", 0) for a in alive)
        wood = sum(a.inventory.get("wood", 0) for a in alive)
        coins = sum(a.inventory.get("coins", 0) for a in alive)
        stone = sum(a.inventory.get("stone", 0) for a in alive)

        res.add_row("Food", str(food))
        res.add_row("Wood", str(wood))
        res.add_row("Coins", str(coins))
        res.add_row("Stone", str(stone))

    console.print(res)
    console.print()

    # Agents
    agents = Table(title="Population", box=None)
    agents.add_column("#", width=3)
    agents.add_column("Name", style="cyan", width=12)
    agents.add_column("Age", justify="right", width=5)
    agents.add_column("HP", width=8)
    agents.add_column("Action", style="dim", width=15)

    for i, a in enumerate(alive[:15], 1):
        hp = f"[red]{a.health:.0%}[/red]"
        agents.add_row(str(i), a.name[:12], str(a.age), hp, a.last_action[:15])

    console.print(agents)
    console.print()

    # Events
    events_text = "\n".join(f"T{tick}: {a.name} {a.last_action}" for a in alive[-5:])
    console.print(Panel(events_text, title="Recent", border_style="dim"))


def main(args):
    """Main entry point."""
    console.print("[yellow]Starting simulation...[/yellow]")

    engine = SimulationEngine(SimulationConfig(), reset=True)
    tick = 0
    max_ticks = args.ticks if args.ticks else float("inf")

    try:
        while tick < max_ticks:
            engine.step()
            tick += 1

            # Print every 5 ticks
            if tick % 5 == 0:
                print_dashboard(engine, tick)
                time.sleep(0.1)

            # Check if anyone alive
            alive = [a for a in engine.agents if a.is_alive]
            if not alive:
                break

    except KeyboardInterrupt:
        pass
    finally:
        engine.close()

    console.print(f"\n[yellow]Simulation ended at tick {tick}[/yellow]")

    # Save results if output file specified
    if args.output:
        save_results(args.output, engine, tick)


def save_results(filename, engine, tick):
    """Save simulation results to JSON."""
    alive = [a for a in engine.agents if a.is_alive]
    dead = [a for a in engine.agents if not a.is_alive]

    results = {
        "tick": tick,
        "summary": {
            "alive": len(alive),
            "dead": len(dead),
            "total_reproduced": sum(
                1 for a in engine.agents if a.last_reproduction_tick > 0
            ),
        },
        "resources": {
            "food": sum(a.inventory.get("food", 0) for a in alive),
            "wood": sum(a.inventory.get("wood", 0) for a in alive),
            "coins": sum(a.inventory.get("coins", 0) for a in alive),
            "stone": sum(a.inventory.get("stone", 0) for a in alive),
        }
        if alive
        else {},
        "agents": [
            {
                "name": a.name,
                "age": a.age,
                "health": a.health,
                "role": a.role,
                "inventory": a.inventory,
            }
            for a in alive
        ],
    }

    with open(filename, "w") as f:
        json.dump(results, f, indent=2)

    console.print(f"[green]Results saved to {filename}[/green]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Genesys World CLI")
    parser.add_argument("-o", "--output", help="Output JSON file")
    parser.add_argument("-t", "--ticks", type=int, help="Max ticks")
    args = parser.parse_args()
    main(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Genesys World CLI")
    parser.add_argument("-o", "--output", help="Output JSON file")
    parser.add_argument("-t", "--ticks", type=int, help="Max ticks")
    args = parser.parse_args()
    main(args)

#!/usr/bin/env python3
"""
Genesys World Simple TUI - uses Rich library only.
Run: python simple_tui.py
"""

import sys
import time
import threading
from datetime import datetime
from rich.console import Console
from rich.table import Table
from rich.live import Live
from rich.panel import Panel
from rich.layout import Layout
from rich.text import Text

from village_sim.config import SimulationConfig
from village_sim.simulation.engine import SimulationEngine


console = Console()


def create_layout():
    """Create the main layout."""
    layout = Layout()

    layout.split_column(
        Layout(name="header", size=5),
        Layout(name="body"),
        Layout(name="footer", size=3),
    )

    layout["body"].split_row(
        Layout(name="stats", size=30),
        Layout(name="main"),
        Layout(name="resources", size=25),
    )

    return layout


def update_header():
    return Panel(
        Text(
            "[bold purple]GENESYS WORLD v8.1[/bold purple]\n"
            "[dim]ML-Enabled Proto-AGI Simulation[/dim]\n"
            "[dim]SPACE=pause | CTRL+C=quit[/dim]"
        ),
        title="Header",
        border_style="purple",
    )


def update_stats_table(alive_agents, dead_agents, tick):
    """Create stats table."""
    table = Table(title="Statistics", show_header=False)
    table.add_column("Key", style="cyan")
    table.add_column("Value", style="green")

    # Counts
    table.add_row("Tick", f"{tick:,}")
    table.add_row("Alive", f"[green]{len(alive_agents)}[/green]")
    table.add_row("Dead", f"[red]{len(dead_agents)}[/red]")

    # Ages
    if alive_agents:
        ages = [a.age for a in alive_agents]
        avg_age = sum(ages) / len(ages)
        table.add_row("Avg Age", f"{avg_age:.0f}")
        table.add_row("Max Age", f"{max(ages)}")

    # Health
    if alive_agents:
        healths = [a.health for a in alive_agents]
        avg_health = sum(healths) / len(healths)
        table.add_row("Avg HP", f"{avg_health:.0%}")

    return table


def update_agents_table(agents):
    """Create agents table."""
    table = Table(title="Population", show_header=True)
    table.add_column("#", style="dim", width=3)
    table.add_column("Name", style="cyan")
    table.add_column("Age", justify="right")
    table.add_column("HP", justify="right")
    table.add_column("Hunger", justify="right")
    table.add_column("Fatigue", justify="right")
    table.add_column("Last Action", style="dim")

    for i, a in enumerate(agents[:20], 1):
        hp = f"[red]{a.health:.0%}[/red]"
        hunger = f"[yellow]{a.hunger:.0%}[/yellow]"
        fatigue = f"[blue]{a.fatigue:.0%}[/blue]"

        table.add_row(
            str(i),
            a.name[:10],
            str(a.age),
            hp,
            hunger,
            fatigue,
            a.last_action[:12],
        )

    return table


def update_resources_table(alive_agents):
    """Create resources table."""
    table = Table(title="Resources", show_header=False)
    table.add_column("Item", style="yellow")
    table.add_column("Qty", justify="right", style="green")

    if not alive_agents:
        return table

    food = sum(a.inventory.get("food", 0) for a in alive_agents)
    wood = sum(a.inventory.get("wood", 0) for a in alive_agents)
    coins = sum(a.inventory.get("coins", 0) for a in alive_agents)
    stone = sum(a.inventory.get("stone", 0) for a in alive_agents)
    herbs = sum(a.inventory.get("herb", 0) for a in alive_agents)
    artifacts = sum(len(a.artifacts) for a in alive_agents)

    table.add_row("Food", str(food))
    table.add_row("Wood", str(wood))
    table.add_row("Coins", str(coins))
    table.add_row("Stone", str(stone))
    table.add_row("Herbs", str(herbs))
    table.add_row("[magenta]Artifacts[/magenta]", str(artifacts))

    return table


def update_events(alive_agents, tick):
    """Create recent events."""
    events = []
    for a in alive_agents[-10:]:
        events.append(f"T{tick}: {a.last_action}")

    text = Text("\n".join(events))
    return Panel(text, title="Recent Events", border_style="dim")


class SimulationMonitor:
    """Run simulation and update display."""

    def __init__(self, console):
        self.console = console
        self.running = True
        self.tick = 0
        self.speed = 3

    def run(self):
        """Run simulation loop."""
        engine = SimulationEngine(SimulationConfig(), reset=True)

        with Live(self._create_renderable(engine), refresh_per_second=10) as live:
            while self.running:
                # Step multiple times for speed
                for _ in range(self.speed):
                    engine.step()
                    self.tick += 1

                    if not any(a.is_alive for a in engine.agents):
                        self.running = False
                        break

                live.update(self._create_renderable(engine))

                # Small delay to not hog CPU
                time.sleep(0.01)

        engine.close()

    def _create_renderable(self, engine):
        """Create the renderable content."""
        alive = [a for a in engine.agents if a.is_alive]
        dead = [a for a in engine.agents if not a.is_alive]

        # Create panels
        header = update_header()
        stats = update_stats_table(alive, dead, self.tick)
        agents = update_agents_table(alive)
        resources = update_resources_table(alive)
        events = update_events(alive, self.tick)

        # Build layout
        layout = Layout()
        layout.split_column(
            Layout(header, size=6),
            Layout(stats, size=15),
            Layout(agents),
            Layout(resources, size=15),
            Layout(events, size=10),
        )

        return layout


def main():
    """Main entry point."""
    monitor = SimulationMonitor(console)

    try:
        monitor.run()
    except KeyboardInterrupt:
        pass
    finally:
        console.print("\n[yellow]Simulation ended.[/yellow]")


if __name__ == "__main__":
    main()

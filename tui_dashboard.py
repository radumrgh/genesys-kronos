#!/usr/bin/env python3
"""
Genesys World TUI Dashboard - Live simulation monitor
Run with: python tui_dashboard.py
Controls: SPACE=pause, ESC=quit, +/- = speed
"""

import os

os.environ["TERM"] = "xterm-256color"

from textual.app import App, ComposeResult
from textual.containers import Container, Horizontal, Vertical, ScrollableContainer
from textual.widgets import Static, Header, Footer, Sparkline, Button, Label
from textual.widget import Widget
from textual.reactive import reactive
from textual import work
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.layout import Layout
from rich.pretty import pprint

import asyncio
from dataclasses import dataclass, field
from typing import Optional, Callable
from datetime import datetime
import time
import threading

from village_sim.config import SimulationConfig
from village_sim.simulation.engine import SimulationEngine
from village_sim.agents.models import AgentState


# =============================================================================
# Data Structures
# =============================================================================


@dataclass
class SimulationStats:
    """Snapshot of simulation state."""

    tick: int = 0
    alive: int = 0
    dead: int = 0
    start_pop: int = 0
    births: int = 0
    deaths: int = 0
    food: int = 0
    wood: int = 0
    coins: int = 0
    stone: int = 0
    herbs: int = 0
    artifacts: int = 0
    avg_age: float = 0.0
    max_age: int = 0
    min_age: int = 0
    avg_health: float = 0.0
    avg_hunger: float = 0.0
    avg_fatigue: float = 0.0
    avg_energy: float = 0.0
    avg_social: float = 0.0
    ml_trained: bool = False
    recent_events: list[str] = field(default_factory=list)
    population_history: list[int] = field(default_factory=list)
    food_history: list[int] = field(default_factory=list)


class MiniMap(Widget):
    """Simple ASCII map showing agent positions."""

    BORDER_TITLE = "🗺️ Village Map"

    width = 40
    height = 15

    grid = reactive([])

    def compose(self) -> ComposeResult:
        yield Static("", id="map_content")

    def update_grid(self, agents, grid_size=15) -> None:
        """Draw a simple village layout."""
        # Base map - village center with roads
        map_lines = []

        # Create empty grid
        g = [["·"] * self.width for _ in range(self.height)]

        # Draw village center (C)
        cx, cy = self.width // 2, self.height // 2
        g[cy][cx] = "🏠"

        # Draw water (W) - top
        g[2][self.width // 2] = "��"

        # Draw forest (F) - left
        g[self.height // 2][3] = "🌲"
        g[self.height // 2 - 1][3] = "🌲"

        # Draw quarry (Q) - right
        g[self.height // 2][self.width - 4] = "⛏️"

        # Draw meadow (M) - bottom
        g[self.height - 3][self.width // 2] = "🌸"

        # Place agents
        for a in agents[:15]:
            # Map position to display coords (roughly)
            px = int((a.position.x / grid_size) * (self.width - 2)) + 1
            py = int((a.position.y / grid_size) * (self.height - 2)) + 1
            px = max(1, min(self.width - 2, px))
            py = max(1, min(self.height - 2, py))

            if g[py][px] in ["·", "🌲", "🌸"]:
                g[py][px] = "👤"

        # Add legend
        map_lines.append("  [dim]W=water  F=forest  Q=quarry  M=meadow[/dim]")

        # Convert to string
        for row in g:
            map_lines.append("".join(row))

        content = "\n".join(map_lines)
        self.query_one("#map_content", Static).update(content)


class StatsPanel(Widget):
    """Main statistics panel."""

    BORDER_TITLE = "📊 Statistics"

    stats = reactive(SimulationStats())

    def compose(self) -> ComposeResult:
        yield Static("", id="stats_content")

    def watch_stats(self, stats: SimulationStats) -> None:
        if stats.alive == 0 and stats.tick == 0:
            return

        # Population bar
        pop_bar = "█" * min(stats.alive, 30)
        pop_empty = "░" * max(30 - stats.alive, 0)

        content = f"""[bold cyan]═══ TICK: {stats.tick:,} ═══[/bold cyan]

[bold]Population[/bold]
  {pop_bar}{pop_empty}
  {stats.alive} alive  |  {stats.dead} dead

[bold yellow]Growth[/bold yellow]
  Starts: {stats.start_pop} → Peak: {max(stats.population_history) if stats.population_history else stats.start_pop} ��� Now: {stats.alive}
  Births: {stats.births}  |  Deaths: {stats.deaths}

[bold magenta]═══ Resources ═══[/bold magenta]
  🍖 Food:  {stats.food:>5}  │  [{self._bar(stats.food / 50)}]
  🪵 Wood:  {stats.wood:>5}  │  [{self._bar(stats.wood / 30)}]
  💰 Coins: {stats.coins:>5}  │  [{self._bar(stats.coins / 50)}]
  🪨 Stone: {stats.stone:>5}  │  [{self._bar(stats.stone / 20)}]
  🌿 Herb:  {stats.herbs:>5}  │  [{self._bar(stats.herbs / 10)}]

  📚 Artifacts: {stats.artifacts}

[bold]═══ Agent Health ═══[/bold]
  Avg Health:  {stats.avg_health:.1%}
  Avg Hunger: {stats.avg_hunger:.1%}
  Avg Fatigue:{stats.avg_fatigue:.1%}
  Avg Energy: {stats.avg_energy:.1%}

[bold red]═══ Demographics ═══[/bold red]
  Avg Age: {stats.avg_age:.0f} ticks
  Age Range: {stats.min_age} - {stats.max_age}

[bold purple]ML:[/bold purple] {"[green]✓ Trained[/green]" if stats.ml_trained else "[yellow]○ Learning[/yellow]"}"""

        self.query_one("#stats_content", Static).update(content)

    def _bar(self, value: float, length: int = 10) -> str:
        """Create a mini progress bar."""
        filled = int(value * length)
        return "█" * filled + "░" * (length - filled)


class AgentsPanel(Widget):
    """Panel showing agent list."""

    BORDER_TITLE = "👥 Population"

    agents = reactive(list())

    def compose(self) -> ComposeResult:
        yield Static("", id="agents_content")

    def watch_agents(self, agents: list) -> None:
        if not agents:
            return

        lines = ["[bold]#  Name         Age  HP   Hunger Fatigue[/bold]"]

        for i, a in enumerate(agents[:15], 1):
            hp_bar = "▓" * int(a.health * 5) + "░" * (5 - int(a.health * 5))

            lines.append(
                f"{i:2}. {a.name[:12]:12s} "
                f"{a.age:3}d "
                f"[red]{a.health:.0%}[/red] {hp_bar} "
                f"[yellow]{a.hunger:.0%}[/yellow] "
                f"[blue]{a.fatigue:.0%}[/blue]"
            )

        # Add dead count
        lines.append(
            f"\n[dim]...and {len(agents) - 15} more[/dim]" if len(agents) > 15 else ""
        )

        self.query_one("#agents_content", Static).update("\n".join(lines))


class EventsPanel(Widget):
    """Panel showing simulation events log."""

    BORDER_TITLE = "📜 Event Log"

    max_events = 30
    events = reactive(list())

    def compose(self) -> ComposeResult:
        yield ScrollableContainer(Static("", id="events_content"))

    def watch_events(self, events: list) -> None:
        if not events:
            return

        # Color code events
        colored = []
        for e in events[-self.max_events :]:
            if "died" in e.lower() or "dead" in e.lower():
                colored.append(f"[red]{e}[/red]")
            elif "born" in e.lower() or "reproduce" in e.lower():
                colored.append(f"[green]{e}[/green]")
            elif "gather" in e.lower():
                colored.append(f"[yellow]{e}[/yellow]")
            elif "trade" in e.lower():
                colored.append(f"[cyan]{e}[/cyan]")
            elif "write" in e.lower() or "artifact" in e.lower():
                colored.append(f"[magenta]{e}[/magenta]")
            else:
                colored.append(f"[dim]{e}[/dim]")

        self.query_one("#events_content", Static).update("\n".join(colored))


# =============================================================================
# Main Dashboard App
# =============================================================================


class Dashboard(App):
    """Genesys World TUI Dashboard."""

    CSS = """
    Screen {
        layout: grid;
        grid-size: 3 2;
    }
    
    #header_panel {
        column-span: 3;
        height: 5;
        background: $accent;
        content-align: center middle;
    }
    
    #map_panel {
        column-span: 1;
    }
    
    #stats_panel {
        height: 100%;
    }
    
    #agents_panel {
        height: 100%;
    }
    
    #events_panel {
        column-span: 3;
        height: 100%;
    }
    
    MiniMap, StatsPanel, AgentsPanel, EventsPanel {
        border: solid $primary;
        padding: 1;
        margin: 0 1;
    }
    
    #stats_content, #agents_content, #events_content, #map_content {
        margin: 0;
    }
    """

    TITLE = "🧬 Genesys World Dashboard v8.1 ML"
    SUB_TITLE = "Proto-AGI Cognitive Sandbox"

    engine: Optional[SimulationEngine] = None
    running = reactive(True)
    speed = reactive(1)
    stats = reactive(SimulationStats())
    sim_thread: Optional[threading.Thread] = None

    def compose(self) -> ComposeResult:
        yield Header()

        # Header with title
        yield Static(
            "[bold purple]🧬 GENESYS WORLD v8.1[/bold purple]\n"
            "[dim]ML-Enabled Proto-AGI Simulation[/dim]\n"
            "[dim]SPACE=pause | ESC=quit | +/- = speed[/dim]",
            id="header_panel",
        )

        # Map
        yield MiniMap(id="map_panel")

        # Stats
        yield StatsPanel(id="stats_panel")

        # Agents list
        yield AgentsPanel(id="agents_panel")

        # Events
        yield EventsPanel(id="events_panel")

        yield Footer()

    def on_mount(self) -> None:
        """Initialize simulation on mount."""
        self.engine = SimulationEngine(SimulationConfig(), reset=True)

        # Initialize stats
        alive = [a for a in self.engine.agents if a.is_alive]
        self.stats = SimulationStats(start_pop=len(alive))

        # Start simulation thread
        self.running = True
        self.sim_thread = threading.Thread(target=self._run_loop, daemon=True)
        self.sim_thread.start()

    def _run_loop(self) -> None:
        """Background simulation loop."""
        tick = 0
        event_log = []

        while self.running:
            # Step simulation (faster by skipping frames)
            for _ in range(self.speed):
                self.engine.step()
                tick += 1

            # Update stats every tick
            alive_agents = [a for a in self.engine.agents if a.is_alive]
            dead_agents = [a for a in self.engine.agents if not a.is_alive]

            now_stats = SimulationStats(
                tick=tick,
                alive=len(alive_agents),
                dead=len(dead_agents),
                start_pop=self.stats.start_pop,
                births=sum(1 for a in alive_agents if a.last_reproduction_tick > 0),
                deaths=sum(1 for a in dead_agents),
                food=sum(a.inventory.get("food", 0) for a in alive_agents),
                wood=sum(a.inventory.get("wood", 0) for a in alive_agents),
                coins=sum(a.inventory.get("coins", 0) for a in alive_agents),
                stone=sum(a.inventory.get("stone", 0) for a in alive_agents),
                herbs=sum(a.inventory.get("herb", 0) for a in alive_agents),
                artifacts=sum(len(a.artifacts) for a in alive_agents),
                avg_age=sum(a.age for a in alive_agents) / len(alive_agents)
                if alive_agents
                else 0,
                max_age=max((a.age for a in alive_agents), default=0),
                min_age=min((a.age for a in alive_agents), default=0),
                avg_health=sum(a.health for a in alive_agents) / len(alive_agents)
                if alive_agents
                else 0,
                avg_hunger=sum(a.hunger for a in alive_agents) / len(alive_agents)
                if alive_agents
                else 0,
                avg_fatigue=sum(a.fatigue for a in alive_agents) / len(alive_agents)
                if alive_agents
                else 0,
                avg_energy=sum(a.energy for a in alive_agents) / len(alive_agents)
                if alive_agents
                else 0,
                ml_trained=self.stats.ml_trained,
                population_history=self.stats.population_history + [len(alive_agents)],
                food_history=self.stats.food_history,
            )

            # Track events
            for a in alive_agents:
                if (
                    a.last_action != self.stats.recent_events[-1]
                    if self.stats.recent_events
                    else ""
                ):
                    if tick % 5 == 0:  # Only log some actions
                        event_log.append(f"T{tick}: {a.name} {a.last_action}")

            now_stats.recent_events = event_log[-30:]

            # Update UI on main thread
            self.stats = now_stats

            # Update agents list
            sorted_agents = sorted(alive_agents, key=lambda a: a.health, reverse=True)[
                :15
            ]

            try:
                # Update map
                self.query_one("#map_panel", MiniMap).update_grid(alive_agents)

                # Update stats panel
                self.query_one("#stats_panel", StatsPanel).stats = now_stats

                # Update agents panel
                self.query_one("#agents_panel", AgentsPanel).agents = sorted_agents

                # Update events panel
                self.query_one(
                    "#events_panel", EventsPanel
                ).events = now_stats.recent_events
            except Exception:
                pass  # UI not ready yet

            # Sleep for rendering
            time.sleep(0.05)

    def on_key(self, event) -> None:
        """Handle keyboard input."""
        key = event.key

        if key == "escape":
            self.running = False
            if self.engine:
                self.engine.close()
            self.exit()

        elif key == "space":
            self.running = not self.running

        elif key in ("+", "="):
            self.speed = min(self.speed + 1, 50)

        elif key == "-":
            self.speed = max(self.speed - 1, 1)


def main():
    """Run the dashboard."""
    app = Dashboard()
    app.run()


if __name__ == "__main__":
    main()

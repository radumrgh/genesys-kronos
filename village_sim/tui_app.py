from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.columns import Columns
from rich import box

from village_sim.interrupt import StopAfterTick
from village_sim.sdk import Simulation, ConfigBuilder
from village_sim.simulation.snapshot import write_snapshot
from village_sim.simulation.benchmark import run_benchmarks
from village_sim.simulation.scenarios import ScenarioResolutionError, resolve_scenario


console = Console(force_terminal=True)


class TUIApp:
    """Interactive terminal UI with slash commands.

    The village lives in a temporary folder of its own and is gone after /quit.
    """

    def __init__(self, scenario: str = "baseline") -> None:
        self.sim: Optional[Simulation] = None
        self.scenario = scenario
        self._folder = tempfile.TemporaryDirectory(
            prefix="genesys_tui_", ignore_cleanup_errors=True
        )
        self.config = self._config_for(scenario)
        self.command_history: list[str] = []
        self.last_benchmark_result: Optional[dict] = None

    def _config_for(self, scenario: str):
        database = Path(self._folder.name) / "village.db"
        return ConfigBuilder().database(database).scenario(scenario).build()

    @property
    def engine(self):
        """Backward-compat accessor for internal engine details."""
        return self.sim._engine if self.sim is not None else None

    # ------------------------------------------------------------------
    # Dashboard rendering
    # ------------------------------------------------------------------
    def _render_dashboard(self) -> None:
        """Print the full dashboard to the terminal."""
        console.clear()
        console.print(
            Panel(
                Text.from_markup(
                    "[bold magenta]GENESYS KRONOS TUI[/bold magenta]  —  "
                    "[dim]type /help for commands[/dim]"
                ),
                border_style="magenta",
            )
        )

        if self.engine is None:
            console.print(
                Panel("[dim]No simulation loaded. Use /reset to start.[/dim]")
            )
            return

        engine = self.engine
        alive = [a for a in engine.agents if a.is_alive]
        dead = [a for a in engine.agents if not a.is_alive]
        tick = engine.world.tick

        # Top metrics row
        metrics_table = Table(box=box.SIMPLE_HEAD, show_header=True, pad_edge=False)
        metrics_table.add_column("Metric", style="cyan")
        metrics_table.add_column("Value", style="white")
        metrics_table.add_row("Tick", str(tick))
        metrics_table.add_row("Alive", f"[green]{len(alive)}[/green]")
        metrics_table.add_row("Dead", f"[red]{len(dead)}[/red]")
        metrics_table.add_row("Hour", f"{engine.world.hour_of_day:02d}")
        metrics_table.add_row("Phase", "night" if engine.world.is_night else "day")

        if alive:
            avg_age = sum(a.age for a in alive) / len(alive)
            avg_health = sum(a.health for a in alive) / len(alive)
            metrics_table.add_row("Avg Age", f"{avg_age:.0f}")
            metrics_table.add_row("Avg Health", f"{avg_health:.0%}")

        # Resources
        res_table = Table(box=box.SIMPLE_HEAD, show_header=True, pad_edge=False)
        res_table.add_column("Resource", style="yellow")
        res_table.add_column("Qty", justify="right", style="green")
        if alive:
            res_table.add_row(
                "Food", str(sum(a.inventory.get("food", 0) for a in alive))
            )
            res_table.add_row(
                "Wood", str(sum(a.inventory.get("wood", 0) for a in alive))
            )
            res_table.add_row(
                "Coins", str(sum(a.inventory.get("coins", 0) for a in alive))
            )
            res_table.add_row(
                "Stone", str(sum(a.inventory.get("stone", 0) for a in alive))
            )
            res_table.add_row(
                "Herb", str(sum(a.inventory.get("herb", 0) for a in alive))
            )

        # Recent events
        recent_events = engine.memory_store.list_recent_events(limit=8)
        events_text = (
            "\n".join(
                f"[dim]T{e.tick:03d}[/dim] [cyan]{e.event_type:12s}[/cyan] {e.summary[:55]}"
                for e in recent_events
            )
            or "[dim]No events yet.[/dim]"
        )

        # Population snapshot
        pop_table = Table(box=box.SIMPLE_HEAD, show_header=True, pad_edge=False)
        pop_table.add_column("#", width=3)
        pop_table.add_column("Name", style="cyan", width=12)
        pop_table.add_column("Age", justify="right", width=5)
        pop_table.add_column("HP", width=6)
        pop_table.add_column("Action", style="dim", width=14)
        pop_table.add_column("Controller", width=10)
        for idx, agent in enumerate(alive[:12], 1):
            hp_color = (
                "green"
                if agent.health > 0.5
                else "yellow"
                if agent.health > 0.2
                else "red"
            )
            pop_table.add_row(
                str(idx),
                agent.name[:12],
                str(agent.age),
                f"[{hp_color}]{agent.health:.0%}[/{hp_color}]",
                agent.last_action[:14],
                agent.controller_type[:10],
            )

        # Layout using Columns
        left_col = Panel(metrics_table, title="Status", border_style="blue")
        mid_col = Panel(res_table, title="Resources", border_style="yellow")
        right_col = Panel(events_text, title="Recent Events", border_style="dim")

        console.print(Columns([left_col, mid_col, right_col], equal=True))
        console.print(Panel(pop_table, title="Population", border_style="green"))

        if hasattr(engine, "emergent_norms_engine"):
            norms = engine.emergent_norms_engine.get_active_norms()
            if norms:
                norm_text = ", ".join(n.rule[:30] for n in norms[:2])
                console.print(f"[dim]Norms:[/dim] {norm_text}")

    # ------------------------------------------------------------------
    # Command handlers
    # ------------------------------------------------------------------
    def cmd_run(self, args: list[str]) -> None:
        ticks = 1
        if args:
            try:
                ticks = int(args[0])
            except ValueError:
                console.print("[red]Usage: /run [ticks][/red]")
                return

        if self.sim is None:
            console.print(
                "[yellow]No simulation. Starting with default config...[/yellow]"
            )
            self.cmd_reset([])
            if self.sim is None:
                return

        self.sim.run(ticks)
        console.print(
            f"[green]Advanced {ticks} tick(s). Now at T{self.sim.world.tick}.[/green]"
        )
        self._render_dashboard()

    def cmd_runlive(self, args: list[str]) -> None:
        ticks = 50
        interval = 5
        delay = 0.2
        try:
            if args:
                ticks = int(args[0])
            if len(args) > 1:
                interval = int(args[1])
            if len(args) > 2:
                delay = float(args[2])
        except ValueError:
            console.print("[red]Usage: /runlive [ticks] [interval] [delay_sec][/red]")
            return

        if self.sim is None:
            console.print(
                "[yellow]No simulation. Starting with default config...[/yellow]"
            )
            self.cmd_reset([])
            if self.sim is None:
                return

        console.print(
            f"[cyan]Running live: {ticks} ticks, refresh every {interval} ticks, "
            f"delay {delay}s. Press Ctrl+C to stop.[/cyan]"
        )
        with StopAfterTick() as stop:
            for i in range(ticks):
                if stop.requested:
                    console.print("[yellow]Live run interrupted.[/yellow]")
                    break
                self.sim.step()
                if (i + 1) % interval == 0:
                    self._render_dashboard()
                    time.sleep(delay)
        console.print(f"[green]Live run ended at T{self.sim.world.tick}.[/green]")
        self._render_dashboard()

    def cmd_test(self, args: list[str]) -> None:
        pattern = args[0] if args else "tests/"
        console.print(f"[cyan]Running pytest {pattern} ...[/cyan]")
        try:
            result = subprocess.run(
                [sys.executable, "-m", "pytest", pattern, "-q", "--tb=short"],
                capture_output=True,
                text=True,
                timeout=300,
            )
            # Print stdout; if empty, print stderr
            output = result.stdout or result.stderr
            # Show last 30 lines to avoid flooding
            lines = output.splitlines()
            for line in lines[-30:]:
                console.print(line)
            if result.returncode == 0:
                console.print("[green]Tests passed.[/green]")
            else:
                console.print("[red]Some tests failed.[/red]")
        except subprocess.TimeoutExpired:
            console.print("[red]Tests timed out.[/red]")
        except Exception as e:
            console.print(f"[red]Error running tests: {e}[/red]")

    def cmd_benchmark(self, args: list[str]) -> None:
        try:
            ticks = int(args[0]) if args else 100
        except ValueError:
            console.print("[red]Usage: /benchmark [ticks] [scenarios][/red]")
            return
        scenarios = args[1].split(",") if len(args) > 1 else ["C", "G"]
        seeds = [7, 11]

        console.print(
            f"[cyan]Running benchmark: {ticks} ticks, scenarios={scenarios}, seeds={seeds} ...[/cyan]"
        )
        try:
            from dataclasses import replace

            base_config = replace(
                self.config,
                database_path=Path(self._folder.name) / "benchmark.db",
            )
            result = run_benchmarks(
                base_config=base_config,
                ticks=ticks,
                seeds=seeds,
                scenario_names=scenarios,
            )
            self.last_benchmark_result = result
            for sc_key, payload in result.get("scenarios", {}).items():
                mean = payload.get("aggregate", {}).get("mean", {})
                checks = result.get("behaviour_checks", {}).get(sc_key, {})
                console.print(
                    f"[bold]{sc_key}[/bold] | "
                    f"survival={mean.get('survival_rate', 0):.2f} "
                    f"rules={mean.get('rule_influence_rate', 0):.2f} "
                    f"curiosity={mean.get('curiosity_precision', 0):.2f} "
                    f"churn={mean.get('goal_churn_rate', 0):.2f} "
                    f"wellbeing={mean.get('wellbeing', 0):.2f} "
                    f"behaviour_checks={checks.get('passed', 0)}/{checks.get('total', 0)}"
                )
            console.print("[green]Benchmark complete.[/green]")
        except Exception as e:
            console.print(f"[red]Benchmark error: {e}[/red]")

    def cmd_reset(self, args: list[str]) -> None:
        scenario = args[0] if args else "baseline"
        try:
            config = self._config_for(scenario)
        except ScenarioResolutionError as error:
            console.print(f"[red]{error}[/red]")
            return
        if self.sim is not None:
            self.sim.close()
        self.config = config
        self.sim = Simulation.create(config, reset=True)
        console.print(f"[green]Simulation reset with scenario '{scenario}'.[/green]")
        self._render_dashboard()

    def cmd_status(self, args: list[str]) -> None:
        if self.sim is None:
            console.print("[red]No simulation loaded.[/red]")
            return
        self._render_dashboard()

    def cmd_snapshot(self, args: list[str]) -> None:
        if self.sim is None:
            console.print("[red]No simulation loaded.[/red]")
            return
        path = Path(args[0]) if args else Path("data/snapshot.json")
        write_snapshot(self.sim._engine, path)
        console.print(f"[green]Snapshot written to {path}[/green]")

    def cmd_config(self, args: list[str]) -> None:
        table = Table(title="Current Config", box=box.SIMPLE)
        table.add_column("Key", style="cyan")
        table.add_column("Value", style="white")
        for key, value in vars(self.config).items():
            table.add_row(key, str(value))
        console.print(table)

    def cmd_quit(self, args: list[str]) -> bool:
        console.print("[yellow]Shutting down...[/yellow]")
        self._shutdown()
        return True

    def _shutdown(self) -> None:
        if self.sim is not None:
            self.sim.close()
            self.sim = None
        self._folder.cleanup()

    def cmd_help(self, args: list[str]) -> None:
        help_text = """
[bold magenta]Available Commands[/bold magenta]

[bold cyan]/run [ticks][/bold cyan]
    Advance the simulation by N ticks (default 1).

[bold cyan]/runlive [ticks] [interval] [delay_sec][/bold cyan]
    Run simulation with live dashboard updates.
    Default: 50 ticks, refresh every 5 ticks, 0.2s delay.
    Example: /runlive 200 10 0.1

[bold cyan]/test [pattern][/bold cyan]
    Run pytest. Pattern can be a file, directory, or node id.
    Default: tests/

[bold cyan]/benchmark [ticks] [scenarios][/bold cyan]
    Run the benchmark suite.
    Example: /benchmark 100 C,G

[bold cyan]/reset [scenario][/bold cyan]
    Reset the engine with an optional scenario (default: baseline).

[bold cyan]/status[/bold cyan]
    Re-render the dashboard.

[bold cyan]/snapshot [path][/bold cyan]
    Save a JSON snapshot of the current engine state.

[bold cyan]/config[/bold cyan]
    Show current simulation configuration.

[bold cyan]/help[/bold cyan]
    Show this help message.

[bold cyan]/quit[/bold cyan] or [bold cyan]/exit[/bold cyan]
    Exit the TUI.
        """
        console.print(help_text)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def run(self) -> None:
        console.print("[bold magenta]Welcome to Genesys Kronos TUI[/bold magenta]")
        console.print("[dim]Type /help for available commands.[/dim]\n")

        self.cmd_reset([self.scenario])

        while True:
            try:
                raw = console.input("[bold magenta]> [/bold magenta]")
            except (EOFError, KeyboardInterrupt):
                self._shutdown()
                break

            raw = raw.strip()
            if not raw:
                continue
            self.command_history.append(raw)

            if not raw.startswith("/"):
                console.print(
                    "[red]Commands must start with /. Type /help for list.[/red]"
                )
                continue

            parts = raw[1:].split()
            if not parts:
                continue
            cmd, args = parts[0], parts[1:]

            if cmd in ("quit", "exit"):
                if self.cmd_quit(args):
                    break
            elif cmd == "run":
                self.cmd_run(args)
            elif cmd == "runlive":
                self.cmd_runlive(args)
            elif cmd == "test":
                self.cmd_test(args)
            elif cmd == "benchmark":
                self.cmd_benchmark(args)
            elif cmd == "reset":
                self.cmd_reset(args)
            elif cmd == "status":
                self.cmd_status(args)
            elif cmd == "snapshot":
                self.cmd_snapshot(args)
            elif cmd == "config":
                self.cmd_config(args)
            elif cmd == "help":
                self.cmd_help(args)
            else:
                console.print(
                    f"[red]Unknown command: /{cmd}. Type /help for list.[/red]"
                )


def _scenario_name(value: str) -> str:
    try:
        resolve_scenario(value)
    except ScenarioResolutionError as error:
        raise argparse.ArgumentTypeError(str(error)) from None
    return value


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Genesys Kronos TUI")
    parser.add_argument(
        "--scenario",
        type=_scenario_name,
        default="baseline",
        help="scenario to start with: baseline or A to G (default: baseline)",
    )
    args = parser.parse_args(argv)
    TUIApp(args.scenario).run()


if __name__ == "__main__":
    main()

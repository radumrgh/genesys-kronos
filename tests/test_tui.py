from __future__ import annotations

import pytest

from village_sim import tui_app
from village_sim.tui_app import TUIApp
from village_sim.config import SimulationConfig


class TestTUIApp:
    def test_app_initializes(self):
        app = TUIApp()
        assert app.engine is None
        assert isinstance(app.config, SimulationConfig)

    def test_reset_creates_engine(self):
        app = TUIApp()
        app.cmd_reset([])
        assert app.engine is not None
        assert app.engine.world.tick == 0
        app.engine.close()

    def test_run_advances_ticks(self):
        app = TUIApp()
        app.cmd_reset([])
        initial_tick = app.engine.world.tick
        app.cmd_run(["5"])
        assert app.engine.world.tick == initial_tick + 5
        app.engine.close()

    def test_runlive_advances_ticks(self):
        app = TUIApp()
        app.cmd_reset([])
        initial_tick = app.engine.world.tick
        app.cmd_runlive(["3", "1", "0.0"])
        assert app.engine.world.tick == initial_tick + 3
        app.engine.close()

    def test_snapshot_requires_engine(self, capsys):
        app = TUIApp()
        # snapshot with no engine should not crash
        app.cmd_snapshot([])
        # engine is None, so it prints error and returns

    def test_help_does_not_crash(self):
        app = TUIApp()
        app.cmd_help([])

    def test_config_shows_table(self):
        app = TUIApp()
        app.cmd_config([])

    def test_quit_returns_true(self):
        app = TUIApp()
        result = app.cmd_quit([])
        assert result is True


class TestScenarioFlag:
    """Drive the real command loop with scripted input."""

    @pytest.fixture
    def session(self, monkeypatch):
        def run(argv, commands):
            replies = iter(commands)
            seen = []

            def reply(prompt):
                command = next(replies, None)
                if command is None:
                    raise EOFError
                return command

            original = TUIApp._render_dashboard

            def record(app):
                seen.append((app.engine.config.scenario_name, app.engine.world.tick))
                original(app)

            monkeypatch.setattr(TUIApp, "_render_dashboard", record)
            monkeypatch.setattr(tui_app.console, "input", reply)
            tui_app.main(argv)
            return seen

        return run

    def test_scenario_flag_is_the_scenario_that_runs(self, session):
        assert session(["--scenario", "C"], ["/run 2"]) == [("C", 0), ("C", 2)]

    def test_default_is_baseline(self, session):
        assert session([], []) == [("baseline", 0)]

    def test_unknown_scenario_flag_is_refused(self, session):
        with pytest.raises(SystemExit):
            session(["--scenario", "atlantis"], [])

    def test_unknown_scenario_in_reset_keeps_the_village(self, session):
        seen = session([], ["/run 1", "/reset atlantis", "/run 1"])
        assert seen == [("baseline", 0), ("baseline", 1), ("baseline", 2)]

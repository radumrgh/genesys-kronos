from __future__ import annotations

import pytest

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

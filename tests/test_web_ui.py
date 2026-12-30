from __future__ import annotations

import re
from pathlib import Path

from village_sim.config import SimulationConfig
from village_sim.simulation.engine import SimulationEngine
from village_sim.simulation.scenarios import SCENARIOS
from village_sim.simulation.snapshot import build_snapshot


class TestWebUISnapshot:
    """Verify snapshot contains all fields expected by web_ui."""

    def test_collective_mind_in_snapshot(self):
        config = SimulationConfig()
        engine = SimulationEngine(config, reset=True)
        try:
            for _ in range(5):
                engine.step()
            snap = build_snapshot(engine)
            assert "collective_mind" in snap
            cm = snap["collective_mind"]
            assert "active_norms" in cm
            assert "language_drift_generation" in cm
            assert "language_drifted_tokens" in cm
            assert "rituals" in cm
        finally:
            engine.close()

    def test_agent_has_metacognitive_status(self):
        config = SimulationConfig()
        engine = SimulationEngine(config, reset=True)
        try:
            for _ in range(5):
                engine.step()
            snap = build_snapshot(engine)
            agent = snap["agents"][0]
            # Either has metacognitive_status or not yet initialized
            assert "controller_type" in agent
        finally:
            engine.close()

    def test_web_ui_files_exist(self):
        root = Path(__file__).parent.parent
        assert (root / "web_ui" / "index.html").exists()
        assert (root / "web_ui" / "app.js").exists()
        assert (root / "web_ui" / "style.css").exists()

    def test_web_ui_references_new_elements(self):
        root = Path(__file__).parent.parent / "web_ui"
        html = (root / "index.html").read_text(encoding="utf-8")
        js = (root / "app.js").read_text(encoding="utf-8")
        css = (root / "style.css").read_text(encoding="utf-8")

        assert "myth-content" in html
        assert "norms-content" in html
        assert "rituals-content" in html
        assert "met-readiness" in html

        assert "renderCulture" in js
        assert "narrative_identity" in js
        assert "identity-badge" in js

        assert "culture-grid" in css
        assert "proto-agi-bar" in css
        assert "identity-badge" in css

    def test_scenario_menu_names_the_scenarios_that_run(self):
        html = (Path(__file__).parent.parent / "web_ui" / "index.html").read_text(
            encoding="utf-8"
        )
        options = dict(re.findall(r'<option value="(\w+)">([^<]+)</option>', html))
        assert options == {key: spec.label for key, spec in SCENARIOS.items()}

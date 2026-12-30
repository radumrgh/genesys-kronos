"""Every setting does something."""

import re
from dataclasses import fields
from pathlib import Path

import village_sim
from village_sim.config import SimulationConfig


def test_every_setting_is_read_somewhere():
    """A setting that nothing reads looks like a condition but changes no run."""
    package = Path(village_sim.__file__).parent
    code = "\n".join(
        path.read_text(encoding="utf-8")
        for path in package.rglob("*.py")
        if path.name != "config.py"
    )
    unread = [
        field.name
        for field in fields(SimulationConfig)
        if not re.search(rf"config\.{field.name}\b|config, \"{field.name}\"", code)
    ]
    assert unread == []

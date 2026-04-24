import os
from pathlib import Path

DECOMPOSERS_DIR = Path('village_sim/cognition/planning/decomposers')

IMPORTS = """from __future__ import annotations
from typing import TYPE_CHECKING, Optional, Any
import random
from village_sim.agents.models import Goal, GoalStatus
from village_sim.cognition.utility import ActionProposal, DecisionContext
from village_sim.simulation.coefficients import COEFFICIENTS
from village_sim.world.models import LocationType

CO_HTN = COEFFICIENTS["htn"]

if TYPE_CHECKING:
    from village_sim.cognition.planning.planner import HTNPlanner
    from village_sim.agents.models import AgentState
"""

for f in DECOMPOSERS_DIR.glob('*.py'):
    if f.name == '__init__.py': continue
    text = f.read_text(encoding='utf-8')
    lines = text.splitlines()
    first_def = -1
    for i, line in enumerate(lines):
        if line.startswith('def '):
            first_def = i
            break
    
    if first_def != -1:
        new_text = IMPORTS + '\n\n' + '\n'.join(lines[first_def:])
        f.write_text(new_text, encoding='utf-8')
        print(f'Fixed imports in {f.name}')

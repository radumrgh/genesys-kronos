import os
from pathlib import Path

imports = """
from village_sim.cognition.strategy import StrategyManager
from village_sim.cognition.narrative_identity import IdentityInfluence
from village_sim.memory.models import (
    BELIEF_SOURCE_INFERENCE,
    BELIEF_SOURCE_OBSERVATION,
    BELIEF_SOURCE_RUMOR,
)
"""

for filename in ['goal_builder.py', 'support_engine.py']:
    p = Path(f'village_sim/cognition/planning/{filename}')
    if not p.exists(): continue
    text = p.read_text(encoding='utf-8')
    if 'StrategyManager' not in text:
        # insert after initial imports
        text = text.replace('from village_sim.simulation.coefficients import COEFFICIENTS', 
                            f'from village_sim.simulation.coefficients import COEFFICIENTS{imports}')
    p.write_text(text, encoding='utf-8')

print('Added missing imports to goal_builder and support_engine')

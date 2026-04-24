import re
from pathlib import Path

DIR = Path('village_sim/cognition/planning/decomposers')
for f in DIR.glob('*.py'):
    text = f.read_text(encoding='utf-8')
    # Add CO_HTN = COEFFICIENTS["htn"] after imports
    if 'CO_HTN =' not in text:
        text = text.replace('from village_sim.simulation.coefficients import COEFFICIENTS', 
                            'from village_sim.simulation.coefficients import COEFFICIENTS\n\nCO_HTN = COEFFICIENTS["htn"]')
    
    # Replace remaining `self` with `planner` (except in signature where we already did `planner: "HTNPlanner"`)
    # To be safe, we just replace `\bself\b` with `planner` everywhere in the body
    # Wait, the signature no longer has `self`! It has `planner`.
    # So we can just replace ALL `\bself\b` with `planner` in the file.
    text = re.sub(r'\bself\b', 'planner', text)
    
    # Wait, what if there's an import like `from village_sim.cognition.planning.planner import HTNPlanner`
    # That doesn't contain `self`.
    
    f.write_text(text, encoding='utf-8')
print('Fixed self and CO_HTN')

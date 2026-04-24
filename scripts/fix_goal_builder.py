import os, re
from pathlib import Path

F = Path('village_sim/cognition/planning/goal_builder.py')
text = F.read_text(encoding='utf-8')

# Remove leading underscores from function names
text = re.sub(r'def _([a-zA-Z0-9_]+)\(', r'def \1(', text)

# Replace 'self,' or 'self' with 'planner: "HTNPlanner"' in signatures
# We look for 'self,' or 'self' on a line by itself or as part of arguments
text = re.sub(r'^\s*self,', '    planner: "HTNPlanner",', text, flags=re.MULTILINE)
text = re.sub(r'\(\s*self\s*,', '(planner: "HTNPlanner",', text)
text = re.sub(r'\(\s*self\s*\)', '(planner: "HTNPlanner")', text)

# Ensure all 'self' are replaced with 'planner' in the body
text = re.sub(r'\bself\b', 'planner', text)

F.write_text(text, encoding='utf-8')

# Now fix planner.py to import the correct names (without underscores)
P = Path('village_sim/cognition/planning/planner.py')
p_text = P.read_text(encoding='utf-8')

# Replace 'from ... import _name' with 'from ... import name'
p_text = re.sub(r'from village_sim\.cognition\.planning\.goal_builder import _([a-zA-Z0-9_]+)', 
                r'from village_sim.cognition.planning.goal_builder import \1', p_text)

# Replace 'return _name(self' with 'return name(self'
p_text = re.sub(r'return _([a-zA-Z0-9_]+)\(self', r'return \1(self', p_text)

P.write_text(p_text, encoding='utf-8')

print('Fixed signatures and imports for goal_builder')

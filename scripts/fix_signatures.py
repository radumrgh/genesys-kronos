import os, re
from pathlib import Path

DIR = Path('village_sim/cognition/planning/decomposers')
for f in DIR.glob('*.py'):
    print(f'Processing {f}')
    text = f.read_text(encoding='utf-8')
    text = re.sub(r'def _([a-zA-Z0-9_]+)\(', r'def \1(', text)
    text = re.sub(r'^\s*self,', '    planner: "HTNPlanner",', text, flags=re.MULTILINE)
    f.write_text(text, encoding='utf-8')
print('Done')

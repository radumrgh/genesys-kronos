import os, re
from pathlib import Path

P = Path('village_sim/cognition/planning/planner.py')
text = P.read_text(encoding='utf-8')

# Fix shadowing in delegation methods
# Find 'from ... import name' followed by 'return name(self, ..., name)'
def fix_shadowing(match):
    import_line = match.group(1)
    name = match.group(2)
    indent = match.group(3)
    # Use an alias for the import
    new_import = f'{import_line} as {name}_func'
    # Use the alias in the call
    new_call = f'{indent}return {name}_func('
    return f'{new_import}\n{new_call}'

# More generic approach: just use alias for ALL imports in delegations
text = re.sub(r'(from village_sim\.cognition\.planning\.[a-z_]+ import ([a-zA-Z0-9_]+))\n(\s+)return \2\(', 
              fix_shadowing, text)

P.write_text(text, encoding='utf-8')

print('Fixed shadowing in planner.py delegations')

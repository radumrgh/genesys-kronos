import ast
import textwrap
import re

def get_body(filepath, func_name):
    text = open(filepath, 'r', encoding='utf-8').read()
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            lines = text.splitlines()
            return '\n'.join(lines[node.lineno-1 : node.end_lineno])
    return None

body = get_body('village_sim/cognition/planning/planner.py.bak5', '_goal_support_candidates')
if not body:
    print('Not found in bak5')
    exit(1)

# Fix body: unindent
body = textwrap.dedent(body)

# Fix signature
body = body.replace('def _goal_support_candidates(', 'def goal_support_candidates(')
# Replace 'self' followed by comma or newline with 'planner'
body = re.sub(r'\(self\s*,', '(planner: \"HTNPlanner\",', body)
# Replace 'self.' with 'planner.'
body = body.replace('self.', 'planner.')

se_path = 'village_sim/cognition/planning/support_engine.py'
se_text = open(se_path, 'r', encoding='utf-8').read()
se_tree = ast.parse(se_text)
start_line, end_line = None, None
for node in ast.walk(se_tree):
    if isinstance(node, ast.FunctionDef) and node.name == 'goal_support_candidates':
        start_line = node.lineno
        end_line = node.end_lineno
        break

if start_line:
    se_lines = se_text.splitlines()
    new_se_text = '\n'.join(se_lines[:start_line-1]) + '\n' + body + '\n' + '\n'.join(se_lines[end_line:])
    with open(se_path, 'w', encoding='utf-8') as f:
        f.write(new_se_text)
    print('Sync successful with regex fix')
else:
    print('Not found in SE')

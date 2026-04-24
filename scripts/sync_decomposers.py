import ast
import textwrap
import re
from pathlib import Path

SRC = 'village_sim/cognition/planning/planner.py.bak'
text = open(SRC, 'r', encoding='utf-8').read()
tree = ast.parse(text)

DECOMPOSERS = {
    "decompose_get_food": "food", "choose_food_route": "food",
    "decompose_rest": "rest", "choose_rest_route": "rest",
    "decompose_socialize": "social", "choose_social_route": "social",
    "decompose_explore": "explore", "choose_explore_route": "explore",
    "decompose_accumulate_wealth": "wealth", "choose_wealth_route": "wealth",
    "decompose_seek_knowledge": "knowledge", "choose_knowledge_route": "knowledge",
    "decompose_form_family": "family",
    "decompose_experiment": "experiment",
    "decompose_pray": "experiment",
    "decompose_mischief": "misc",
    "decompose_welfare": "misc",
    "decompose_craft": "misc",
    "decompose_build": "misc"
}

def get_original_body(name):
    target = f'_{name}'
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == target:
            lines = text.splitlines()
            return textwrap.dedent('\n'.join(lines[node.lineno-1 : node.end_lineno]))
    return None

for name, module in DECOMPOSERS.items():
    body = get_original_body(name)
    if not body: continue
    
    # Signature name
    body = re.sub(rf'def _{name}\s*\(', f'def {name}(', body)
    
    # Signature args
    if re.search(r'\bself\b', body.split(':', 1)[0]):
        body = re.sub(r'\bself\b', 'planner: \"HTNPlanner\"', body, count=1)
    else:
        body = re.sub(r'def ' + name + r'\s*\(', f'def {name}(planner: \"HTNPlanner\", ', body)
        body = body.replace(f'(planner: \"HTNPlanner\", )', f'(planner: \"HTNPlanner\")')

    # Usages
    body = re.sub(r'\bself\b', 'planner', body)
    
    module_path = Path(f'village_sim/cognition/planning/decomposers/{module}.py')
    m_text = module_path.read_text(encoding='utf-8')
    m_lines = m_text.splitlines()
    m_tree = ast.parse('\n'.join(m_lines))
    
    target_node = None
    for node in ast.walk(m_tree):
        if isinstance(node, ast.FunctionDef) and node.name in {name, f'_{name}'}:
            target_node = node
            break
            
    if target_node:
        m_lines[target_node.lineno-1 : target_node.end_lineno] = body.splitlines()
        module_path.write_text('\n'.join(m_lines), encoding='utf-8')
        print(f'Synced {name} in {module}.py')

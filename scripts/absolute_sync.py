import ast
import textwrap
import re

SRC = 'village_sim/cognition/planning/planner.py.bak'
text = open(SRC, 'r', encoding='utf-8').read()
tree = ast.parse(text)

def get_original_body(func_name):
    target = f'_{func_name}'
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == target:
            lines = text.splitlines()
            return textwrap.dedent('\n'.join(lines[node.lineno-1 : node.end_lineno]))
    return None

def sync_module(module_path, func_names, is_decomposer=False):
    m_text = open(module_path, 'r', encoding='utf-8').read()
    m_lines = m_text.splitlines()
    
    for name in func_names:
        body = get_original_body(name)
        if not body: continue
        
        # 1. Strip decorators
        body = re.sub(r'@staticmethod|@classmethod', '', body)
        
        # 2. Fix signature name: _name -> name
        body = re.sub(rf'def _{name}\s*\(', f'def {name}(', body)
        
        # 3. Handle self/planner in arguments
        # If it has self, rename to planner. If not, add planner (unless static but even then we add it for consistency in delegation)
        if re.search(r'\bself\b', body.split(':', 1)[0]):
            body = re.sub(r'\bself\b', 'planner: \"HTNPlanner\"', body, count=1)
        else:
            # Add planner as first arg
            body = re.sub(r'def ' + name + r'\s*\(', f'def {name}(planner: \"HTNPlanner\", ', body)
            body = body.replace(f'(planner: \"HTNPlanner\", )', f'(planner: \"HTNPlanner\")')

        # 4. Replace all other self with planner
        body = re.sub(r'\bself\b', 'planner', body)

        # Re-parse module
        m_tree = ast.parse('\n'.join(m_lines))
        target_node = None
        for node in ast.walk(m_tree):
            if isinstance(node, ast.FunctionDef) and node.name in {name, f'_{name}'}:
                target_node = node
                break
        
        if target_node:
            m_lines[target_node.lineno-1 : target_node.end_lineno] = body.splitlines()
            m_tree = ast.parse('\n'.join(m_lines))
    
    with open(module_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(m_lines))

GOAL_BUILDER = [
    "generate_high_level_goals", "build_goal_weights", "survival_weight",
    "apply_ambition_weights", "apply_despair_override", "add_role_goals",
    "add_weighted_goal", "add_weighted_survival_goals", "can_experiment",
    "has_salient_signal_nearby", "add_experiment_goal", "add_prayer_goal",
    "add_reproduction_goal", "population_pressure_priority", "best_social_target",
    "add_social_and_explore_goals", "add_redstone_goal", "add_intrinsic_goals",
    "apply_contextual_goal_biases"
]

SUPPORT_ENGINE = [
    "goal_step", "add_sibling_goals", "merge_metadata", "step_metadata",
    "route_trace", "belief_signal", "location_support_modifier",
    "target_support_modifier", "support_trace", "causal_bias",
    "counterfactual_bias", "norm_compliance_bias", "concept_modulation",
    "evaluate_support", "strongest_signal", "best_nearby_social_target",
    "best_goal_support", "preferred_survival_replan",
    "should_proactively_replenish_food", "should_replenish_before_eating",
    "goal_support_candidates"
]

sync_module('village_sim/cognition/planning/goal_builder.py', GOAL_BUILDER)
sync_module('village_sim/cognition/planning/support_engine.py', SUPPORT_ENGINE)
print('Absolute sync v5 complete')

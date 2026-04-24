import ast
import re
from pathlib import Path

P = Path('village_sim/cognition/planning/planner.py')
text = P.read_text(encoding='utf-8')
lines = text.splitlines(keepends=True)

KEEP = {
    '__init__', 'get_next_action', '_process_stack', '_check_operator_completion',
    '_update_performance', '_decompose_goal', '_sync_neural_dag',
    'submit_intrinsic_goal', '_flush_intrinsic_goals', '_track_intrinsic_completion'
}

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

def get_sig_fixed(node):
    start_line = node.lineno
    # skip decorators
    end_of_sig = node.body[0].lineno - 1
    sig_lines = lines[start_line - 1 : end_of_sig]
    
    # Ensure self is in sig
    has_self = any(arg.arg == 'self' for arg in node.args.args)
    if not has_self:
        first_line = sig_lines[0]
        if '(' in first_line:
            if '()' in first_line:
                sig_lines[0] = first_line.replace('()', '(self)')
            else:
                sig_lines[0] = first_line.replace('(', '(self, ')
    return sig_lines

tree = ast.parse(text)
new_class_body = []

header = []
for i, line in enumerate(lines):
    if 'def __init__' in line:
        break
    header.append(line)
new_class_body.extend(header)

planner_class = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'HTNPlanner'][0]

for item in planner_class.body:
    if not isinstance(item, ast.FunctionDef): continue
    
    name = item.name
    clean_name = name[1:] if name.startswith('_') else name
    
    if name in KEEP:
        start = item.lineno
        if item.decorator_list:
            start = item.decorator_list[0].lineno
        new_class_body.extend(lines[start - 1 : item.end_lineno])
    elif clean_name in GOAL_BUILDER:
        sig = get_sig_fixed(item)
        new_class_body.extend(sig)
        indent = "        "
        new_class_body.append(f"{indent}from village_sim.cognition.planning.goal_builder import {clean_name} as {clean_name}_func\n")
        args = [arg.arg for arg in item.args.args]
        if 'self' not in args: args.insert(0, 'self')
        args_str = ", ".join(args)
        new_class_body.append(f"{indent}return {clean_name}_func({args_str})\n")
    elif clean_name in SUPPORT_ENGINE:
        sig = get_sig_fixed(item)
        new_class_body.extend(sig)
        indent = "        "
        new_class_body.append(f"{indent}from village_sim.cognition.planning.support_engine import {clean_name} as {clean_name}_func\n")
        args = [arg.arg for arg in item.args.args]
        if 'self' not in args: args.insert(0, 'self')
        args_str = ", ".join(args)
        new_class_body.append(f"{indent}return {clean_name}_func({args_str})\n")
    elif name in DECOMPOSERS:
        module = DECOMPOSERS[name]
        sig = get_sig_fixed(item)
        new_class_body.extend(sig)
        indent = "        "
        new_class_body.append(f"{indent}from village_sim.cognition.planning.decomposers.{module} import {name} as {name}_func\n")
        args = [arg.arg for arg in item.args.args]
        if 'self' not in args: args.insert(0, 'self')
        args_str = ", ".join(args)
        new_class_body.append(f"{indent}return {name}_func({args_str})\n")

P.write_text("".join(new_class_body), encoding='utf-8')
print('Cleaned up planner.py v2')

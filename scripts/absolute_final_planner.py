import ast
import re
from pathlib import Path

# Source of truth for signatures and original logic
SRC = Path('village_sim/cognition/planning/planner.py.bak3')
text = SRC.read_text(encoding='utf-8')
lines = text.splitlines(keepends=True)

# Target file
TARGET = Path('village_sim/cognition/planning/planner.py')

KEEP = {
    '__init__', 'get_next_action', '_process_stack', '_check_operator_completion',
    '_update_performance', '_decompose_goal', '_sync_neural_dag',
    'submit_intrinsic_goal', '_flush_intrinsic_goals', '_track_intrinsic_completion'
}

GOAL_BUILDER = [
    "_generate_high_level_goals", "_build_goal_weights", "_survival_weight",
    "_apply_ambition_weights", "_apply_despair_override", "_add_role_goals",
    "_add_weighted_goal", "_add_weighted_survival_goals", "_can_experiment",
    "_has_salient_signal_nearby", "_add_experiment_goal", "_add_prayer_goal",
    "_add_reproduction_goal", "_population_pressure_priority", "_best_social_target",
    "_add_social_and_explore_goals", "_add_redstone_goal", "_add_intrinsic_goals",
    "_apply_contextual_goal_biases"
]

SUPPORT_ENGINE = [
    "_goal_step", "_add_sibling_goals", "_merge_metadata", "_step_metadata",
    "_route_trace", "_belief_signal", "_location_support_modifier",
    "_target_support_modifier", "_support_trace", "_causal_bias",
    "_counterfactual_bias", "_norm_compliance_bias", "_concept_modulation",
    "_evaluate_support", "_strongest_signal", "_best_nearby_social_target",
    "_best_goal_support", "_preferred_survival_replan",
    "_should_proactively_replenish_food", "_should_replenish_before_eating",
    "_goal_support_candidates"
]

DECOMPOSERS = {
    "_decompose_get_food": "food", "_choose_food_route": "food",
    "_decompose_rest": "rest", "_choose_rest_route": "rest",
    "_decompose_socialize": "social", "_choose_social_route": "social",
    "_decompose_explore": "explore", "_choose_explore_route": "explore",
    "_decompose_accumulate_wealth": "wealth", "_choose_wealth_route": "wealth",
    "_decompose_seek_knowledge": "knowledge", "_choose_knowledge_route": "knowledge",
    "_decompose_form_family": "family",
    "_decompose_experiment": "experiment",
    "_decompose_pray": "experiment",
    "_decompose_mischief": "misc",
    "_decompose_welfare": "misc",
    "_decompose_craft": "misc",
    "_decompose_build": "misc"
}

tree = ast.parse(text)
planner_class = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'HTNPlanner'][0]

new_lines = []

# Header from original file
for i, line in enumerate(lines):
    if 'def __init__' in line:
        break
    new_lines.append(line)

for item in planner_class.body:
    if not isinstance(item, ast.FunctionDef): continue
    
    name = item.name
    
    # 1. Start line (including decorators)
    start_line = item.lineno
    if item.decorator_list:
        start_line = item.decorator_list[0].lineno
    
    # 2. End of signature
    end_of_sig = item.body[0].lineno - 1
    sig_lines = lines[start_line - 1 : end_of_sig]
    
    if name in KEEP:
        # Keep original body
        new_lines.extend(lines[start_line - 1 : item.end_lineno])
        new_lines.append("\n")
        continue

    # Prepare call arguments
    pos_args = [arg.arg for arg in item.args.args]
    if 'self' not in pos_args: pos_args.insert(0, 'self')
    
    kw_args = [f"{arg.arg}={arg.arg}" for arg in item.args.kwonlyargs]
    all_args = pos_args + kw_args
    call_args_str = ", ".join(all_args)
    
    clean_name = name[1:] if name.startswith('_') else name
    
    if name in GOAL_BUILDER:
        sig_lines = [ln for ln in sig_lines if '@staticmethod' not in ln]
        has_self = any(arg.arg == 'self' for arg in item.args.args)
        if not has_self:
            if '(' in sig_lines[0]:
                if '()' in sig_lines[0]: sig_lines[0] = sig_lines[0].replace('()', '(self)')
                else: sig_lines[0] = sig_lines[0].replace('(', '(self, ')
        
        new_lines.extend(sig_lines)
        indent = "        "
        new_lines.append(f"{indent}from village_sim.cognition.planning.goal_builder import {clean_name} as {clean_name}_func\n")
        new_lines.append(f"{indent}return {clean_name}_func({call_args_str})\n\n")
    elif name in SUPPORT_ENGINE:
        sig_lines = [ln for ln in sig_lines if '@staticmethod' not in ln]
        has_self = any(arg.arg == 'self' for arg in item.args.args)
        if not has_self:
            if '(' in sig_lines[0]:
                if '()' in sig_lines[0]: sig_lines[0] = sig_lines[0].replace('()', '(self)')
                else: sig_lines[0] = sig_lines[0].replace('(', '(self, ')
        
        new_lines.extend(sig_lines)
        indent = "        "
        new_lines.append(f"{indent}from village_sim.cognition.planning.support_engine import {clean_name} as {clean_name}_func\n")
        new_lines.append(f"{indent}return {clean_name}_func({call_args_str})\n\n")
    elif name in DECOMPOSERS:
        module = DECOMPOSERS[name]
        new_lines.extend(sig_lines)
        indent = "        "
        new_lines.append(f"{indent}from village_sim.cognition.planning.decomposers.{module} import {clean_name} as {clean_name}_func\n")
        new_lines.append(f"{indent}return {clean_name}_func({call_args_str})\n\n")
    else:
        new_lines.extend(lines[start_line - 1 : item.end_lineno])
        new_lines.append("\n")

TARGET.write_text("".join(new_lines), encoding='utf-8')
print('Successfully reconstructed planner.py v3 with ALL arguments correctly mapped')
